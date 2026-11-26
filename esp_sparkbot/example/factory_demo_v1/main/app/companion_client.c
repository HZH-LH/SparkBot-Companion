#include "sdkconfig.h"

#if CONFIG_COMPANION_BACKEND_ENABLED
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cJSON.h"
#include "esp_crt_bundle.h"
#include "esp_http_client.h"
#include "esp_random.h"
#include "esp_log.h"
#include "companion_client.h"

static const char *TAG = "companion_http";
static esp_http_client_handle_t speech_open(const char *suffix, const char *content_type, const void *body, size_t length, const char *turn_id)
{
    const char *base = CONFIG_COMPANION_BACKEND_URL;
    const char *tail = "/api/chat";
    size_t base_length = strlen(base), tail_length = strlen(tail);
    if (base_length < tail_length || strcmp(base + base_length - tail_length, tail) != 0) return NULL;
    char url[512];
    int url_len = snprintf(url, sizeof(url), "%.*s%s", (int)(base_length - tail_length), base, suffix);
    if (url_len < 0 || url_len >= sizeof(url)) return NULL;
    esp_http_client_config_t config = { .url = url, .method = HTTP_METHOD_POST, .timeout_ms = 150000, .crt_bundle_attach = esp_crt_bundle_attach };
    esp_http_client_handle_t client = esp_http_client_init(&config);
    if (!client) return NULL;
    esp_http_client_set_header(client, "Content-Type", content_type);
    esp_http_client_set_header(client, "X-Companion-Turn-ID", turn_id);
    char auth[256];
    if (CONFIG_COMPANION_BACKEND_TOKEN[0]) {
        snprintf(auth, sizeof(auth), "Bearer %s", CONFIG_COMPANION_BACKEND_TOKEN);
        esp_http_client_set_header(client, "Authorization", auth);
    }
    if (esp_http_client_open(client, length) != ESP_OK) goto failed;
    size_t written = 0;
    while (written < length) {
        int count = esp_http_client_write(client, (const char *)body + written, length - written);
        if (count <= 0) goto failed;
        written += count;
    }
    if (esp_http_client_fetch_headers(client) < 0) goto failed;
    int status = esp_http_client_get_status_code(client);
    if (status != 200) { ESP_LOGW(TAG, "TRACE turn=%s stage=%s http_status=%d", turn_id, suffix, status); goto failed; }
    return client;
failed:
    ESP_LOGW(TAG, "TRACE turn=%s stage=%s outcome=transport_or_http_error", turn_id, suffix);
    esp_http_client_close(client);
    esp_http_client_cleanup(client);
    return NULL;
}

esp_err_t companion_asr(const int16_t *pcm, size_t length, const char *turn_id, char **text)
{
    *text = NULL;
    esp_http_client_handle_t client = speech_open("/api/asr", "audio/pcm", pcm, length, turn_id);
    if (!client) return ESP_FAIL;
    char *buffer = malloc(4096);
    if (!buffer) {
        esp_http_client_close(client);
        esp_http_client_cleanup(client);
        return ESP_ERR_NO_MEM;
    }
    int used = 0, count;
    while (used < 4095 && (count = esp_http_client_read(client, buffer + used, 4095 - used)) > 0) used += count;
    buffer[used] = 0;
    cJSON *json = cJSON_Parse(buffer);
    cJSON *value = cJSON_GetObjectItemCaseSensitive(json, "text");
    bool empty = cJSON_IsString(value) && !value->valuestring[0];
    if (cJSON_IsString(value) && value->valuestring[0]) *text = strdup(value->valuestring);
    else ESP_LOGW(TAG, "TRACE turn=%s stage=asr outcome=%s", turn_id, empty ? "empty" : "invalid_json");
    cJSON_Delete(json);
    free(buffer);
    esp_http_client_close(client);
    esp_http_client_cleanup(client);
    return *text ? ESP_OK : (empty ? ESP_ERR_NOT_FOUND : ESP_FAIL);
}

esp_http_client_handle_t companion_tts_open(const char *text, const char *turn_id)
{
    cJSON *request = cJSON_CreateObject();
    if (!request) return NULL;
    cJSON_AddStringToObject(request, "text", text);
    char *body = cJSON_PrintUnformatted(request);
    cJSON_Delete(request);
    if (!body) return NULL;
    esp_http_client_handle_t client = speech_open("/api/tts", "application/json", body, strlen(body), turn_id);
    free(body);
    return client;
}

esp_err_t companion_chat(const char *text, const char *turn_id, char **reply)
{
    static char session_id[24];
    char message_id[40];
    if (session_id[0] == '\0') {
        snprintf(session_id, sizeof(session_id), "%08lx%08lx", (unsigned long)esp_random(), (unsigned long)esp_random());
    }
    snprintf(message_id, sizeof(message_id), "%s-%08lx", session_id, (unsigned long)esp_random());
    *reply = NULL;
    cJSON *request = cJSON_CreateObject();
    if (request == NULL) return ESP_ERR_NO_MEM;
    cJSON_AddStringToObject(request, "session_id", session_id);
    cJSON_AddStringToObject(request, "message_id", message_id);
    cJSON_AddStringToObject(request, "text", text);
    char *body = cJSON_PrintUnformatted(request);
    cJSON_Delete(request);
    if (body == NULL) return ESP_ERR_NO_MEM;

    esp_http_client_config_t config = {
        .url = CONFIG_COMPANION_BACKEND_URL,
        .method = HTTP_METHOD_POST,
        .timeout_ms = 540000,
        .crt_bundle_attach = esp_crt_bundle_attach,
    };
    esp_http_client_handle_t client = esp_http_client_init(&config);
    if (client == NULL) { free(body); return ESP_FAIL; }
    esp_http_client_set_header(client, "Content-Type", "application/json");
    esp_http_client_set_header(client, "X-Companion-Turn-ID", turn_id);
    char auth[256];
    if (CONFIG_COMPANION_BACKEND_TOKEN[0] != '\0') {
        snprintf(auth, sizeof(auth), "Bearer %s", CONFIG_COMPANION_BACKEND_TOKEN);
        esp_http_client_set_header(client, "Authorization", auth);
    }
    esp_err_t err = esp_http_client_open(client, strlen(body));
    if (err == ESP_OK && esp_http_client_write(client, body, strlen(body)) != strlen(body)) err = ESP_FAIL;
    free(body);
    if (err == ESP_OK && esp_http_client_fetch_headers(client) < 0) err = ESP_FAIL;
    if (err == ESP_OK && esp_http_client_get_status_code(client) != 200) err = ESP_FAIL;
    char *buffer = calloc(1, 8193);
    if (buffer == NULL) err = ESP_ERR_NO_MEM;
    int used = 0;
    while (err == ESP_OK && used < 8192) {
        int count = esp_http_client_read(client, buffer + used, 8192 - used);
        if (count < 0) { err = ESP_FAIL; break; }
        if (count == 0) break;
        used += count;
    }
    if (err == ESP_OK && used == 8192) err = ESP_FAIL;
    if (err == ESP_OK) {
        cJSON *response = cJSON_Parse(buffer);
        cJSON *value = cJSON_GetObjectItemCaseSensitive(response, "reply");
        if (cJSON_IsString(value) && value->valuestring[0] != '\0') {
            *reply = strdup(value->valuestring);
            if (*reply == NULL) err = ESP_ERR_NO_MEM;
        } else {
            err = ESP_FAIL;
        }
        cJSON_Delete(response);
    }
    free(buffer);
    esp_http_client_close(client);
    esp_http_client_cleanup(client);
    return err;
}
#endif
