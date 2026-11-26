#include "sdkconfig.h"
#if CONFIG_COMPANION_BACKEND_ENABLED && CONFIG_COMPANION_STREAM_ASR
#include <stdio.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include "cJSON.h"
#include "esp_crt_bundle.h"
#include "esp_heap_caps.h"
#include "esp_http_client.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "freertos/stream_buffer.h"
#include "freertos/task.h"
#include "companion_stream.h"

#define STREAM_BUFFER_BYTES (64 * 1024)
#define STREAM_FINISHED_BIT BIT0
static const char *TAG = "companion_stream";
static StreamBufferHandle_t buffer;
static StaticStreamBuffer_t buffer_struct;
static SemaphoreHandle_t lock;
static EventGroupHandle_t events;
static TaskHandle_t worker;
static bool busy, capture_ended, canceled;
static atomic_bool failed;
static char stream_turn[17];
static char *result_text;

static bool write_all(esp_http_client_handle_t client, const void *data, size_t size)
{
    size_t offset = 0;
    while (offset < size) {
        int n = esp_http_client_write(client, (const char *)data + offset, size - offset);
        if (n <= 0) return false;
        offset += n;
    }
    return true;
}

static esp_http_client_handle_t open_stream(const char *turn)
{
    const char *base = CONFIG_COMPANION_BACKEND_URL, *tail = "/api/chat";
    size_t n = strlen(base), t = strlen(tail);
    if (n < t || strcmp(base + n - t, tail)) return NULL;
    char url[512];
    int len = snprintf(url, sizeof(url), "%.*s/api/asr-stream", (int)(n - t), base);
    if (len < 0 || len >= sizeof(url)) return NULL;
    esp_http_client_config_t cfg = { .url=url, .method=HTTP_METHOD_POST, .timeout_ms=10000,
                                      .crt_bundle_attach=esp_crt_bundle_attach };
    esp_http_client_handle_t client = esp_http_client_init(&cfg);
    if (!client) return NULL;
    esp_http_client_set_header(client, "Content-Type", "audio/pcm");
    esp_http_client_set_header(client, "X-Companion-Turn-ID", turn);
    char auth[256];
    if (CONFIG_COMPANION_BACKEND_TOKEN[0]) {
        snprintf(auth, sizeof(auth), "Bearer %s", CONFIG_COMPANION_BACKEND_TOKEN);
        esp_http_client_set_header(client, "Authorization", auth);
    }
    if (esp_http_client_open(client, -1) != ESP_OK) {
        esp_http_client_cleanup(client);
        return NULL;
    }
    return client;
}

static char *read_result(esp_http_client_handle_t client)
{
    if (esp_http_client_fetch_headers(client) < 0 || esp_http_client_get_status_code(client) != 200) return NULL;
    char *body = calloc(1, 4096);
    if (!body) return NULL;
    int used=0, count;
    while (used < 4095 && (count=esp_http_client_read(client, body+used, 4095-used)) > 0) used += count;
    cJSON *json = cJSON_Parse(body);
    cJSON *value = cJSON_GetObjectItemCaseSensitive(json, "text");
    char *text = cJSON_IsString(value) && value->valuestring[0] ? strdup(value->valuestring) : NULL;
    cJSON_Delete(json);
    free(body);
    return text;
}

static void stream_task(void *unused)
{
    uint8_t chunk[2048];
    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        char turn[17];
        xSemaphoreTake(lock, portMAX_DELAY);
        memcpy(turn, stream_turn, sizeof(turn));
        xSemaphoreGive(lock);
        esp_http_client_handle_t client = open_stream(turn);
        bool ok = client != NULL;
        while (ok) {
            size_t n = xStreamBufferReceive(buffer, chunk, sizeof(chunk), pdMS_TO_TICKS(50));
            xSemaphoreTake(lock, portMAX_DELAY);
            bool stop = capture_ended, aborted = atomic_load(&failed) || canceled;
            xSemaphoreGive(lock);
            if (aborted) { ok=false; break; }
            if (n) {
                char prefix[16];
                int length=snprintf(prefix, sizeof(prefix), "%x\r\n", (unsigned)n);
                ok = length > 0 && write_all(client, prefix, length) && write_all(client, chunk, n) && write_all(client, "\r\n", 2);
            } else if (stop) {
                break;
            }
        }
        char *text = NULL;
        if (ok && write_all(client, "0\r\n\r\n", 5)) text = read_result(client);
        if (client) { esp_http_client_close(client); esp_http_client_cleanup(client); }
        xSemaphoreTake(lock, portMAX_DELAY);
        if (canceled || atomic_load(&failed)) { free(text); text=NULL; }
        result_text = text;
        busy = false;
        xEventGroupSetBits(events, STREAM_FINISHED_BIT);
        xSemaphoreGive(lock);
        ESP_LOGI(TAG, "TRACE turn=%s stage=asr_stream outcome=%s", turn, text ? "ok" : "fallback");
    }
}

esp_err_t companion_stream_init(void)
{
    uint8_t *storage=heap_caps_malloc(STREAM_BUFFER_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!storage) return ESP_ERR_NO_MEM;
    buffer=xStreamBufferCreateStatic(STREAM_BUFFER_BYTES, 1, storage, &buffer_struct);
    lock=xSemaphoreCreateMutex(); events=xEventGroupCreate();
    if (!buffer || !lock || !events) return ESP_ERR_NO_MEM;
    if (xTaskCreatePinnedToCore(stream_task, "asr_stream", 6144, NULL, 3, &worker, 0) != pdPASS) return ESP_ERR_NO_MEM;
    return ESP_OK;
}

bool companion_stream_begin(const char *turn_id)
{
    if (!lock || !worker) return false;
    xSemaphoreTake(lock, portMAX_DELAY);
    if (busy) { xSemaphoreGive(lock); return false; }
    free(result_text); result_text=NULL;
    xStreamBufferReset(buffer);
    xEventGroupClearBits(events, STREAM_FINISHED_BIT);
    memcpy(stream_turn, turn_id, sizeof(stream_turn));
    busy=true; capture_ended=false; atomic_store(&failed, false); canceled=false;
    xSemaphoreGive(lock);
    xTaskNotifyGive(worker);
    return true;
}

void companion_stream_write(const void *pcm, size_t length)
{
    if (!lock || !length) return;
    if (xSemaphoreTake(lock, 0) != pdTRUE) {
        // Lock contention means a chunk might be lost: never trust this stream.
        // The complete local recording remains available for fallback.
        atomic_store(&failed, true);
        return;
    }
    if (busy && !capture_ended && !atomic_load(&failed) && xStreamBufferSend(buffer, pcm, length, 0) != length) atomic_store(&failed, true);
    xSemaphoreGive(lock);
}

void companion_stream_end(void)
{
    if (!lock) return;
    xSemaphoreTake(lock, portMAX_DELAY);
    if (busy) capture_ended=true;
    xSemaphoreGive(lock);
}

esp_err_t companion_stream_result(char **text)
{
    *text=NULL;
    if (!lock || !events) return ESP_FAIL;
    EventBits_t bits=xEventGroupWaitBits(events, STREAM_FINISHED_BIT, pdFALSE, pdTRUE, pdMS_TO_TICKS(15000));
    xSemaphoreTake(lock, portMAX_DELAY);
    if (!(bits & STREAM_FINISHED_BIT)) canceled=true;
    else { *text=result_text; result_text=NULL; }
    xSemaphoreGive(lock);
    return *text ? ESP_OK : ESP_FAIL;
}
#endif
