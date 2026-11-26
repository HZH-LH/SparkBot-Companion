#pragma once

#include "esp_err.h"
#include <stdint.h>
#include <stddef.h>
#include "esp_http_client.h"

/* On success, caller owns *reply and must free it. */
esp_err_t companion_chat(const char *text, const char *turn_id, char **reply);
esp_err_t companion_asr(const int16_t *pcm, size_t length, const char *turn_id, char **text);
esp_http_client_handle_t companion_tts_open(const char *text, const char *turn_id);
