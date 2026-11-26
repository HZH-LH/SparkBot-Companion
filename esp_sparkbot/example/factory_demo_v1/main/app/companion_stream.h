#pragma once
#include <stdbool.h>
#include <stddef.h>
#include "esp_err.h"

esp_err_t companion_stream_init(void);
bool companion_stream_begin(const char *turn_id);
void companion_stream_write(const void *pcm, size_t length);
void companion_stream_end(void);
esp_err_t companion_stream_result(char **text);
