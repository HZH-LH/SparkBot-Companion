#pragma once
#include <stdbool.h>
#include <string.h>

/* Deliberately narrow: only the observed standalone filler, never a sentence. */
static inline bool companion_is_ambiguous_filler(const char *text)
{
    if (!text) return false;
    while (*text == ' ' || *text == '\t' || *text == '\r' || *text == '\n') ++text;
    const char *token = "嗯";
    size_t token_len = strlen(token);
    if (strncmp(text, token, token_len) != 0) return false;
    text += token_len;
    if (strncmp(text, "。", strlen("。")) == 0) text += strlen("。");
    else if (*text == '.') ++text;
    while (*text == ' ' || *text == '\t' || *text == '\r' || *text == '\n') ++text;
    return *text == '\0';
}
