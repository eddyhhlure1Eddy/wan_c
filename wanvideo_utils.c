#include "wanvideo_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>

// Utility functions for WanVideo C library

// String utilities
char* wanvideo_strdup(const char* str) {
    if (!str) {
        return NULL;
    }
    
    size_t len = strlen(str) + 1;
    char* copy = (char*)malloc(len);
    if (copy) {
        memcpy(copy, str, len);
    }
    return copy;
}

// File utilities
bool wanvideo_file_exists(const char* path) {
    if (!path) {
        return false;
    }
    
    FILE* file = fopen(path, "r");
    if (file) {
        fclose(file);
        return true;
    }
    return false;
}

size_t wanvideo_file_size(const char* path) {
    if (!path) {
        return 0;
    }
    
    FILE* file = fopen(path, "rb");
    if (!file) {
        return 0;
    }
    
    fseek(file, 0, SEEK_END);
    size_t size = ftell(file);
    fclose(file);
    
    return size;
}

// Math utilities
float wanvideo_clamp(float value, float min_val, float max_val) {
    if (value < min_val) return min_val;
    if (value > max_val) return max_val;
    return value;
}

// Random number utilities
static uint64_t g_rng_state = 1;

void wanvideo_seed_rng(uint64_t seed) {
    g_rng_state = seed ? seed : 1;
}

uint64_t wanvideo_rand_uint64(void) {
    // Simple xorshift64 PRNG
    g_rng_state ^= g_rng_state << 13;
    g_rng_state ^= g_rng_state >> 7;
    g_rng_state ^= g_rng_state << 17;
    return g_rng_state;
}

float wanvideo_rand_float(void) {
    return (float)wanvideo_rand_uint64() / (float)UINT64_MAX;
}

float wanvideo_rand_normal(void) {
    // Box-Muller transform for normal distribution
    static bool has_spare = false;
    static float spare;
    
    if (has_spare) {
        has_spare = false;
        return spare;
    }
    
    has_spare = true;
    float u = wanvideo_rand_float();
    float v = wanvideo_rand_float();
    float mag = 0.5f * logf(u);
    spare = sqrtf(-2.0f * mag) * cosf(2.0f * 3.14159265359f * v);
    return sqrtf(-2.0f * mag) * sinf(2.0f * 3.14159265359f * v);
}

// Timing utilities
double wanvideo_get_time(void) {
    return (double)clock() / CLOCKS_PER_SEC;
}

// Logging utilities
static wanvideo_log_level_t g_log_level = WANVIDEO_LOG_INFO;

void wanvideo_set_log_level(wanvideo_log_level_t level) {
    g_log_level = level;
}

void wanvideo_log(wanvideo_log_level_t level, const char* format, ...) {
    if (level < g_log_level) {
        return;
    }
    
    const char* level_str;
    switch (level) {
        case WANVIDEO_LOG_DEBUG: level_str = "DEBUG"; break;
        case WANVIDEO_LOG_INFO: level_str = "INFO"; break;
        case WANVIDEO_LOG_WARNING: level_str = "WARNING"; break;
        case WANVIDEO_LOG_ERROR: level_str = "ERROR"; break;
        default: level_str = "UNKNOWN"; break;
    }
    
    printf("[%s] ", level_str);
    
    va_list args;
    va_start(args, format);
    vprintf(format, args);
    va_end(args);
    
    printf("\n");
}

// Memory utilities
void wanvideo_memset_pattern(void* ptr, size_t size, uint32_t pattern) {
    if (!ptr || size == 0) {
        return;
    }
    
    uint32_t* data = (uint32_t*)ptr;
    size_t num_words = size / sizeof(uint32_t);
    
    for (size_t i = 0; i < num_words; i++) {
        data[i] = pattern;
    }
    
    // Handle remaining bytes
    uint8_t* byte_data = (uint8_t*)ptr;
    uint8_t* pattern_bytes = (uint8_t*)&pattern;
    for (size_t i = num_words * sizeof(uint32_t); i < size; i++) {
        byte_data[i] = pattern_bytes[i % sizeof(uint32_t)];
    }
}

// Hash utilities
uint32_t wanvideo_hash_string(const char* str) {
    if (!str) {
        return 0;
    }
    
    uint32_t hash = 5381;
    int c;
    
    while ((c = *str++)) {
        hash = ((hash << 5) + hash) + c; // hash * 33 + c
    }
    
    return hash;
}

uint32_t wanvideo_hash_data(const void* data, size_t size) {
    if (!data || size == 0) {
        return 0;
    }
    
    const uint8_t* bytes = (const uint8_t*)data;
    uint32_t hash = 5381;
    
    for (size_t i = 0; i < size; i++) {
        hash = ((hash << 5) + hash) + bytes[i];
    }
    
    return hash;
}

// Path utilities
char* wanvideo_path_join(const char* path1, const char* path2) {
    if (!path1 || !path2) {
        return NULL;
    }
    
    size_t len1 = strlen(path1);
    size_t len2 = strlen(path2);
    bool need_separator = (len1 > 0 && path1[len1-1] != '/' && path1[len1-1] != '\\');
    
    size_t total_len = len1 + len2 + (need_separator ? 1 : 0) + 1;
    char* result = (char*)malloc(total_len);
    if (!result) {
        return NULL;
    }
    
    strcpy(result, path1);
    if (need_separator) {
#ifdef _WIN32
        strcat(result, "\\");
#else
        strcat(result, "/");
#endif
    }
    strcat(result, path2);
    
    return result;
}

const char* wanvideo_path_extension(const char* path) {
    if (!path) {
        return NULL;
    }
    
    const char* dot = strrchr(path, '.');
    const char* slash = strrchr(path, '/');
    const char* backslash = strrchr(path, '\\');
    
    // Make sure the dot is after the last path separator
    const char* last_sep = (slash > backslash) ? slash : backslash;
    if (dot && (!last_sep || dot > last_sep)) {
        return dot;
    }
    
    return NULL;
}

// Log level enum is now in the header file
