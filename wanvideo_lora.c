#include "wanvideo_lora.h"
#include "wanvideo_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// LoRA manager structure
struct wanvideo_lora_manager_s {
    wanvideo_lora_config_t* loras;
    size_t num_loras;
    size_t capacity;
    bool is_merged;
};

// LoRA manager implementation
wanvideo_lora_manager_t* wanvideo_lora_manager_create(void) {
    wanvideo_lora_manager_t* manager = (wanvideo_lora_manager_t*)malloc(sizeof(wanvideo_lora_manager_t));
    if (!manager) {
        return NULL;
    }
    
    manager->loras = NULL;
    manager->num_loras = 0;
    manager->capacity = 0;
    manager->is_merged = false;
    
    return manager;
}

void wanvideo_lora_manager_destroy(wanvideo_lora_manager_t* manager) {
    if (!manager) {
        return;
    }
    
    // Free LoRA configurations
    for (size_t i = 0; i < manager->num_loras; i++) {
        if (manager->loras[i].lora_path) {
            free(manager->loras[i].lora_path);
        }
        if (manager->loras[i].name) {
            free(manager->loras[i].name);
        }
    }
    
    if (manager->loras) {
        free(manager->loras);
    }
    
    free(manager);
}

wanvideo_error_t wanvideo_lora_add(
    wanvideo_lora_manager_t* manager,
    const wanvideo_lora_config_t* lora_config
) {
    if (!manager || !lora_config) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    // Expand capacity if needed
    if (manager->num_loras >= manager->capacity) {
        size_t new_capacity = manager->capacity == 0 ? 4 : manager->capacity * 2;
        wanvideo_lora_config_t* new_loras = (wanvideo_lora_config_t*)realloc(
            manager->loras, new_capacity * sizeof(wanvideo_lora_config_t));
        if (!new_loras) {
            return WANVIDEO_ERROR_OUT_OF_MEMORY;
        }
        manager->loras = new_loras;
        manager->capacity = new_capacity;
    }
    
    // Copy LoRA configuration
    wanvideo_lora_config_t* lora = &manager->loras[manager->num_loras];
    memset(lora, 0, sizeof(wanvideo_lora_config_t));
    
    if (lora_config->lora_path) {
        lora->lora_path = strdup(lora_config->lora_path);
    }
    if (lora_config->name) {
        lora->name = strdup(lora_config->name);
    }
    
    lora->strength = lora_config->strength;
    lora->low_mem_load = lora_config->low_mem_load;
    lora->merge_loras = lora_config->merge_loras;
    lora->blocks_config = lora_config->blocks_config;
    
    manager->num_loras++;
    
    return WANVIDEO_SUCCESS;
}

wanvideo_error_t wanvideo_lora_select_multi(
    wanvideo_lora_manager_t* manager,
    const wanvideo_lora_config_t* loras,
    size_t num_loras
) {
    if (!manager || !loras) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    // Clear existing LoRAs
    wanvideo_lora_clear_all(manager);
    
    // Add all LoRAs
    for (size_t i = 0; i < num_loras; i++) {
        wanvideo_error_t error = wanvideo_lora_add(manager, &loras[i]);
        if (error != WANVIDEO_SUCCESS) {
            return error;
        }
    }
    
    return WANVIDEO_SUCCESS;
}

wanvideo_error_t wanvideo_lora_remove(
    wanvideo_lora_manager_t* manager,
    const char* lora_name
) {
    if (!manager || !lora_name) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    // Find LoRA by name
    for (size_t i = 0; i < manager->num_loras; i++) {
        if (manager->loras[i].name && strcmp(manager->loras[i].name, lora_name) == 0) {
            // Free LoRA data
            if (manager->loras[i].lora_path) {
                free(manager->loras[i].lora_path);
            }
            if (manager->loras[i].name) {
                free(manager->loras[i].name);
            }
            
            // Shift remaining LoRAs
            for (size_t j = i; j < manager->num_loras - 1; j++) {
                manager->loras[j] = manager->loras[j + 1];
            }
            
            manager->num_loras--;
            return WANVIDEO_SUCCESS;
        }
    }
    
    return WANVIDEO_ERROR_FILE_NOT_FOUND;
}

wanvideo_error_t wanvideo_lora_clear_all(wanvideo_lora_manager_t* manager) {
    if (!manager) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    // Free all LoRA data
    for (size_t i = 0; i < manager->num_loras; i++) {
        if (manager->loras[i].lora_path) {
            free(manager->loras[i].lora_path);
        }
        if (manager->loras[i].name) {
            free(manager->loras[i].name);
        }
    }
    
    manager->num_loras = 0;
    return WANVIDEO_SUCCESS;
}

wanvideo_error_t wanvideo_lora_set_strength(
    wanvideo_lora_manager_t* manager,
    const char* lora_name,
    float strength
) {
    if (!manager || !lora_name) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    // Find LoRA by name
    for (size_t i = 0; i < manager->num_loras; i++) {
        if (manager->loras[i].name && strcmp(manager->loras[i].name, lora_name) == 0) {
            manager->loras[i].strength = strength;
            return WANVIDEO_SUCCESS;
        }
    }
    
    return WANVIDEO_ERROR_FILE_NOT_FOUND;
}

wanvideo_error_t wanvideo_lora_get_strength(
    const wanvideo_lora_manager_t* manager,
    const char* lora_name,
    float* strength
) {
    if (!manager || !lora_name || !strength) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    // Find LoRA by name
    for (size_t i = 0; i < manager->num_loras; i++) {
        if (manager->loras[i].name && strcmp(manager->loras[i].name, lora_name) == 0) {
            *strength = manager->loras[i].strength;
            return WANVIDEO_SUCCESS;
        }
    }
    
    return WANVIDEO_ERROR_FILE_NOT_FOUND;
}

wanvideo_error_t wanvideo_lora_validate(const char* lora_path) {
    if (!lora_path) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    // Check if file exists
    FILE* file = fopen(lora_path, "rb");
    if (!file) {
        return WANVIDEO_ERROR_FILE_NOT_FOUND;
    }
    fclose(file);
    
    // TODO: Add more validation (file format, magic numbers, etc.)
    
    return WANVIDEO_SUCCESS;
}

wanvideo_lora_format_t wanvideo_lora_detect_format(const char* lora_path) {
    if (!lora_path) {
        return WANVIDEO_LORA_FORMAT_UNKNOWN;
    }
    
    // Check file extension
    const char* ext = strrchr(lora_path, '.');
    if (!ext) {
        return WANVIDEO_LORA_FORMAT_UNKNOWN;
    }
    
    if (strcmp(ext, ".safetensors") == 0) {
        return WANVIDEO_LORA_FORMAT_SAFETENSORS;
    } else if (strcmp(ext, ".pt") == 0 || strcmp(ext, ".pth") == 0) {
        return WANVIDEO_LORA_FORMAT_PYTORCH;
    }
    
    return WANVIDEO_LORA_FORMAT_UNKNOWN;
}

// Placeholder implementations for other functions
wanvideo_error_t wanvideo_lora_check_compatibility(
    const char* lora_path,
    const char* model_path
) {
    // TODO: Implement compatibility checking
    return WANVIDEO_SUCCESS;
}

wanvideo_error_t wanvideo_lora_merge_to_model(
    wanvideo_lora_manager_t* manager,
    wanvideo_model_t* model
) {
    // TODO: Implement LoRA merging
    return WANVIDEO_SUCCESS;
}

wanvideo_error_t wanvideo_lora_get_memory_stats(
    const wanvideo_lora_manager_t* manager,
    wanvideo_lora_memory_stats_t* stats
) {
    if (!manager || !stats) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    memset(stats, 0, sizeof(wanvideo_lora_memory_stats_t));
    stats->num_loaded_loras = manager->num_loras;
    
    return WANVIDEO_SUCCESS;
}
