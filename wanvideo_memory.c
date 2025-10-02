#include "wanvideo_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <malloc.h>
#else
#include <stdlib.h>
#endif

// Memory management implementation for WanVideo C library

// Memory pool structure
typedef struct wanvideo_memory_pool_s {
    void* base_ptr;
    size_t total_size;
    size_t used_size;
    size_t alignment;
    bool is_initialized;
} wanvideo_memory_pool_t;

// Global memory pool
static wanvideo_memory_pool_t g_memory_pool = {0};

// Memory statistics
typedef struct {
    size_t total_allocated;
    size_t current_allocated;
    size_t peak_allocated;
    size_t num_allocations;
    size_t num_deallocations;
} wanvideo_memory_stats_t;

static wanvideo_memory_stats_t g_memory_stats = {0};

// Memory pool functions
wanvideo_error_t wanvideo_memory_pool_init(size_t pool_size, size_t alignment) {
    if (g_memory_pool.is_initialized) {
        return WANVIDEO_SUCCESS; // Already initialized
    }
    
    if (pool_size == 0) {
        pool_size = 1024 * 1024 * 256; // Default 256MB
    }
    
    if (alignment == 0) {
        alignment = 64; // Default 64-byte alignment
    }
    
    // Allocate aligned memory
#ifdef _WIN32
    g_memory_pool.base_ptr = _aligned_malloc(pool_size, alignment);
#else
    g_memory_pool.base_ptr = aligned_alloc(alignment, pool_size);
#endif
    if (!g_memory_pool.base_ptr) {
        return WANVIDEO_ERROR_OUT_OF_MEMORY;
    }
    
    g_memory_pool.total_size = pool_size;
    g_memory_pool.used_size = 0;
    g_memory_pool.alignment = alignment;
    g_memory_pool.is_initialized = true;
    
    return WANVIDEO_SUCCESS;
}

void wanvideo_memory_pool_cleanup(void) {
    if (!g_memory_pool.is_initialized) {
        return;
    }
    
    if (g_memory_pool.base_ptr) {
#ifdef _WIN32
        _aligned_free(g_memory_pool.base_ptr);
#else
        free(g_memory_pool.base_ptr);
#endif
        g_memory_pool.base_ptr = NULL;
    }
    
    memset(&g_memory_pool, 0, sizeof(g_memory_pool));
}

void* wanvideo_memory_pool_alloc(size_t size) {
    if (!g_memory_pool.is_initialized) {
        // Initialize with default settings if not already done
        if (wanvideo_memory_pool_init(0, 0) != WANVIDEO_SUCCESS) {
            return NULL;
        }
    }
    
    // Align size to pool alignment
    size_t aligned_size = (size + g_memory_pool.alignment - 1) & ~(g_memory_pool.alignment - 1);
    
    // Check if we have enough space
    if (g_memory_pool.used_size + aligned_size > g_memory_pool.total_size) {
        return NULL; // Pool exhausted
    }
    
    void* ptr = (uint8_t*)g_memory_pool.base_ptr + g_memory_pool.used_size;
    g_memory_pool.used_size += aligned_size;
    
    // Update statistics
    g_memory_stats.current_allocated += aligned_size;
    g_memory_stats.total_allocated += aligned_size;
    g_memory_stats.num_allocations++;
    
    if (g_memory_stats.current_allocated > g_memory_stats.peak_allocated) {
        g_memory_stats.peak_allocated = g_memory_stats.current_allocated;
    }
    
    return ptr;
}

void wanvideo_memory_pool_reset(void) {
    if (!g_memory_pool.is_initialized) {
        return;
    }
    
    g_memory_pool.used_size = 0;
    g_memory_stats.current_allocated = 0;
}

size_t wanvideo_memory_pool_get_used(void) {
    return g_memory_pool.used_size;
}

size_t wanvideo_memory_pool_get_available(void) {
    if (!g_memory_pool.is_initialized) {
        return 0;
    }
    
    return g_memory_pool.total_size - g_memory_pool.used_size;
}

// Custom allocator functions
void* wanvideo_aligned_alloc(size_t size, size_t alignment) {
    if (alignment == 0) {
        alignment = sizeof(void*);
    }
    
    // Try pool allocation first
    if (g_memory_pool.is_initialized && size <= wanvideo_memory_pool_get_available()) {
        void* ptr = wanvideo_memory_pool_alloc(size);
        if (ptr) {
            return ptr;
        }
    }
    
    // Fallback to system allocation
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    return aligned_alloc(alignment, size);
#endif
}

void wanvideo_aligned_free(void* ptr) {
    if (!ptr) {
        return;
    }
    
    // Check if pointer is from our pool
    if (g_memory_pool.is_initialized && 
        ptr >= g_memory_pool.base_ptr && 
        ptr < (uint8_t*)g_memory_pool.base_ptr + g_memory_pool.total_size) {
        // Pool memory - can't free individual allocations
        return;
    }
    
    // System allocation
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
    
    g_memory_stats.num_deallocations++;
}

// Memory statistics
void wanvideo_memory_get_stats(wanvideo_memory_stats_t* stats) {
    if (stats) {
        *stats = g_memory_stats;
    }
}

void wanvideo_memory_reset_stats(void) {
    memset(&g_memory_stats, 0, sizeof(g_memory_stats));
}

// Memory utilities
void wanvideo_memory_copy(void* dst, const void* src, size_t size) {
    if (!dst || !src || size == 0) {
        return;
    }
    
    // Use optimized copy for large blocks
    if (size >= 1024) {
        // TODO: Use SIMD or other optimized copy
        memcpy(dst, src, size);
    } else {
        memcpy(dst, src, size);
    }
}

void wanvideo_memory_set(void* ptr, int value, size_t size) {
    if (!ptr || size == 0) {
        return;
    }
    
    memset(ptr, value, size);
}

int wanvideo_memory_compare(const void* ptr1, const void* ptr2, size_t size) {
    if (!ptr1 || !ptr2) {
        return (ptr1 == ptr2) ? 0 : (ptr1 < ptr2 ? -1 : 1);
    }
    
    return memcmp(ptr1, ptr2, size);
}

// Memory debugging
#ifdef WANVIDEO_DEBUG
typedef struct memory_block_s {
    void* ptr;
    size_t size;
    const char* file;
    int line;
    struct memory_block_s* next;
} memory_block_t;

static memory_block_t* g_memory_blocks = NULL;
static size_t g_debug_allocated = 0;

void* wanvideo_debug_malloc(size_t size, const char* file, int line) {
    void* ptr = malloc(size);
    if (!ptr) {
        return NULL;
    }
    
    memory_block_t* block = (memory_block_t*)malloc(sizeof(memory_block_t));
    if (block) {
        block->ptr = ptr;
        block->size = size;
        block->file = file;
        block->line = line;
        block->next = g_memory_blocks;
        g_memory_blocks = block;
        g_debug_allocated += size;
    }
    
    return ptr;
}

void wanvideo_debug_free(void* ptr, const char* file, int line) {
    if (!ptr) {
        return;
    }
    
    memory_block_t** current = &g_memory_blocks;
    while (*current) {
        if ((*current)->ptr == ptr) {
            memory_block_t* block = *current;
            *current = block->next;
            g_debug_allocated -= block->size;
            free(block);
            break;
        }
        current = &(*current)->next;
    }
    
    free(ptr);
}

void wanvideo_debug_print_leaks(void) {
    if (!g_memory_blocks) {
        printf("No memory leaks detected.\n");
        return;
    }
    
    printf("Memory leaks detected:\n");
    memory_block_t* current = g_memory_blocks;
    while (current) {
        printf("  %zu bytes at %p (allocated at %s:%d)\n", 
               current->size, current->ptr, current->file, current->line);
        current = current->next;
    }
    printf("Total leaked: %zu bytes\n", g_debug_allocated);
}

#define wanvideo_malloc(size) wanvideo_debug_malloc(size, __FILE__, __LINE__)
#define wanvideo_free(ptr) wanvideo_debug_free(ptr, __FILE__, __LINE__)

#endif // WANVIDEO_DEBUG
