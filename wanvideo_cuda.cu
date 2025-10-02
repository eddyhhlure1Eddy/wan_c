#include "wanvideo_core.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cudnn.h>
#include <stdio.h>

// CUDA implementation for WanVideo C library

// CUDA context structure
typedef struct {
    cudaStream_t stream;
    cublasHandle_t cublas_handle;
    cudnnHandle_t cudnn_handle;
    int device_id;
    bool is_initialized;
} wanvideo_cuda_context_t;

static wanvideo_cuda_context_t g_cuda_context = {0};

// CUDA initialization
wanvideo_error_t wanvideo_cuda_init(int device_id) {
    if (g_cuda_context.is_initialized) {
        return WANVIDEO_SUCCESS;
    }
    
    // Set device
    cudaError_t cuda_error = cudaSetDevice(device_id);
    if (cuda_error != cudaSuccess) {
        return WANVIDEO_ERROR_CUDA_ERROR;
    }
    
    // Create stream
    cuda_error = cudaStreamCreate(&g_cuda_context.stream);
    if (cuda_error != cudaSuccess) {
        return WANVIDEO_ERROR_CUDA_ERROR;
    }
    
    // Create cuBLAS handle
    cublasStatus_t cublas_status = cublasCreate(&g_cuda_context.cublas_handle);
    if (cublas_status != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(g_cuda_context.stream);
        return WANVIDEO_ERROR_CUDA_ERROR;
    }
    
    // Set cuBLAS stream
    cublas_status = cublasSetStream(g_cuda_context.cublas_handle, g_cuda_context.stream);
    if (cublas_status != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(g_cuda_context.cublas_handle);
        cudaStreamDestroy(g_cuda_context.stream);
        return WANVIDEO_ERROR_CUDA_ERROR;
    }
    
    // Create cuDNN handle
    cudnnStatus_t cudnn_status = cudnnCreate(&g_cuda_context.cudnn_handle);
    if (cudnn_status != CUDNN_STATUS_SUCCESS) {
        cublasDestroy(g_cuda_context.cublas_handle);
        cudaStreamDestroy(g_cuda_context.stream);
        return WANVIDEO_ERROR_CUDA_ERROR;
    }
    
    // Set cuDNN stream
    cudnn_status = cudnnSetStream(g_cuda_context.cudnn_handle, g_cuda_context.stream);
    if (cudnn_status != CUDNN_STATUS_SUCCESS) {
        cudnnDestroy(g_cuda_context.cudnn_handle);
        cublasDestroy(g_cuda_context.cublas_handle);
        cudaStreamDestroy(g_cuda_context.stream);
        return WANVIDEO_ERROR_CUDA_ERROR;
    }
    
    g_cuda_context.device_id = device_id;
    g_cuda_context.is_initialized = true;
    
    return WANVIDEO_SUCCESS;
}

void wanvideo_cuda_cleanup(void) {
    if (!g_cuda_context.is_initialized) {
        return;
    }
    
    if (g_cuda_context.cudnn_handle) {
        cudnnDestroy(g_cuda_context.cudnn_handle);
    }
    
    if (g_cuda_context.cublas_handle) {
        cublasDestroy(g_cuda_context.cublas_handle);
    }
    
    if (g_cuda_context.stream) {
        cudaStreamDestroy(g_cuda_context.stream);
    }
    
    memset(&g_cuda_context, 0, sizeof(g_cuda_context));
}

// CUDA memory management
void* wanvideo_cuda_malloc(size_t size) {
    void* ptr = NULL;
    cudaError_t error = cudaMalloc(&ptr, size);
    return (error == cudaSuccess) ? ptr : NULL;
}

void wanvideo_cuda_free(void* ptr) {
    if (ptr) {
        cudaFree(ptr);
    }
}

wanvideo_error_t wanvideo_cuda_memcpy_h2d(void* dst, const void* src, size_t size) {
    cudaError_t error = cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice);
    return (error == cudaSuccess) ? WANVIDEO_SUCCESS : WANVIDEO_ERROR_CUDA_ERROR;
}

wanvideo_error_t wanvideo_cuda_memcpy_d2h(void* dst, const void* src, size_t size) {
    cudaError_t error = cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost);
    return (error == cudaSuccess) ? WANVIDEO_SUCCESS : WANVIDEO_ERROR_CUDA_ERROR;
}

wanvideo_error_t wanvideo_cuda_memcpy_d2d(void* dst, const void* src, size_t size) {
    cudaError_t error = cudaMemcpy(dst, src, size, cudaMemcpyDeviceToDevice);
    return (error == cudaSuccess) ? WANVIDEO_SUCCESS : WANVIDEO_ERROR_CUDA_ERROR;
}

// CUDA tensor operations
__global__ void wanvideo_cuda_add_kernel(float* a, const float* b, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        a[idx] += b[idx];
    }
}

__global__ void wanvideo_cuda_mul_kernel(float* a, const float* b, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        a[idx] *= b[idx];
    }
}

__global__ void wanvideo_cuda_scale_kernel(float* a, float scale, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        a[idx] *= scale;
    }
}

wanvideo_error_t wanvideo_cuda_tensor_add(wanvideo_tensor_t* a, const wanvideo_tensor_t* b) {
    if (!a || !b || a->device != WANVIDEO_DEVICE_CUDA || b->device != WANVIDEO_DEVICE_CUDA) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    if (a->dtype != WANVIDEO_DTYPE_FLOAT32 || b->dtype != WANVIDEO_DTYPE_FLOAT32) {
        return WANVIDEO_ERROR_UNSUPPORTED_DTYPE;
    }
    
    size_t num_elements = a->size_bytes / sizeof(float);
    if (num_elements != b->size_bytes / sizeof(float)) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    wanvideo_cuda_add_kernel<<<grid_size, block_size, 0, g_cuda_context.stream>>>(
        (float*)a->data, (const float*)b->data, num_elements);
    
    cudaError_t error = cudaGetLastError();
    return (error == cudaSuccess) ? WANVIDEO_SUCCESS : WANVIDEO_ERROR_CUDA_ERROR;
}

wanvideo_error_t wanvideo_cuda_tensor_mul(wanvideo_tensor_t* a, const wanvideo_tensor_t* b) {
    if (!a || !b || a->device != WANVIDEO_DEVICE_CUDA || b->device != WANVIDEO_DEVICE_CUDA) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    if (a->dtype != WANVIDEO_DTYPE_FLOAT32 || b->dtype != WANVIDEO_DTYPE_FLOAT32) {
        return WANVIDEO_ERROR_UNSUPPORTED_DTYPE;
    }
    
    size_t num_elements = a->size_bytes / sizeof(float);
    if (num_elements != b->size_bytes / sizeof(float)) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    wanvideo_cuda_mul_kernel<<<grid_size, block_size, 0, g_cuda_context.stream>>>(
        (float*)a->data, (const float*)b->data, num_elements);
    
    cudaError_t error = cudaGetLastError();
    return (error == cudaSuccess) ? WANVIDEO_SUCCESS : WANVIDEO_ERROR_CUDA_ERROR;
}

wanvideo_error_t wanvideo_cuda_tensor_scale(wanvideo_tensor_t* tensor, float scale) {
    if (!tensor || tensor->device != WANVIDEO_DEVICE_CUDA) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    if (tensor->dtype != WANVIDEO_DTYPE_FLOAT32) {
        return WANVIDEO_ERROR_UNSUPPORTED_DTYPE;
    }
    
    size_t num_elements = tensor->size_bytes / sizeof(float);
    
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    wanvideo_cuda_scale_kernel<<<grid_size, block_size, 0, g_cuda_context.stream>>>(
        (float*)tensor->data, scale, num_elements);
    
    cudaError_t error = cudaGetLastError();
    return (error == cudaSuccess) ? WANVIDEO_SUCCESS : WANVIDEO_ERROR_CUDA_ERROR;
}

// CUDA matrix operations using cuBLAS
wanvideo_error_t wanvideo_cuda_gemm(
    const wanvideo_tensor_t* a,
    const wanvideo_tensor_t* b,
    wanvideo_tensor_t* c,
    float alpha,
    float beta
) {
    if (!a || !b || !c) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    if (!g_cuda_context.is_initialized) {
        return WANVIDEO_ERROR_CUDA_ERROR;
    }
    
    // Assume matrices are 2D for simplicity
    if (a->ndim != 2 || b->ndim != 2 || c->ndim != 2) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    int m = a->shape[0];
    int k = a->shape[1];
    int n = b->shape[1];
    
    if (b->shape[0] != k || c->shape[0] != m || c->shape[1] != n) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    cublasStatus_t status = cublasSgemm(
        g_cuda_context.cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        n, m, k,
        &alpha,
        (const float*)b->data, n,
        (const float*)a->data, k,
        &beta,
        (float*)c->data, n
    );
    
    return (status == CUBLAS_STATUS_SUCCESS) ? WANVIDEO_SUCCESS : WANVIDEO_ERROR_CUDA_ERROR;
}

// CUDA device information
wanvideo_error_t wanvideo_cuda_get_device_count(int* count) {
    if (!count) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    cudaError_t error = cudaGetDeviceCount(count);
    return (error == cudaSuccess) ? WANVIDEO_SUCCESS : WANVIDEO_ERROR_CUDA_ERROR;
}

wanvideo_error_t wanvideo_cuda_get_device_properties(int device_id, wanvideo_cuda_device_props_t* props) {
    if (!props) {
        return WANVIDEO_ERROR_INVALID_PARAM;
    }
    
    cudaDeviceProp cuda_props;
    cudaError_t error = cudaGetDeviceProperties(&cuda_props, device_id);
    if (error != cudaSuccess) {
        return WANVIDEO_ERROR_CUDA_ERROR;
    }
    
    strncpy(props->name, cuda_props.name, sizeof(props->name) - 1);
    props->name[sizeof(props->name) - 1] = '\0';
    props->total_memory = cuda_props.totalGlobalMem;
    props->compute_capability_major = cuda_props.major;
    props->compute_capability_minor = cuda_props.minor;
    props->multiprocessor_count = cuda_props.multiProcessorCount;
    props->max_threads_per_block = cuda_props.maxThreadsPerBlock;
    
    return WANVIDEO_SUCCESS;
}

// CUDA synchronization
wanvideo_error_t wanvideo_cuda_synchronize(void) {
    if (!g_cuda_context.is_initialized) {
        return WANVIDEO_ERROR_CUDA_ERROR;
    }
    
    cudaError_t error = cudaStreamSynchronize(g_cuda_context.stream);
    return (error == cudaSuccess) ? WANVIDEO_SUCCESS : WANVIDEO_ERROR_CUDA_ERROR;
}

// Get CUDA context
cudaStream_t wanvideo_cuda_get_stream(void) {
    return g_cuda_context.stream;
}

cublasHandle_t wanvideo_cuda_get_cublas_handle(void) {
    return g_cuda_context.cublas_handle;
}

cudnnHandle_t wanvideo_cuda_get_cudnn_handle(void) {
    return g_cuda_context.cudnn_handle;
}
