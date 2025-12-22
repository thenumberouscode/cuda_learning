#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <iostream>
#include "utils.h"

using namespace nvcuda;

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16
#define WARP_SIZE 32

inline size_t div_ceil(size_t a, size_t b) {
    return (a + b - 1) / b;
}

// 你的原始kernel（只加边界检查）
__global__ void wmmaNaiveKernel(const half *A, const half *B, half *C, 
                                size_t M, size_t N, size_t K) {
    size_t K_tiles = (K + WMMA_K - 1) / WMMA_K;
    size_t warp_row = blockIdx.y * WMMA_M;
    size_t warp_col = blockIdx.x * WMMA_N;

    if (warp_row >= M || warp_col >= N) return;

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> C_frag;
    wmma::fill_fragment(C_frag, 0.0f);

    for (size_t i = 0; i < K_tiles; ++i) {
        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> A_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> B_frag;

        size_t A_offset = warp_row * K + i * WMMA_K;
        size_t B_offset = i * WMMA_K * N + warp_col;
        
        if (A_offset < M * K) wmma::load_matrix_sync(A_frag, A + A_offset, K);
        if (B_offset < K * N) wmma::load_matrix_sync(B_frag, B + B_offset, N);
        
        wmma::mma_sync(C_frag, A_frag, B_frag, C_frag);
    }

    wmma::store_matrix_sync(C + warp_row * N + warp_col, C_frag, N, wmma::mem_row_major);
}

// 最简单的CPU矩阵乘法
void cpu_gemm_simple(const half* A, const half* B, half* C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                float a = __half2float(A[i * K + k]);
                float b = __half2float(B[k * N + j]);
                sum += a * b;
            }
            C[i * N + j] = __float2half(sum);
        }
    }
}

// 主函数
int main() {
    int M = 32, N = 32, K = 32;
    
    // 分配内存
    half *h_A = new half[M * K];
    half *h_B = new half[K * N];
    half *h_C_gpu = new half[M * N];
    half *h_C_cpu = new half[M * N];
    
    // 初始化数据（简单值）
    generate_random_half(h_A, M * K);
    generate_random_half(h_B, K * N);
    
    // GPU计算
    half *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(half));
    cudaMalloc(&d_B, K * N * sizeof(half));
    cudaMalloc(&d_C, M * N * sizeof(half));
    
    cudaMemcpy(d_A, h_A, M * K * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K * N * sizeof(half), cudaMemcpyHostToDevice);
    
    dim3 block(WARP_SIZE);
    dim3 grid(div_ceil(N, WMMA_N), div_ceil(M, WMMA_M));
    wmmaNaiveKernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    
    cudaMemcpy(h_C_gpu, d_C, M * N * sizeof(half), cudaMemcpyDeviceToHost);
    
    // CPU计算
    cpu_gemm_simple(h_A, h_B, h_C_cpu, M, N, K);
    
    // 简单验证（只检查第一个元素）
    float gpu_val = __half2float(h_C_gpu[0]);
    float cpu_val = __half2float(h_C_cpu[0]);
    
    std::cout << "GPU结果: " << gpu_val << std::endl;
    std::cout << "CPU结果: " << cpu_val << std::endl;
    std::cout << "差值: " << fabs(gpu_val - cpu_val) << std::endl;
    
    // 预期结果：32×1×1 = 32
    if (fabs(gpu_val - 32.0f) < 0.1f) {
        std::cout << "✓ Kernel工作正常" << std::endl;
    } else {
        std::cout << "✗ Kernel计算结果错误" << std::endl;
    }
    
    // 清理
    delete[] h_A;
    delete[] h_B;
    delete[] h_C_gpu;
    delete[] h_C_cpu;
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    return 0;
}