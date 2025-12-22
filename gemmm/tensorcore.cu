#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

static __device__ __forceinline__ void cp_async_16(unsigned int dst, const void* src){
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}

static __device__ __forceinline__ void cp_async_wait(){
    asm volatile("cp.async.wait_all;");
}

template<int STRIDE>
static __device__ __forceinline__ void ldmatrix_16x16(uint32_t* d, const half* src){
    const int tid = threadIdx.x % 32;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" 
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "l"(__cvta_generic_to_shared(src + (tid % 16) * STRIDE + (tid / 16) * 8)));
}

template<int STRIDE>
static __device__ __forceinline__ void ldmatrix_16x8(uint32_t* d, const half* src){
    const int tid = threadIdx.x % 32;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];" 
        : "=r"(d[0]), "=r"(d[1])
        : "l"(__cvta_generic_to_shared(src + tid * STRIDE)));
}

static __device__ __forceinline__ void mma_16x16x8(float* d, uint32_t* a, uint32_t* b, float* c){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9},{%10, %11, %12, %13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__global__ void gemm_simple(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta){
    const int mi = blockIdx.x;
    for(int ni = threadIdx.x; ni < N; ni += blockDim.x){
        float c = (float)C[mi * N + ni] * beta;
        float sum = 0;
        for(int ki = 0; ki < K; ki++){
            sum += (float)A[mi * K + ki] * (float)B[ki * N + ni];
        }
        c += sum * alpha;
        C[mi * N + ni] = (half)c;
    }
}

template<int M, int N, int BSIZE, int STRIDE>
static __device__ __forceinline__ void ldmat_async(half* dst, const half* src, int stride){
#pragma unroll
    for(int i = 0; i < M * N; i += BSIZE * 8){
        int index = i + threadIdx.x * 8;
        cp_async_16(__cvta_generic_to_shared(dst + (index / N) * STRIDE + index % N), src + (index / N) * stride + index % N);
    }
}

template <int TILE_M, int TILE_N, int TILE_K, int WARPS>
__global__ void gemm_aligned(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta){
    constexpr int tiles = TILE_M * TILE_N / (WARPS * 16 * 8);
    constexpr int Tn = TILE_N / 8;
    __shared__ half cached_a[2][TILE_M][TILE_K + 8];
    __shared__ half cached_b[2][TILE_K][TILE_N + 8];
    float reg_d[tiles * 4] = {0.0};
    uint32_t reg_a[4 * TILE_K / 16], reg_b[2 * TILE_K / 16];

    const int warp_id = threadIdx.x / 32;
    const int tid = threadIdx.x % 32;
    const int start_m = blockIdx.y * TILE_M;
    const int start_n = blockIdx.x * TILE_N;
    int flag = 0;

    ldmat_async<TILE_M, TILE_K, WARPS * 32, TILE_K + 8>(&cached_a[0][0][0], &A[start_m * K], K);
    ldmat_async<TILE_K, TILE_N, WARPS * 32, TILE_N + 8>(&cached_b[0][0][0], &B[start_n], N);

    for(int start_k = 0; start_k < K; start_k += TILE_K){
        cp_async_wait();
        __syncthreads();
        
        if(start_k + TILE_K < K){
            ldmat_async<TILE_M, TILE_K, WARPS * 32, TILE_K + 8>(&cached_a[flag ^ 1][0][0], &A[start_m * K + start_k + TILE_K], K);
            ldmat_async<TILE_K, TILE_N, WARPS * 32, TILE_N + 8>(&cached_b[flag ^ 1][0][0], &B[(start_k + TILE_K) * N + start_n], N);
        }

#pragma unroll
        for(int i = 0; i < tiles; i++){
            const int index = i * WARPS + warp_id;  
            const int mi = (index / Tn) * 16;   
            const int ni = (index % Tn) * 8;
#pragma unroll 
            for(int ki = 0; ki < TILE_K; ki += 16){
                ldmatrix_16x16<TILE_K + 8>(&reg_a[(ki / 16) * 4], &cached_a[flag][mi][ki]);
                ldmatrix_16x8<TILE_N + 8>(&reg_b[(ki / 16) * 2], &cached_b[flag][ki][ni]);
                mma_16x16x8(&reg_d[i * 4], &reg_a[(ki / 16) * 4], &reg_b[(ki / 16) * 2], &reg_d[i * 4]);
            }
        }
        flag ^= 1;
    }

#pragma unroll
    for(int i = 0; i < tiles; i++){
        const int index = i * WARPS + warp_id;   
        const int mi = (index / Tn) * 16;   
        const int ni = (index % Tn) * 8;    
        const int offm = tid / 4;   
        const int offn = (tid % 4) * 2; 
        half2* pc0 = (half2*)(&C[(start_m + mi + offm) * N + start_n + ni + offn]);
        half2* pc1 = (half2*)(&C[(start_m + mi + offm + 8) * N + start_n + ni + offn]);
        half2 c0 = *pc0, c1 = *pc1;
        c0.x = (half)((float)c0.x * beta + reg_d[i * 4 + 0] * alpha);
        c0.y = (half)((float)c0.y * beta + reg_d[i * 4 + 1] * alpha);
        c1.x = (half)((float)c1.x * beta + reg_d[i * 4 + 2] * alpha);
        c1.y = (half)((float)c1.y * beta + reg_d[i * 4 + 3] * alpha);
        *pc0 = c0;
        *pc1 = c1;
    }
}

// A, B, and C are device pointers
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 64;
    constexpr int THREADS = 256;

    if(M % TILE_M == 0 && N % TILE_N == 0 && K % TILE_K == 0){
        dim3 blocks(N / TILE_N, M / TILE_M);
        gemm_aligned<TILE_M, TILE_N, TILE_K, THREADS / 32><<<blocks, THREADS>>>(A, B, C, M, N, K, alpha, beta);
    }else{
        int blocks = M;
        gemm_simple<<<blocks, THREADS>>>(A, B, C, M, N, K, alpha, beta);
    }
    cudaDeviceSynchronize();
}

#include <iostream>
#include <cstdlib>
#include <cmath>
#include <chrono>

// 检查CUDA错误
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = (call); \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__ << ": " \
                      << cudaGetErrorString(error) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// 生成随机半精度数据
void generate_random_half(half* data, int size, float scale = 1.0f) {
    float* temp = new float[size];
    for (int i = 0; i < size; i++) {
        temp[i] = scale * (2.0f * rand() / RAND_MAX - 1.0f); // [-scale, scale]
    }
    // 转换为half
    for (int i = 0; i < size; i++) {
        data[i] = __float2half(temp[i]);
    }
    delete[] temp;
}

// 验证结果（使用CPU验证一个样本）
bool verify_result(const half* A, const half* B, const half* C_gpu, 
                   int M, int N, int K, float alpha, float beta, int sample_idx) {
    if (sample_idx >= M * N) return true;
    
    int row = sample_idx / N;
    int col = sample_idx % N;
    
    // CPU计算
    float cpu_result = 0.0f;
    for (int k = 0; k < K; k++) {
        float a = __half2float(A[row * K + k]);
        float b = __half2float(B[k * N + col]);
        cpu_result += a * b;
    }
    cpu_result = cpu_result * alpha + __half2float(C_gpu[row * N + col]) * beta;
    
    // GPU结果
    float gpu_result = __half2float(C_gpu[row * N + col]);
    
    float diff = std::fabs(cpu_result - gpu_result);
    float rel_diff = diff / (std::fabs(cpu_result) + 1e-6f);
    
    std::cout << "Sample " << sample_idx << " (row=" << row << ", col=" << col << "):\n";
    std::cout << "  CPU: " << cpu_result << ", GPU: " << gpu_result 
              << ", Diff: " << diff << ", Rel: " << rel_diff << std::endl;
    
    return rel_diff < 1e-3f;  // 相对误差小于0.1%
}

int main() {
    // 设置测试参数
    const int M = 1024;
    const int N = 1024;
    const int K = 1024;
    const float alpha = 1.0f;
    const float beta = 0.0f;  // C = alpha * A * B + beta * C
    
    std::cout << "=== GEMM Test (M=N=K=" << M << ") ===" << std::endl;
    std::cout << "Matrix size: " << M << "x" << K << " * " << K << "x" << N 
              << " = " << M << "x" << N << std::endl;
    
    // 分配主机内存
    size_t size_A = M * K * sizeof(half);
    size_t size_B = K * N * sizeof(half);
    size_t size_C = M * N * sizeof(half);
    
    half* h_A = new half[M * K];
    half* h_B = new half[K * N];
    half* h_C = new half[M * N];
    half* h_C_ref = new half[M * N];  // 用于保存初始C值
    
    // 生成随机数据
    std::cout << "Generating random data..." << std::endl;
    generate_random_half(h_A, M * K, 1.0f);
    generate_random_half(h_B, K * N, 1.0f);
    generate_random_half(h_C, M * N, 0.5f);  // 初始C值
    for (int i = 0; i < M * N; i++) {
        h_C_ref[i] = h_C[i];  // 备份初始值
    }
    
    // 分配设备内存
    half *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size_A));
    CUDA_CHECK(cudaMalloc(&d_B, size_B));
    CUDA_CHECK(cudaMalloc(&d_C, size_C));
    
    // 拷贝数据到设备
    std::cout << "Copying data to device..." << std::endl;
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_C, h_C, size_C, cudaMemcpyHostToDevice));
    
    // 预热运行（确保所有缓存已加载）
    std::cout << "Warm-up run..." << std::endl;
    solve(d_A, d_B, d_C, M, N, K, alpha, beta);
    CUDA_CHECK(cudaGetLastError());
    
    // 同步并清空结果
    CUDA_CHECK(cudaMemcpy(d_C, h_C, size_C, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // 测试运行
    std::cout << "Running GEMM kernel..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    
    // 调用你的GEMM内核
    solve(d_A, d_B, d_C, M, N, K, alpha, beta);
    CUDA_CHECK(cudaGetLastError());
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // 拷贝结果回主机
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // 计算性能
    double time_ms = duration.count() / 1000.0;
    double flops = 2.0 * M * N * K;  // GEMM的浮点运算次数
    double gflops = flops / (time_ms * 1e6);  // GFLOPs
    
    std::cout << "\n=== Performance Results ===" << std::endl;
    std::cout << "Time: " << time_ms << " ms" << std::endl;
    std::cout << "Performance: " << gflops << " GFLOPs" << std::endl;
    std::cout << "Theoretical peak (RTX 3080 FP16): ~142 TFLOPS" << std::endl;
    
    // 验证结果
    std::cout << "\n=== Verification ===" << std::endl;
    bool verified = verify_result(h_A, h_B, h_C, M, N, K, alpha, beta, 0);
    verified &= verify_result(h_A, h_B, h_C, M, N, K, alpha, beta, M * N / 2);
    verified &= verify_result(h_A, h_B, h_C, M, N, K, alpha, beta, M * N - 1);
    
    if (verified) {
        std::cout << "✓ Results verified successfully!" << std::endl;
    } else {
        std::cout << "✗ Results verification failed!" << std::endl;
    }
    
    // 测试beta不为0的情况
    std::cout << "\n=== Testing with beta=1.0 ===" << std::endl;
    CUDA_CHECK(cudaMemcpy(d_C, h_C_ref, size_C, cudaMemcpyHostToDevice));
    solve(d_A, d_B, d_C, M, N, K, alpha, 1.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost));
    
    // 验证beta=1.0的结果
    verified = verify_result(h_A, h_B, h_C, M, N, K, alpha, 1.0f, 0);
    std::cout << (verified ? "✓ Beta test passed!" : "✗ Beta test failed!") << std::endl;
    
    // 清理资源
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_C_ref;
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    
    std::cout << "\n=== Test Complete ===" << std::endl;
    return 0;
}