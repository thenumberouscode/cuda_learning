#include <stdio.h>
#include <cuda_runtime.h>

int main() {
    int device_count;
    cudaGetDeviceCount(&device_count);
    
    printf("系统中有 %d 个CUDA设备\n", device_count);
    
    for (int i = 0; i < device_count; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        
        printf("\n=== 设备 %d: %s ===\n", i, prop.name);
        printf("计算能力: %d.%d\n", prop.major, prop.minor);
        printf("总显存: %.2f GB\n", prop.totalGlobalMem / 1024.0 / 1024.0 / 1024.0);
        
        // 获取显存时钟频率（kHz）
        int memoryClock;
        cudaDeviceGetAttribute(&memoryClock, cudaDevAttrMemoryClockRate, i);
        double memoryClockGHz = memoryClock / 1000.0 / 1000.0; // 转换为GHz
        
        // 获取显存位宽（bit）
        int memoryBusWidth;
        cudaDeviceGetAttribute(&memoryBusWidth, cudaDevAttrGlobalMemoryBusWidth, i);
        
        // 确定倍增系数（根据显存类型估算）
        // 注意：CUDA API不直接提供显存类型，需要估算
        int multiplier = 2; // 默认GDDR6/GDDR6X/HBM2
        if (prop.major < 7) {
            multiplier = 4; // 较旧架构通常使用GDDR5/GDDR5X
        }
        
        // 计算峰值带宽
        double peakBandwidth = memoryClockGHz * memoryBusWidth * multiplier / 8.0;
        
        printf("显存时钟频率: %.1f MHz\n", memoryClockGHz * 1000);
        printf("显存位宽: %d bit\n", memoryBusWidth);
        printf("估算倍增系数: %dx\n", multiplier);
        printf("理论峰值带宽: %.2f GB/s\n", peakBandwidth);
        
        // NVIDIA官方方法（更准确）
        double peakBandwidthOfficial = 2.0 * memoryClockGHz * (memoryBusWidth / 8.0);
        printf("官方公式带宽: %.2f GB/s\n", peakBandwidthOfficial);
        
        // 其他有用信息
        printf("SM数量: %d\n", prop.multiProcessorCount);
        printf("每SM最大线程数: %d\n", prop.maxThreadsPerMultiProcessor);
        printf("每线程块最大线程数: %d\n", prop.maxThreadsPerBlock);
        
        // 流处理器数量估算
        int cuda_cores_per_sm;
        if (prop.major == 8) { // Ampere
            cuda_cores_per_sm = (prop.minor == 0) ? 128 : 64;
        } else if (prop.major == 7) { // Turing/Volta
            cuda_cores_per_sm = (prop.minor == 5) ? 64 : 64; // 简化处理
        } else if (prop.major == 6) { // Pascal
            cuda_cores_per_sm = (prop.minor == 1) ? 128 : 64;
        } else {
            cuda_cores_per_sm = 128; // 默认
        }
        printf("估算CUDA核心数: %d\n", prop.multiProcessorCount * cuda_cores_per_sm);
    }
    
    return 0;
}