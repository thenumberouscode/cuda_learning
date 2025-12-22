// utils.cpp
#include "utils.h"
#include <cstdlib>
#include <cuda_fp16.h>

// 生成随机半精度数据
void generate_random_half(half* data, int size, float scale) {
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