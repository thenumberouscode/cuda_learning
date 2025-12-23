// utils.cpp
#include "utils.h"
#include <cstdlib>
#include <cuda_fp16.h>
#include <cmath>
#include <iostream>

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

bool allclose_half(const half* a, const half* b, int n) {
    // 对于[-1,1]范围的half数据，设置比torch默认更严格的容差
    const float rtol = 1e-3f;  // 相对容差 0.1%
    const float atol = 1e-3f;  // 绝对容差 0.001

    for (int i = 0; i < n; i++) {
        float x = __half2float(a[i]);
        float y = __half2float(b[i]);
        // std::cout << x << " " << y << std::endl;
        float diff = fabsf(x - y);

        // torch.allclose公式: |x - y| <= atol + rtol * |y|
        if (diff > atol + rtol * fabsf(y)) {
            return false;
        }
    }
    return true;
}