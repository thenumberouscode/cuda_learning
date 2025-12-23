// random_utils.h
#pragma once
#include <cuda_fp16.h>

#ifdef __cplusplus
extern "C" {
#endif

void generate_random_half(half* data, int size, float scale = 1.0f);
bool allclose_half(const half* a, const half* b, int n);

#ifdef __cplusplus
}
#endif