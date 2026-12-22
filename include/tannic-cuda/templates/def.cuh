#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h> 

#define TANNIC_MAX_CUDA_TENSOR_RANK 8 

using half = __half;
using bhalf = __nv_bfloat16;