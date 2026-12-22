#ifndef TANNIC_CUDA_TEMPLATES_FXY_HPP
#define TANNIC_CUDA_TEMPLATES_FXY_HPP

#include <type_traits>
#include "def.cuh"
#include "mod.cuh"
#include "f.cuh" 

template<class F, typename S0, typename S1, typename D>
class MapSS {
public:
    MapSS(F f) 
    :   f_(f) {}

    __device__ __forceinline__ void operator()(
        const S0* __restrict__ src0_ptr,
        const S1* __restrict__ src1_ptr,
        D* __restrict__ dst_ptr
    ) const noexcept {
        *dst_ptr = f_(*src0_ptr, *src1_ptr);
    }

private:
    F f_;
};

template<class F, typename S0, typename S1, typename D>
class MapVV {
public:
    MapVV(
        F f,
        int64_t src0_stride,
        int64_t src1_stride,
        int64_t dst_stride,
        size_t numel
    )
    :   f_(f)
    ,   src0_stride_(src0_stride)
    ,   src1_stride_(src1_stride)
    ,   dst_stride_(dst_stride)
    ,   numel_(numel) {}

    __device__ __forceinline__ void operator()(
        const S0* __restrict__ src0_ptr,
        const S1* __restrict__ src1_ptr,
        D* __restrict__ dst_ptr
    ) const noexcept {
        for (
            size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            idx < numel_;
            idx += blockDim.x * gridDim.x
        ) {
            const int64_t offset = static_cast<int64_t>(idx);
            dst_ptr[offset * dst_stride_] = f_(
                src0_ptr[offset * src0_stride_],
                src1_ptr[offset * src1_stride_]
            );
        }
    }

private:
    F f_;
    int64_t src0_stride_;
    int64_t src1_stride_;
    int64_t dst_stride_;
    size_t numel_;
};

template<class F, typename S0, typename S1, typename D>
class MapTT {
private:
    struct dim_t {
        Mod mod;
        int64_t src0_stride;
        int64_t src1_stride;
        int64_t dst_stride;
    };

public:
    MapTT(
        F f,
        uint8_t rank,
        const int64_t* sizes,
        const int64_t* src0_strides,
        const int64_t* src1_strides,
        const int64_t* dst_strides,
        size_t numel
    ) 
    :   f_(f)
    ,   outermost_src0_stride_(src0_strides[0])
    ,   outermost_src1_stride_(src1_strides[0])
    ,   outermost_dst_stride_(dst_strides[0])
    ,   numel_(numel)
    ,   outer_rank_(rank - 1)
    {
        for (uint8_t ax = 0; ax < outer_rank_; ++ax) {
            const uint8_t rev_dim = rank - 1 - ax;
            dims_[ax] = {
                Mod(static_cast<uint32_t>(sizes[rev_dim])),
                src0_strides[rev_dim],
                src1_strides[rev_dim],
                dst_strides[rev_dim]
            };
        }
    }

    __device__ __forceinline__ void operator()(
        const S0* __restrict__ src0_ptr,
        const S1* __restrict__ src1_ptr,
        D* __restrict__ dst_ptr
    ) const noexcept {

        __builtin_assume(outer_rank_ >= 1 && outer_rank_ <= TANNIC_MAX_CUDA_TENSOR_RANK - 1);

        for (
            size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            idx < numel_;
            idx += blockDim.x * gridDim.x
        ) {
            uint64_t linear_idx = static_cast<uint64_t>(idx);
            int64_t src0_offs = 0;
            int64_t src1_offs = 0;
            int64_t dst_offs = 0;

            #pragma unroll
            for (uint8_t dim = 0; dim < TANNIC_MAX_CUDA_TENSOR_RANK - 1; ++dim) {
                if (dim < outer_rank_) {
                    uint64_t coord, next_linear_idx;
                    const dim_t& d = dims_[dim];
                    d.mod(linear_idx, next_linear_idx, coord);
                    src0_offs += static_cast<int64_t>(coord) * d.src0_stride;
                    src1_offs += static_cast<int64_t>(coord) * d.src1_stride;
                    dst_offs  += static_cast<int64_t>(coord) * d.dst_stride;
                    linear_idx = next_linear_idx;
                }
            }

            src0_offs += static_cast<int64_t>(linear_idx) * outermost_src0_stride_;
            src1_offs += static_cast<int64_t>(linear_idx) * outermost_src1_stride_;
            dst_offs  += static_cast<int64_t>(linear_idx) * outermost_dst_stride_;
            dst_ptr[dst_offs] = f_(src0_ptr[src0_offs], src1_ptr[src1_offs]);
        }
    }

private:
    F f_;
    dim_t dims_[TANNIC_MAX_CUDA_TENSOR_RANK - 1];
    int64_t outermost_src0_stride_;
    int64_t outermost_src1_stride_;
    int64_t outermost_dst_stride_;
    size_t numel_;
    uint8_t outer_rank_;
};
  
#endif
