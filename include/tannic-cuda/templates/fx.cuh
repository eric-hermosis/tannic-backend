#ifndef TANNIC_CUDA_TEMPLATES_FX_HPP
#define TANNIC_CUDA_TEMPLATES_FX_HPP
#include <type_traits>
#include "def.cuh"
#include "mod.cuh"
#include "f.cuh"
 
template<class F, typename S, typename D>
class MapS {
public:
    MapS(F f) : f_(f){}  
    
    __device__ __forceinline__ void operator()( 
        const S* __restrict__ src_ptr,
        D* __restrict__ dst_ptr
    ) const noexcept { 
        *dst_ptr = f_(*src_ptr); 
    }   
private:
    F f_;
};

template<class F, typename S, typename D>
class MapV {
public:
    MapV(
        F f,
        int64_t src_stride,
        int64_t dst_stride,
        size_t numel
    ) 
    :   f_(f)
    ,   src_stride_(src_stride)
    ,   dst_stride_(dst_stride) 
    ,   numel_(numel) {}

    __device__ __forceinline__ void operator()(
        const S* __restrict__ src_ptr,  
        D* __restrict__ dst_ptr
    ) const noexcept {
        for (
            size_t idx = blockIdx.x * blockDim.x + threadIdx.x; 
            idx < numel_; 
            idx += blockDim.x * gridDim.x
        ) {


            const int64_t offset = static_cast<int64_t>(idx);
            dst_ptr[offset * dst_stride_] = f_(src_ptr[offset * src_stride_]);
        }
    }

private:
    F f_;
    int64_t src_stride_;
    int64_t dst_stride_;
    size_t numel_;
}; 

template<class F, typename S, typename D>
class MapT {
private:
    struct dim_t {
        Mod mod;
        int64_t src_stride;
        int64_t dst_stride;
    };

public:
    MapT(
        F f,
        uint8_t rank,
        const int64_t* sizes,
        const int64_t* src_strides,
        const int64_t* dst_strides,
        size_t numel
    ) : f_(f)
      , outermost_src_stride_(src_strides[0])
      , outermost_dst_stride_(dst_strides[0])
      , numel_(numel)
      , outer_rank_(rank - 1)
    { 
        for (uint8_t ax = 0; ax < outer_rank_; ++ax) {
            const uint8_t rev_dim = rank - 1 - ax;
            dims_[ax] = {
                Mod(static_cast<uint32_t>(sizes[rev_dim])),
                src_strides[rev_dim],
                dst_strides[rev_dim]
            };
        }
    }

    __device__ __forceinline__ void operator()(
        const S* __restrict__ src_ptr, D* 
        __restrict__ dst_ptr
    ) const noexcept {

        __builtin_assume(outer_rank_ >= 1 && outer_rank_ <= TANNIC_MAX_CUDA_TENSOR_RANK - 1);

        for (
            size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            idx < numel_;
            idx += blockDim.x * gridDim.x
        ) {
            uint64_t linear_idx = static_cast<uint64_t>(idx);
            int64_t src_offs = 0;
            int64_t dst_offs = 0;

            #pragma unroll
            for (uint8_t dim = 0; dim < TANNIC_MAX_CUDA_TENSOR_RANK - 1; ++dim) {
                if (dim < outer_rank_) {
                    uint64_t coord, next_linear_idx;
                    const dim_t& d = dims_[dim];
                    d.mod(linear_idx, next_linear_idx, coord);
                    src_offs += static_cast<int64_t>(coord) * d.src_stride;
                    dst_offs += static_cast<int64_t>(coord) * d.dst_stride;
                    linear_idx = next_linear_idx;
                }
            }
 
            src_offs += static_cast<int64_t>(linear_idx) * outermost_src_stride_;
            dst_offs += static_cast<int64_t>(linear_idx) * outermost_dst_stride_; 
            dst_ptr[dst_offs] = f_(src_ptr[src_offs]);
        }
    }

private:
    F f_;
    dim_t dims_[TANNIC_MAX_CUDA_TENSOR_RANK - 1];
    int64_t outermost_src_stride_;
    int64_t outermost_dst_stride_;
    size_t numel_;
    uint8_t outer_rank_;
}; 

#endif
