#ifndef TANNIC_CPU_TEMPLATES_FXY_HPP
#define TANNIC_CPU_TEMPLATES_FXY_HPP
#pragma once
#include "def.hpp"

template<class F, typename S0, typename S1, typename D>
class MapSS {
public:
    MapSS(F f) : f_(f) {}

    void operator()(
        const S0* src0_ptr,
        const S1* src1_ptr,
        D* dst_ptr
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
    ) : f_(f)
      , src0_stride_(src0_stride)
      , src1_stride_(src1_stride)
      , dst_stride_(dst_stride)
      , numel_(numel) {}

    void operator()(
        const S0* src0_ptr,
        const S1* src1_ptr,
        D* dst_ptr
    ) const noexcept {
        for (size_t idx = 0; idx < numel_; ++idx) {
            const int64_t offset = static_cast<int64_t>(idx);
            dst_ptr[offset * dst_stride_] = f_(src0_ptr[offset * src0_stride_], src1_ptr[offset * src1_stride_]);
        }
    }

private:
    F f_;
    int64_t src0_stride_;
    int64_t src1_stride_;
    int64_t dst_stride_;
    size_t  numel_;
};

template<class F, typename S0, typename S1, typename D>
class MapTT {
private:
    struct dim_t {
        int64_t size;
        int64_t src0_stride;
        int64_t src1_stride;
        int64_t dst_stride;
        int64_t src0_backtrack;
        int64_t src1_backtrack;
        int64_t dst_backtrack;
    };

public:
    MapTT(
        F f,
        const int64_t* dst_sizes,
        const int64_t* src0_strides,
        const int64_t* src1_strides,
        const int64_t* dst_strides,
        uint8_t rank,
        size_t numel
    ) : vf_(
            f,
            rank > 0 ? src0_strides[rank - 1] : 0,
            rank > 0 ? src1_strides[rank - 1] : 0,
            rank > 0 ? dst_strides[rank - 1] : 0,
            rank > 0 ? static_cast<size_t>(dst_sizes[rank - 1]) : (numel == 1 ? 1 : 0)
        )
      , outer_rank_(rank > 0 ? rank - 1 : 0)
      , outer_steps_(0)
    {
        if (rank == 0) {
            outer_steps_ = (numel == 1) ? 1 : 0;
            return;
        }

        for (uint8_t ax = 0; ax < outer_rank_; ++ax) {
            const uint8_t src_dim = outer_rank_ - 1 - ax;
            const int64_t sz  = dst_sizes[src_dim];
            const int64_t s0s = src0_strides[src_dim];
            const int64_t s1s = src1_strides[src_dim];
            const int64_t ds  = dst_strides[src_dim];

            dims_[ax] = {
                sz,
                s0s,
                s1s,
                ds,
                (sz - 1) * s0s,
                (sz - 1) * s1s,
                (sz - 1) * ds
            };
        }

        const int64_t inner_size = dst_sizes[rank - 1];
        if (inner_size > 0) {
            outer_steps_ = numel / static_cast<size_t>(inner_size);
        }
    }

    void operator()(const S0* src0_ptr, const S1* src1_ptr, D* dst_ptr) const noexcept {
        if (outer_steps_ == 0) {
            return;
        }

        int64_t cnt[TANNIC_MAX_CPU_TENSOR_RANK - 1] = {};
        int64_t src0_offs = 0;
        int64_t src1_offs = 0;
        int64_t dst_offs  = 0;

        for (size_t step = 0; step < outer_steps_; ++step) {
            vf_(src0_ptr + src0_offs, src1_ptr + src1_offs, dst_ptr + dst_offs);

            for (uint8_t dim = 0; dim < outer_rank_; ++dim) {
                const dim_t& d = dims_[dim];
                if (++cnt[dim] < d.size) {
                    src0_offs += d.src0_stride;
                    src1_offs += d.src1_stride;
                    dst_offs  += d.dst_stride;
                    break;
                }

                cnt[dim] = 0;
                src0_offs -= d.src0_backtrack;
                src1_offs -= d.src1_backtrack;
                dst_offs  -= d.dst_backtrack;
            }
        }
    }

private:
    MapVV<F, S0, S1, D> vf_;
    dim_t               dims_[TANNIC_MAX_CPU_TENSOR_RANK - 1]{};
    uint8_t             outer_rank_;
    size_t              outer_steps_;
};

#endif