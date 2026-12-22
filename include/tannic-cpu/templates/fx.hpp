#ifndef TANNIC_CPU_TEMPLATES_FX_HPP
#define TANNIC_CPU_TEMPLATES_FX_HPP
#include "def.hpp"
#include "f.hpp"
  
template<class F, typename S, typename D>  
class MapS {
public:
    MapS(F f) : f_(f) {}

    void operator()(const S* src_ptr, D* dst_ptr) const noexcept { 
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
    ) : f_(f)
      , src_stride_(src_stride)
      , dst_stride_(dst_stride)
      , numel_(numel) {}

    void operator()(const S* __restrict src_ptr, D* __restrict dst_ptr) const noexcept {
        for (size_t idx = 0; idx < numel_; ++idx) {
            const int64_t offset = static_cast<int64_t>(idx);
            dst_ptr[offset * dst_stride_] = f_(src_ptr[offset * src_stride_]);
        }
    }   

private:
    F f_;
    int64_t src_stride_;
    int64_t dst_stride_;
    size_t  numel_;
};

template<class F, typename S, typename D>
class MapT {
private:
    struct dim_t {
        int64_t size;
        int64_t src_stride;
        int64_t dst_stride;
        int64_t src_backtrack; 
        int64_t dst_backtrack;
    };

public:
    MapT(
        F f,
        const int64_t* src_sizes,
        const int64_t* src_strides,
        const int64_t* dst_strides,
        uint8_t rank,
        size_t numel
    ) : vf_(
            f,
            rank > 0 ? src_strides[rank - 1] : 0,
            rank > 0 ? dst_strides[rank - 1] : 0,
            rank > 0 ? static_cast<size_t>(src_sizes[rank - 1]) : (numel == 1 ? 1 : 0)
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
            const int64_t sz = src_sizes[src_dim];
            const int64_t ss = src_strides[src_dim];
            const int64_t ds = dst_strides[src_dim];

            dims_[ax] = {
                sz,
                ss,
                ds,
                (sz - 1) * ss,
                (sz - 1) * ds
            };
        }

        const int64_t inner_size = src_sizes[rank - 1];
        if (inner_size > 0) {
            outer_steps_ = numel / static_cast<size_t>(inner_size);
        }
    }

    void operator()(const S* src_ptr, D* dst_ptr) const noexcept {
        if (outer_steps_ == 0) {
            return;
        }

        int64_t cnt[TANNIC_MAX_CPU_TENSOR_RANK - 1] = {};
        int64_t src_offs = 0;
        int64_t dst_offs = 0;

        for (size_t step = 0; step < outer_steps_; ++step) {
            vf_(src_ptr + src_offs, dst_ptr + dst_offs);

            for (uint8_t dim = 0; dim < outer_rank_; ++dim) {
                const dim_t& d = dims_[dim];
                if (++cnt[dim] < d.size) {
                    src_offs += d.src_stride;
                    dst_offs += d.dst_stride;
                    break;
                }

                cnt[dim] = 0;
                src_offs -= d.src_backtrack;
                dst_offs -= d.dst_backtrack;
            }
        }
    } 

private:
    MapV<F, S, D> vf_;
    dim_t         dims_[TANNIC_MAX_CPU_TENSOR_RANK - 1]{};
    uint8_t       outer_rank_;
    size_t        outer_steps_;
};

#endif