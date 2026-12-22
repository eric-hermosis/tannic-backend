#include <cassert>
#include <cstddef>
#include <array>
#include <complex>
#include <utility>
#include "tannic-cpu/templates/f.hpp"
#include "tannic-cpu/templates/fxy.hpp"
#include "tannic-cpu/ops-binary.h"

namespace {

template<class C, typename S0, typename S1, typename D>
void runBinaryKernel(
    C callback,
    const S0* src0_ptr,
    const S1* src1_ptr,
    D* dst_ptr
) {
    callback(src0_ptr, src1_ptr, dst_ptr);
}

template<class F, typename S0, typename S1, typename D>
void launchScalarKernel(state_t*, value_t* args) {
    const value_t* src0 = &args[0];
    const value_t* src1 = &args[1];
    const value_t* dst = &args[2];

    const S0* src0_ptr = static_cast<const S0*>(src0->address);
    const S1* src1_ptr = static_cast<const S1*>(src1->address);
    D* dst_ptr = static_cast<D*>(dst->address);

    F f;
    MapSS<F, S0, S1, D> cb(f);

    runBinaryKernel(cb, src0_ptr, src1_ptr, dst_ptr);
}

template<class F, typename S0, typename S1, typename D>
void launchVectorKernel(state_t*, value_t* args) {
    const value_t* src0 = &args[0];
    const value_t* src1 = &args[1];
    const value_t* dst = &args[2];

    const S0* src0_ptr = static_cast<const S0*>(src0->address);
    const S1* src1_ptr = static_cast<const S1*>(src1->address);
    D* dst_ptr = static_cast<D*>(dst->address);

    const std::size_t numel = static_cast<std::size_t>(dst->layout.extent);
    const int64_t src0_stride = src0->layout.strides ? src0->layout.strides[0] : 1;
    const int64_t src1_stride = src1->layout.strides ? src1->layout.strides[0] : 1;
    const int64_t dst_stride = dst->layout.strides ? dst->layout.strides[0] : 1;

    F f;
    MapVV<F, S0, S1, D> cb(f, src0_stride, src1_stride, dst_stride, numel); 
    runBinaryKernel(cb, src0_ptr, src1_ptr, dst_ptr);
}

template<class F, typename S0, typename S1, typename D>
void launchTensorKernel(state_t*, value_t* args) {
    const value_t* src0 = &args[0];
    const value_t* src1 = &args[1];
    const value_t* dst = &args[2];

    const S0* src0_ptr = static_cast<const S0*>(src0->address);
    const S1* src1_ptr = static_cast<const S1*>(src1->address);
    D* dst_ptr = static_cast<D*>(dst->address);

    const uint8_t rank = dst->layout.rank;
    const std::size_t numel = static_cast<std::size_t>(dst->layout.extent);

    const int64_t* dst_extents  = dst->layout.extents;
    const int64_t* src0_strides = src0->layout.strides;
    const int64_t* src1_strides = src1->layout.strides;
    const int64_t* dst_strides  = dst->layout.strides;

    F f;
    MapTT<F, S0, S1, D> cb(
        f,
        dst_extents,
        src0_strides,
        src1_strides,
        dst_strides,
        rank,
        numel
    ); 
    runBinaryKernel(cb, src0_ptr, src1_ptr, dst_ptr);
}

template<class F, typename S0, typename S1, typename D>
kernel_t dispatch(const value_t* args) {
    [[maybe_unused]] const value_t& src0 = args[0];
    [[maybe_unused]] const value_t& src1 = args[1];
    const value_t& dst = args[2];

    assert(src0.kind == dst.kind && src1.kind == dst.kind);

    switch (dst.kind) {
        case SCALAR:
            return {.launch = launchScalarKernel<F, S0, S1, D>};

        case VECTOR:
            assert(src0.layout.extent == dst.layout.extent);
            assert(src1.layout.extent == dst.layout.extent);
            return {.launch = launchVectorKernel<F, S0, S1, D>};

        case TENSOR:
            assert(dst.layout.rank > 1);
            assert(src0.layout.extent == dst.layout.extent);
            assert(src0.layout.rank == dst.layout.rank);
            assert(src1.layout.extent == dst.layout.extent);
            assert(src1.layout.rank == dst.layout.rank);
            return {.launch = launchTensorKernel<F, S0, S1, D>};

        default:
            assert(false && "Invalid value kind");
            return {};
    }
}

constexpr std::size_t key(type first, type second) {
    return static_cast<std::size_t>(first) + static_cast<std::size_t>(TYPES) * static_cast<std::size_t>(second);
}

std::size_t key(const value_t* args) noexcept {
    assert(args != nullptr);
    return key(args[0].type, args[1].type);
} 

}