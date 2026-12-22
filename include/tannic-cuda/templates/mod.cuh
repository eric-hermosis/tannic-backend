#pragma once
#include <bit>
#include <cassert>
#include <cstdint>

class Mod {
public:
    __host__ Mod() noexcept
        : multiplier_(0)
        , divisor_(1)
        , shift_(0) {}

    __host__ explicit Mod(uint32_t d) noexcept
        : multiplier_(0)
        , divisor_(d)
        , shift_(0) 
    {
        assert(d > 0 && "Mod divisor must be greater than 0");
        if (d <= 1) {
            return;
        }

        // ceil(log2(d))
        uint32_t p = 63 - std::countl_zero(static_cast<uint64_t>(d));
        if ((1ULL << p) < d) {
            p += 1;
        }

        // m = ceil(2^(64 + p) / d) - 2^64
        __uint128_t one = 1;
        __uint128_t m = ((one << (64 + p)) + d - 1) / d - (one << 64);
        multiplier_ = static_cast<uint64_t>(m);
        shift_ = p;
    }

    __device__ __forceinline__ void operator()(
        uint64_t n,
        uint64_t& q,
        uint64_t& r
    ) const noexcept {
        if (divisor_ <= 1) {
            q = (divisor_ == 1) ? n : 0;
            r = 0;
            return;
        }

        uint64_t t = __umul64hi(n, multiplier_);
        q = (t + ((n - t) >> 1)) >> (shift_ - 1);
        r = n - q * divisor_;
    }

private:
    uint64_t multiplier_;
    uint32_t divisor_;
    uint32_t shift_;
};