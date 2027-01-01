#pragma once

// Device helpers of the fixed-point update H += (Acc+G)>>S, Acc = (Acc+G) & (2^S-1), shared by
// mobius_add (mobius.cu) and the cross-GPU relation update of mobiuse-dist. All work on one 32-bit
// word of a plane (4 tori, one coordinate each).

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

// Production builds omit the step probe. train_bin_diag compiles with -DMOBIUSE_DIAG_STEP.
#ifdef MOBIUSE_DIAG_STEP
#include "diag_step_stats.cuh"
#endif

__device__ __forceinline__ uint2 pack_i16x4(int s0, int s1, int s2, int s3) {
    uint2 out;
    out.x = (static_cast<unsigned>(s0) & 0xffffu) | (static_cast<unsigned>(s1) << 16);
    out.y = (static_cast<unsigned>(s2) & 0xffffu) | (static_cast<unsigned>(s3) << 16);
    return out;
}

// Residual + signed sum of the row's grad entries at word w of one plane's int16 grad rows
// (source = grad1 or grad2, words per row); entry = (grad_row << 1) | negate.
__device__ __forceinline__ int4 gather_entries(
    int4 s,
    const uint2* __restrict__ source,
    const int* __restrict__ entries,
    int begin,
    int end,
    int words,
    int w) {
#pragma unroll 4
    for (int e = begin; e < end; ++e) {
        int code = __ldg(entries + e);
        uint2 g = __ldg(source + static_cast<size_t>(code >> 1) * words + w);
        int sign = (code & 1) ? -1 : 1;
        s.x += sign * static_cast<int16_t>(g.x & 0xffffu);
        s.y += sign * static_cast<int16_t>(g.x >> 16);
        s.z += sign * static_cast<int16_t>(g.y & 0xffffu);
        s.w += sign * static_cast<int16_t>(g.y >> 16);
    }
    return s;
}

// Residual word w of a row (4 coordinates): uint32 of 4 bytes (Bytes = 1) or uint2 of 4 int16.
template <int Bytes>
struct Residual {
    using Word = typename std::conditional<Bytes == 1, unsigned, uint2>::type;
    __device__ static int4 load(const Word v) {
        if constexpr (Bytes == 1) {
            return make_int4(static_cast<int>(v & 0xffu), static_cast<int>((v >> 8) & 0xffu),
                static_cast<int>((v >> 16) & 0xffu), static_cast<int>(v >> 24));
        } else {
            return make_int4(static_cast<int16_t>(v.x & 0xffffu), static_cast<int16_t>(v.x >> 16),
                static_cast<int16_t>(v.y & 0xffffu), static_cast<int16_t>(v.y >> 16));
        }
    }
    // s already masked to [0, 2^S).
    __device__ static Word store(int s0, int s1, int s2, int s3) {
        if constexpr (Bytes == 1) {
            return static_cast<unsigned>(s0) | (static_cast<unsigned>(s1) << 8) | (static_cast<unsigned>(s2) << 16) |
                (static_cast<unsigned>(s3) << 24);
        } else {
            return pack_i16x4(s0, s1, s2, s3);
        }
    }
};

// max_step > 0 clamps each coordinate's step to [-max_step, max_step] (the excess is dropped);
// otherwise a step beyond +-127 wraps mod 256 and reverses direction.
// train_bin_diag (-DMOBIUSE_DIAG_STEP) records the pre-clip step, then clamps as usual.
// Production builds skip the probe and only shift and clamp.
__device__ __forceinline__ unsigned step_u8(int s, unsigned lr_shift, int max_step) {
    int step = s >> lr_shift;
#ifdef MOBIUSE_DIAG_STEP
    diag_observe_step(step, max_step);
#endif
    if (max_step > 0) {
        step = min(max(step, -max_step), max_step);
    }
    return static_cast<unsigned>(step) & 0xffu;
}

__device__ __forceinline__ unsigned step_u8x4(int4 s, unsigned lr_shift, int max_step) {
    return step_u8(s.x, lr_shift, max_step) | (step_u8(s.y, lr_shift, max_step) << 8) |
        (step_u8(s.z, lr_shift, max_step) << 16) | (step_u8(s.w, lr_shift, max_step) << 24);
}
