#pragma once

#include <hip/hip_runtime.h>
#include <shelf/core/gpu/wave32_layout.h>

namespace shelf::gpu::wave32 {

// Shelf の公開フラグメント配置は全経路で従来の gfx12 と同じ。
// WMMA と同様に wave32 の全レーンが参加する位置で呼ぶこと。
using F32x2 = float __attribute__((ext_vector_type(2)));
using F32x8 = float __attribute__((ext_vector_type(8)));
using F16x8 = _Float16 __attribute__((ext_vector_type(8)));
using I16x2 = short __attribute__((ext_vector_type(2)));
using I16x8 = short __attribute__((ext_vector_type(8)));
using I32x2 = int __attribute__((ext_vector_type(2)));
using I32x8 = int __attribute__((ext_vector_type(8)));

#if defined(__gfx1151__)
namespace detail {

// uint32 単位のレーン交換で 2 レーン分の K を両方のレーンに複製する。
// 行を並べ替えない第2オペランドでは片側だけを交換する。
template<bool First, class Full, bool Fence = false, class Half>
__device__ __forceinline__ Full expand(Half frag) {
    static_assert(sizeof(Full) == sizeof(Half) * 2);
    constexpr int words = sizeof(Half) / sizeof(int);
    using In = int __attribute__((ext_vector_type(words)));
    using Out = int __attribute__((ext_vector_type(2 * words)));
    // Only used by the 16-tile paged verifier: avoid hoisting all expanded
    // fragments across the page loop. This is a compiler scheduling fence,
    // not lane synchronization or a device memory barrier.
    if constexpr (Fence) __builtin_amdgcn_sched_barrier(0);
    const unsigned lane = __builtin_amdgcn_mbcnt_lo(~0u, 0u);
    const In in = __builtin_bit_cast(In, frag);
    Out both{};
    #pragma unroll
    for (int w = 0; w < words; ++w) {
        if constexpr (First) {
            const unsigned source = first_operand_row(lane);
            both[w] = __shfl(in[w], source, 32);
            both[words + w] = __shfl(in[w], source + 16u, 32);
        } else {
            const int peer = __shfl_xor(in[w], 16, 32);
            both[w] = (lane < 16u) ? in[w] : peer;
            both[words + w] = (lane < 16u) ? peer : in[w];
        }
    }
    return __builtin_bit_cast(Full, both);
}

using H2 = _Float16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ H2 decode2(unsigned x) {
    return __builtin_bit_cast(H2, e4m3_pair_unscaled_bits(x)) * H2{256, 256};
}

__device__ __forceinline__ F16x8 decode8(I32x2 packed) {
    F16x8 out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const H2 xy = decode2(static_cast<unsigned>(packed[i >> 1]) >> (16 * (i & 1)));
        out[2 * i] = xy[0];
        out[2 * i + 1] = xy[1];
    }
    return out;
}

}  // namespace detail
#endif

template<bool Fence = false>
__device__ __forceinline__ F32x8 wmma_f16(F16x8 a, F16x8 b, F32x8 c) {
#if defined(__gfx1151__)
    using Full = _Float16 __attribute__((ext_vector_type(16)));
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
        detail::expand<true, Full, Fence>(a), detail::expand<false, Full, Fence>(b), c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#endif
}

template<bool Fence = false>
__device__ __forceinline__ F32x8 wmma_bf16(I16x8 a, I16x8 b, F32x8 c) {
#if defined(__gfx1151__)
    using Full = short __attribute__((ext_vector_type(16)));
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
        detail::expand<true, Full, Fence>(a), detail::expand<false, Full, Fence>(b), c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#endif
}

// 既存の EXL3-INT8 / LM head は両オペランドとも符号付き、飽和なし。
__device__ __forceinline__ I32x8 wmma_i8(I32x2 a, I32x2 b, I32x8 c) {
#if defined(__gfx1151__)
    using Full = int __attribute__((ext_vector_type(4)));
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
        true, detail::expand<true, Full>(a), true, detail::expand<false, Full>(b), c, false);
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#endif
}

__device__ __forceinline__ F32x8 wmma_fp8(I32x2 a, I32x2 b, F32x8 c) {
#if defined(__gfx1151__)
    return wmma_f16(detail::decode8(a), detail::decode8(b), c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#endif
}

__device__ __forceinline__ F32x2 unpack_fp8(unsigned x, bool high) {
#if defined(__gfx1151__)
    const unsigned v = high ? x >> 16u : x;
    return __builtin_convertvector(detail::decode2(v), F32x2);
#else
    return high ? __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(x), true)
                : __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(x), false);
#endif
}

__device__ __forceinline__ float dot_fp8(unsigned a, unsigned b, float c) {
#if defined(__gfx1151__)
    c = __builtin_amdgcn_fdot2(detail::decode2(a), detail::decode2(b), c, false);
    return __builtin_amdgcn_fdot2(detail::decode2(a >> 16u), detail::decode2(b >> 16u), c, false);
#else
    return __builtin_amdgcn_dot4_f32_fp8_fp8(a, b, c);
#endif
}

__device__ __forceinline__ float dot_bf16(I16x2 a, I16x2 b, float c) {
#if defined(__gfx1151__)
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        c = __fmaf_rn(__uint_as_float(static_cast<unsigned>(a[j]) << 16u),
                      __uint_as_float(static_cast<unsigned>(b[j]) << 16u), c);
    return c;
#else
    return __builtin_amdgcn_fdot2_f32_bf16(a, b, c, false);
#endif
}

}  // namespace shelf::gpu::wave32
