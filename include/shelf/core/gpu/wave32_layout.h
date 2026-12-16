#pragma once

#include <cstdint>

#if defined(__HIPCC__)
#define SHELF_WAVE32_HD __host__ __device__
#else
#define SHELF_WAVE32_HD
#endif

namespace shelf::gpu::wave32 {

// RDNA3.5 の出力行は 2*j + (lane>>4)、Shelf の出力行は j + 8*(lane>>4)。
// 第1オペランドの行を先に並べ替えると、C と D は元の並びを保ったまま
// 加算できる。各行の K 前半を lane 0..15、後半を lane 16..31 から取る。
SHELF_WAVE32_HD constexpr unsigned first_operand_row(unsigned lane) noexcept {
    return ((lane & 15u) >> 1u) | ((lane & 1u) << 3u);
}

// E4M3FN (bias 7) two bytes -> two binary16 values (bias 15) scaled by
// 2^-8. Multiplying the pair by exactly 256 restores normal AND subnormal
// values, including -0. Use IEEE half denormals. Promote only 0x7f/0xff
// to NaN before scaling so the finite ±448 codes still decode correctly.
SHELF_WAVE32_HD constexpr uint32_t e4m3_pair_unscaled_bits(uint32_t x) noexcept {
    const uint32_t p = (x & 0x00ffu) | ((x & 0xff00u) << 8u);
    const uint32_t m = p & 0x007f007fu;
    const uint32_t nan = (m + 0x00010001u) & 0x00800080u;
    return ((p & 0x00800080u) << 8u) | ((m | nan) << 7u);
}

}  // namespace shelf::gpu::wave32

#undef SHELF_WAVE32_HD
