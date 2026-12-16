#include "support/test_harness.h"

#include <shelf/core/gpu/wave32_layout.h>
#include <shelf/quantization/codec/e4m3.h>
#include <shelf/quantization/fp8/fp8_frag.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

namespace {

using namespace shelf::gpu::wave32;
using namespace shelf::quantization::fp8;

void check_e4m3(shelf_test::TestContext& ctx) {
    for (uint32_t pair = 0; pair != 65536; ++pair) {
        // Upper bytes must not affect this pair. Check both signs of zero.
        const uint32_t bits = e4m3_pair_unscaled_bits(0xface0000u | pair);
        for (unsigned i = 0; i != 2; ++i) {
            const auto raw = static_cast<uint8_t>(pair >> (8 * i));
            const float expected = shelf::quantization::codec::e4m3_decode_f32(raw);
            const auto half = std::bit_cast<_Float16>(static_cast<uint16_t>(bits >> (16 * i)));
            const float actual = static_cast<float>(half * static_cast<_Float16>(256));
            ctx.check(std::isnan(expected) ? std::isnan(actual)
                                          : std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(expected),
                      "packed E4M3FN pair, including subnormals and negative zero");
        }
    }
}

// Independent of the device-only shuffles. Start at Shelf's *on-disk* byte
// indices, consume four consecutive K tiles, and compare every accumulator
// against a dense, non-symmetric, signed matrix product with a nonzero C.
void check_layout(shelf_test::TestContext& ctx) {
    std::array<int, kFragBlockBytes> a{}, b{};
    int ref[16][16]{};
    int accum[32][8]{};
    for (unsigned row = 0; row < 16; ++row) {
        for (unsigned col = 0; col < 16; ++col) {
            ref[row][col] = 17 * row + 3 * col + 1;
            accum[col + 16 * (row / 8)][row % 8] = ref[row][col];
        }
    }
    for (unsigned row = 0; row < 16; ++row) {
        for (unsigned k = 0; k < 64; ++k) {
            a[fp8_frag_offset(row, k)] = static_cast<int>((row * 3 + k * 7 + row * k) % 17) - 8;
            b[fp8_frag_offset(row, k)] = static_cast<int>((row * 11 + k * 5 + row * k) % 19) - 9;
        }
    }
    for (unsigned tile = 0; tile < 4; ++tile) {
        int afrag[32][16]{}, bfrag[32][16]{};
        for (unsigned lane = 0; lane < 32; ++lane) {
            for (unsigned k = 0; k < 16; ++k) {
                const unsigned half = (k / 8) * 16;
                const unsigned byte = tile * 8 + k % 8;
                afrag[lane][k] = a[(first_operand_row(lane) + half) * kFragLaneBytes + byte];
                bfrag[lane][k] = b[(lane % 16 + half) * kFragLaneBytes + byte];
            }
        }
        for (unsigned lane = 0; lane < 32; ++lane) {
            for (unsigned elem = 0; elem < 8; ++elem) {
                const unsigned rdna3_row = 2 * elem + lane / 16;
                const unsigned row = elem + 8 * (lane / 16);
                const unsigned col = lane % 16;
                const unsigned group = lane & 16u;
                for (unsigned k = 0; k < 16; ++k) {
                    ctx.check(afrag[rdna3_row][k] == afrag[rdna3_row + 16][k] &&
                                  bfrag[col][k] == bfrag[col + 16][k],
                              "full RDNA3 K vector duplicated in both half-waves");
                    accum[lane][elem] += afrag[group + rdna3_row][k] * bfrag[group + col][k];
                    ref[row][col] += a[fp8_frag_offset(row, tile * 16 + k)] *
                                     b[fp8_frag_offset(col, tile * 16 + k)];
                }
                ctx.check(accum[lane][elem] == ref[row][col], "WMMA row/K permutation and accumulation");
            }
        }
    }
}

}  // namespace

int main() {
    shelf_test::TestContext ctx;
    check_e4m3(ctx);
    check_layout(ctx);
    return ctx.finish("test_wave32_layout");
}
