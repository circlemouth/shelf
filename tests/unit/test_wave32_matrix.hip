#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/core/gpu/wave32_matrix.h>
#include <shelf/quantization/codec/e4m3.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

namespace wave = shelf::gpu::wave32;

struct Results {
    float f16[512], bf16[512], fp8[512];
    int i8[512];
    float unpack[256], dot8[64], dot16[64];
};

__host__ __device__ int lhs(int row, int k, int wave_id) {
    return (row * 7 + k * 11 + row * k + 3 * wave_id) % 17 - 8;
}

__host__ __device__ int rhs(int k, int col, int wave_id) {
    return (col * 5 + k * 7 + col * k + 1 + wave_id) % 13 - 6;
}

__device__ unsigned e4m3_int(int v) {
    // Exactly representable integers 0..8; no device-side encoder under test.
    const unsigned mag = v < 0 ? -v : v;
    const unsigned bits = mag == 0 ? 0 : mag == 1 ? 0x38 : mag < 4 ? 0x40 + 4 * (mag - 2)
                                                                   : 0x48 + 2 * (mag - 4);
    return bits | (v < 0 ? 0x80u : 0u);
}

__device__ short bf16_int(int v) {
    return static_cast<short>(__float_as_uint(static_cast<float>(v)) >> 16);
}

// 2-D block: lane identity must not depend on threadIdx.x alone.
__global__ void check_tiles(Results* result) {
    const int tid = threadIdx.x + 16 * threadIdx.y;
    const int wave_id = tid / 32;
    const int lane = tid % 32;
    const int col = lane % 16;
    const int base = (lane / 16) * 8;
    wave::F32x8 f{}, bf{}, fp{};
    wave::I32x8 ints{};
    for (int j = 0; j < 8; ++j) {
        const int c = (base + j) * 19 + 3 * col + 1 + 100 * wave_id;
        f[j] = bf[j] = fp[j] = c;
        ints[j] = c;
    }
    for (int tile = 0; tile < 4; ++tile) {
        wave::F16x8 ah{}, bh{};
        wave::I16x8 ab{}, bb{};
        wave::I32x2 afp{}, bfp{}, ai{}, bi{};
        for (int j = 0; j < 8; ++j) {
            const int k = 16 * tile + base + j;
            const int a = lhs(col, k, wave_id);
            const int b = rhs(k, col, wave_id);
            const int shift = 8 * (j % 4);
            ah[j] = a;
            bh[j] = b;
            ab[j] = bf16_int(a);
            bb[j] = bf16_int(b);
            afp[j / 4] |= e4m3_int(a) << shift;
            bfp[j / 4] |= e4m3_int(b) << shift;
            ai[j / 4] |= static_cast<unsigned>(a & 255) << shift;
            bi[j / 4] |= static_cast<unsigned>(b & 255) << shift;
        }
        f = wave::wmma_f16(ah, bh, f);
        bf = wave::wmma_bf16(ab, bb, bf);
        fp = wave::wmma_fp8(afp, bfp, fp);
        ints = wave::wmma_i8(ai, bi, ints);
    }
    for (int j = 0; j < 8; ++j) {
        const int slot = 256 * wave_id + 16 * (base + j) + col;
        result->f16[slot] = f[j];
        result->bf16[slot] = bf[j];
        result->fp8[slot] = fp[j];
        result->i8[slot] = ints[j];
    }
    const unsigned bytes = static_cast<unsigned>(tid * 4) * 0x01010101u + 0x03020100u;
    const auto lo = wave::unpack_fp8(bytes, false);
    const auto hi = wave::unpack_fp8(bytes, true);
    result->unpack[tid * 4 + 0] = lo[0];
    result->unpack[tid * 4 + 1] = lo[1];
    result->unpack[tid * 4 + 2] = hi[0];
    result->unpack[tid * 4 + 3] = hi[1];
    // (-1,2,-3,4) dot (2,-1,4,-3) and (2,-3) dot (-1,4).
    result->dot8[tid] = wave::dot_fp8(0x48c440b8u, 0xc448b840u, tid);
    result->dot16[tid] = wave::dot_bf16({bf16_int(2), bf16_int(-3)}, {bf16_int(-1), bf16_int(4)}, tid);
}

void check_hip(hipError_t err, const char* action) {
    if (err == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", action, hipGetErrorString(err));
    std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
    const bool probe_only = argc == 2 && std::string_view(argv[1]) == "--probe-device";
    if (argc != 1 && !probe_only) {
        std::fprintf(stderr, "usage: %s [--probe-device]\n", argv[0]);
        return 2;
    }
    int count = 0;
    const auto status = hipGetDeviceCount(&count);
    if (status == hipErrorNoDevice || (status == hipSuccess && count == 0)) {
        std::puts("SKIP: no HIP GPU");
        return 77;
    }
    check_hip(status, "hipGetDeviceCount");
    hipDeviceProp_t prop{};
    check_hip(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    if (!shelf::gpu::supports_compute(prop) || prop.warpSize != 32) {
        std::fprintf(stderr, "wrong GPU: %s wave%d (expected %s)\n",
                     prop.gcnArchName, prop.warpSize, shelf::gpu::compute_target());
        return 1;
    }
    if (probe_only) {
        if (count != 1) {
            std::fprintf(stderr, "expected one visible HIP GPU, got %d\n", count);
            return 1;
        }
        std::printf("HIP device: %s, wave%d\n", prop.gcnArchName, prop.warpSize);
        return 0;
    }

    Results host{};
    Results* device{};
    check_hip(hipMalloc(&device, sizeof(host)), "hipMalloc");
    check_hip(hipMemset(device, 0xff, sizeof(host)), "hipMemset");
    hipLaunchKernelGGL(check_tiles, dim3(1), dim3(16, 4), 0, nullptr, device);
    check_hip(hipGetLastError(), "launch");
    check_hip(hipMemcpy(&host, device, sizeof(host), hipMemcpyDeviceToHost), "download");
    check_hip(hipFree(device), "hipFree");

    int matrix_errors = 0, unpack_errors = 0, dot_errors = 0;
    for (int idx = 0; idx < 512; ++idx) {
        const int wave_id = idx / 256;
        const int row = idx / 16 % 16;
        const int col = idx % 16;
        int expected = row * 19 + 3 * col + 1 + 100 * wave_id;
        for (int k = 0; k < 64; ++k) expected += lhs(row, k, wave_id) * rhs(k, col, wave_id);
        if (host.f16[idx] != expected || host.bf16[idx] != expected ||
            host.fp8[idx] != expected || host.i8[idx] != expected) {
            if (matrix_errors++ < 8) {
                std::fprintf(stderr, "wave%d [%d,%d]: expected %d, f16 %.9g bf16 %.9g fp8 %.9g i8 %d\n",
                             wave_id, row, col, expected, host.f16[idx], host.bf16[idx],
                             host.fp8[idx], host.i8[idx]);
            }
        }
    }
    for (int code = 0; code < 256; ++code) {
        const float ref = shelf::quantization::codec::e4m3_decode_f32(static_cast<uint8_t>(code));
        const float have = host.unpack[code];
        if (std::isnan(ref) ? !std::isnan(have) : std::bit_cast<uint32_t>(ref) != std::bit_cast<uint32_t>(have)) {
            if (unpack_errors++ < 8)
                std::fprintf(stderr, "E4M3FN byte %d: expected %.9g, got %.9g\n", code, ref, have);
        }
    }
    for (int t = 0; t < 64; ++t) {
        if (host.dot8[t] != t - 28 || host.dot16[t] != t - 14) {
            if (dot_errors++ < 8)
                std::fprintf(stderr, "dot lane %d: fp8 %.9g bf16 %.9g\n", t, host.dot8[t], host.dot16[t]);
        }
    }
    if (matrix_errors || unpack_errors || dot_errors) {
        std::fprintf(stderr, "mismatches: WMMA cells %d/512, FP8 bytes %d/256, dot lanes %d/64\n",
                     matrix_errors, unpack_errors, dot_errors);
        return 1;
    }
    std::printf("PASS: %s wave32 | 4x512 WMMA outputs, 256 FP8 bytes, 128 dots\n", prop.gcnArchName);
    return 0;
}
