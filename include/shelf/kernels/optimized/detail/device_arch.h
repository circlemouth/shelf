#pragma once

#include <shelf/core/gpu/gfx_arch.h>

#include <atomic>
#include <cstdint>

namespace shelf::kernel::detail {

inline bool device_supports_shelf_wmma() {
    static std::atomic<int8_t> cache[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int8_t v = cache[dev].load(std::memory_order_relaxed);
    if (v != 0) return v == 2;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        ok = ::shelf::gpu::supports_compute(prop);
    }
    cache[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

}
