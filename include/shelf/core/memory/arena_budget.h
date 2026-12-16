#pragma once

#include <algorithm>
#include <cstddef>

namespace shelf::gpu {

inline constexpr std::size_t kAutoMarginBytes = 820ull << 20;

// On Strix Halo HIP and Linux can be reporting the same physical pages.
// Never add those figures. Explicit sizes bypass this automatic policy.
constexpr std::size_t auto_arena_budget(std::size_t free_hip,
                                        std::size_t extra_margin = 0) noexcept {
    if (free_hip <= kAutoMarginBytes)
        return extra_margin == 0 ? free_hip / 2 : 0;
    return free_hip - kAutoMarginBytes > extra_margin
        ? free_hip - kAutoMarginBytes - extra_margin : 0;
}

constexpr std::size_t strix_arena_budget(std::size_t free_hip,
                                         std::size_t available_host,
                                         std::size_t extra_margin = 0) noexcept {
    constexpr std::size_t gib = 1ull << 30;
    const std::size_t reserve = std::clamp(available_host / 8, 2 * gib, 16 * gib);
    if (available_host <= reserve) return 0;
    const auto capacity = std::min(auto_arena_budget(free_hip), available_host - reserve);
    return capacity > extra_margin ? capacity - extra_margin : 0;
}

// Query available memory only during startup; never in the decode loop.
std::size_t automatic_arena_bytes(std::size_t free_hip, std::size_t extra_margin = 0);

}  // namespace shelf::gpu
