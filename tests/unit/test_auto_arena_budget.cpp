#include "support/test_harness.h"

#include <shelf/core/memory/arena_budget.h>
#include <limits>

int main() {
    shelf_test::TestContext ctx;
    using namespace shelf::gpu;
    constexpr std::size_t gib = 1ull << 30;
    constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
    ctx.check(auto_arena_budget(32 * gib) == 32 * gib - kAutoMarginBytes, "RDNA4 margin");
    ctx.check(auto_arena_budget(gib / 2) == gib / 4, "legacy low VRAM policy");
    ctx.check(auto_arena_budget(gib / 2, 1) == 0, "no room for P2P");
    ctx.check(auto_arena_budget(max, max) == 0, "oversized P2P margin");
    ctx.check(strix_arena_budget(128 * gib, 128 * gib) == 112 * gib, "unified 128 GiB");
    ctx.check(strix_arena_budget(96 * gib, 32 * gib) == 28 * gib, "other host workloads");
    ctx.check(strix_arena_budget(48 * gib, 128 * gib) == 48 * gib - kAutoMarginBytes, "HIP bound");
    ctx.check(strix_arena_budget(48 * gib, 4 * gib) == 2 * gib, "minimum host margin");
    ctx.check(strix_arena_budget(64 * gib, 0) == 0, "missing host budget");
    ctx.check(strix_arena_budget(64 * gib, 2 * gib) == 0, "no host headroom");
    ctx.check(strix_arena_budget(64 * gib, 32 * gib, gib) == 27 * gib, "P2P budget once");
    ctx.check(strix_arena_budget(max, max, max) == 0, "no underflow");
    ctx.check(automatic_arena_bytes(0) == 0, "zero capacity");
    return ctx.finish("test_auto_arena_budget");
}
