#include <shelf/core/memory/arena_budget.h>

#if defined(SHELF_STRIX_HALO)
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#endif

namespace shelf::gpu {

#if defined(SHELF_STRIX_HALO)
namespace {

std::size_t host_available() {
    std::ifstream file("/proc/meminfo");
    std::string line;
    while (std::getline(file, line)) {
        if (!line.starts_with("MemAvailable:")) continue;
        std::istringstream row(line);
        std::string name, unit;
        std::size_t kib = 0;
        if (row >> name >> kib >> unit && unit == "kB" &&
            kib <= (std::numeric_limits<std::size_t>::max() >> 10))
            return kib << 10;
        break;
    }
    return 0;
}

// The kernel may expose system-wide MemAvailable even inside a container.
// Respect finite cgroup v2 limits that are visible in the current namespace.
std::size_t cap_by_cgroup(std::size_t available) {
    namespace fs = std::filesystem;
    const fs::path root = "/sys/fs/cgroup";
    fs::path path = root;
    std::ifstream proc("/proc/self/cgroup");
    std::string line;
    while (std::getline(proc, line)) {
        if (!line.starts_with("0::/")) continue;
        const fs::path relative = fs::path(line.substr(3)).relative_path();
        if (std::find(relative.begin(), relative.end(), "..") == relative.end())
            path /= relative;
        break;
    }
    for (;;) {
        std::size_t limit = 0, used = 0;
        if (std::ifstream(path / "memory.max") >> limit &&
            std::ifstream(path / "memory.current") >> used)
            available = std::min(available, limit > used ? limit - used : 0);
        if (path == root || path.empty()) break;
        path = path.parent_path();
    }
    return available;
}

}  // namespace
#endif

std::size_t automatic_arena_bytes(std::size_t free_hip, std::size_t extra_margin) {
#if defined(SHELF_STRIX_HALO)
    const auto host = cap_by_cgroup(host_available());
    const auto bytes = strix_arena_budget(free_hip, host, extra_margin);
    std::fprintf(stderr,
                 "ARENA Strix Halo: HIP free=%zu host available=%zu auto capacity=%zu bytes\n",
                 free_hip, host, bytes);
    if (bytes == 0)
        std::fprintf(stderr, "Insufficient shared memory or MemAvailable unavailable; "
                             "check system memory and cgroup limits before sizing manually.\n");
    return bytes;
#else
    return auto_arena_budget(free_hip, extra_margin);
#endif
}

}  // namespace shelf::gpu
