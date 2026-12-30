// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

// Immutable snapshots share storage. Writers detach before modifying a snapshot.
// Large buffers live in unlinked temporary files: the last owner closes the file,
// and the kernel also reclaims it if the process is killed.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <fcntl.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "optiq-copy.h"
#include "../util/optiq-env.h"

// What the machine can still give. All the big host allocations of a run are made against this, not only against the budget of
// the buffers: the budget counts the dumps and the streams, and a run also has pinned buffers, the arrays of the MoE stages,
// the engine's host vectors and the allocator's own retention. When the memory that is really available falls below a reserve
// the kernel starts to evict the code and the libraries of the process and everything stops, so the reserve is never handed out: buffers go to files, prefetch waits, the pool is given back.
namespace optiq_mem {
inline size_t read_kb(const char * path, const char * key) {
    size_t kb = 0;
    if (FILE * f = std::fopen(path, "r")) {
        char line[256];
        const size_t k = std::strlen(key);
        while (std::fgets(line, sizeof(line), f)) if (!std::strncmp(line, key, k)) { std::sscanf(line + k, " %zu", &kb); break; }
        std::fclose(f);
    }
    return kb;
}
inline unsigned long long read_ull(const char * path) {       // "max" or an unreadable file: no limit
    unsigned long long v = ULLONG_MAX;
    if (FILE * f = std::fopen(path, "r")) {
        char b[64];
        if (std::fgets(b, sizeof(b), f) && b[0] >= '0' && b[0] <= '9') v = std::strtoull(b, nullptr, 10);
        std::fclose(f);
    }
    return v;
}
// The room left under the memory limit of the cgroup (a container is killed at its own limit, whatever the machine has),
// counting its page cache as reclaimable. SIZE_MAX without a limit.
inline size_t cgroup_headroom() {
#ifdef _WIN32
    return SIZE_MAX;
#else
    unsigned long long limit = read_ull("/sys/fs/cgroup/memory.max"), cur = read_ull("/sys/fs/cgroup/memory.current");
    const char * stat = "/sys/fs/cgroup/memory.stat";
    const char * file_key = "file ";
    if (limit == ULLONG_MAX || cur == ULLONG_MAX) {
        limit = read_ull("/sys/fs/cgroup/memory/memory.limit_in_bytes");
        cur = read_ull("/sys/fs/cgroup/memory/memory.usage_in_bytes");
        stat = "/sys/fs/cgroup/memory/memory.stat";
        file_key = "total_cache ";
    }
    if (limit == ULLONG_MAX || cur == ULLONG_MAX || limit >= (1ULL << 60)) return SIZE_MAX;
    const unsigned long long cache = (unsigned long long) read_kb(stat, file_key);    // memory.stat counts bytes, not kB
    const unsigned long long reclaim = std::min<unsigned long long>(cache, cur);
    return size_t((limit > cur ? limit - cur : 0) + reclaim);
#endif
}
inline std::atomic<long long> & stamp() { static std::atomic<long long> s{0}; return s; }
inline std::atomic<size_t> & cached() { static std::atomic<size_t> v{0}; return v; }
inline long long now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() + 1; }
inline std::atomic<long long> & rss_stamp() { static std::atomic<long long> s{0}; return s; }
inline std::atomic<size_t> & rss_cached() { static std::atomic<size_t> v{0}; return v; }
// Both readings are cached for 100 ms; after the pool or the heap has been given back they are read again at once (a claim that
// was refused for the ceiling and then retried would otherwise see the old footprint, and its buffer would go to a file).
inline void invalidate() { stamp().store(0); rss_stamp().store(0); }
inline size_t available() {                                 // read at most every 100 ms
    const long long t = now_ms();
    if (t - stamp().load() < 100) return cached().load();
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    const size_t a = GlobalMemoryStatusEx(&ms) ? size_t(ms.ullAvailPhys) : size_t(0);
#else
    size_t a = read_kb("/proc/meminfo", "MemAvailable:") * 1024;
    a = std::min(a, cgroup_headroom());
#endif
    cached().store(a); stamp().store(t);
    return a;
}
inline size_t total() {
#ifdef _WIN32
    static const size_t t = [] {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        return GlobalMemoryStatusEx(&ms) ? size_t(ms.ullTotalPhys) : size_t(0);
    }();
    return t;
#else
    static const size_t t = read_kb("/proc/meminfo", "MemTotal:") * 1024;
    return t;
#endif
}
// What this process holds: resident anonymous and shared memory (the pinned buffers of the driver are shared mappings). Read at most
// every 100 ms. On Windows, WorkingSetSize also includes DLL and CUDA mappings (conservative vs Linux RssAnon + RssShmem).
inline size_t process_rss() {
    const long long t = now_ms();
    if (t - rss_stamp().load() < 100) return rss_cached().load();
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    const size_t r = K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc), sizeof(pmc))
                   ? size_t(pmc.WorkingSetSize) : size_t(0);
#else
    const size_t r = (read_kb("/proc/self/status", "RssAnon:") + read_kb("/proc/self/status", "RssShmem:")) * 1024;
#endif
    rss_cached().store(r); rss_stamp().store(t);
    return r;
}
// A ceiling on the footprint of the process, OPTIQ_RAM_CEILING_MB (default 80% of the memory the machine reports). The kernel and
// the cgroup cannot be asked what a hypervisor will tolerate: a machine can be killed from outside at a footprint that the system
// calls available. The ceiling does not depend on what the system says is available.
inline size_t ceiling() {
    static const size_t c = [] {
        if (const long long v = optiq_env_int("OPTIQ_RAM_CEILING_MB", -1, 0, 1LL << 40); v >= 0) return size_t(v) << 20;
        const size_t t = total();
        return t ? t / 100 * 80 : SIZE_MAX;
    }();
    return c;
}
// OPTIQ_RAM_RESERVE_MB; default the larger of 8 GiB and a twelfth of the memory (at most a quarter).
inline size_t reserve() {
    static const size_t r = [] {
        if (const long long v = optiq_env_int("OPTIQ_RAM_RESERVE_MB", -1, 0, 1LL << 40); v >= 0) return size_t(v) << 20;
        const size_t t = total();
        return t ? std::min(std::max(size_t(8) << 30, t / 12), t / 4) : size_t(8) << 30;
    }();
    return r;
}
// glibc keeps what a thread freed in the arena of that thread: with a thread per member (std::async) and blocks of 1-32 MiB,
// the freed ones stay in the arenas of threads that are gone and the process grows by gigabytes per layer. A block of 1 MiB or
// more gets its own mapping (the threshold is fixed here: glibc raises it to 32 MiB by itself when such a block is freed, which
// puts the blocks back in the arenas), the arenas are few, and the heap is trimmed at the end of every stage.
inline void tune_malloc() {
#ifdef __GLIBC__
    if (!optiq_env_bool("OPTIQ_MALLOC_TUNE", true)) return;
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
    mallopt(M_TRIM_THRESHOLD, 64 << 20);
    mallopt(M_ARENA_MAX, 8);
#endif
}
inline void trim_heap() {
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}
}

namespace optiq_storage_detail {
// Without OPTIQ_RAM_MB: 75% of what is available at the start (MemAvailable, and the room under the memory limit of the cgroup
// if there is one). A tiny budget sends every capture to a file mapping, and writing tens of GiB through the page cache of a busy
// machine is throttled by the block layer: the copy workers sat in rq_qos_wait while the GPUs idled. The rest stays for what the
// budget does not count (pinned buffers, the arrays of the MoE stages, the allocator, the page cache of the code and of the
// model's CPU tensors) and for the reserve that is never handed out. A layer needs its carried stream and the dump of a stage in
// memory at once (4 bytes a channel per token each): with less, the dump becomes a file mapping, which cannot be pinned for
// the transfers and is read at disk speed.
inline size_t default_ram_limit() {
    const size_t a = optiq_mem::available();
    return a ? a / 100 * 75 : size_t(1024) << 20;
}
inline std::atomic<bool> & require_ram() { static std::atomic<bool> v{false}; return v; }
inline std::atomic<size_t> & ram_used() { static std::atomic<size_t> n{0}; return n; }
inline size_t ram_limit() {
    static const size_t n = [] {
        const char * s = std::getenv("OPTIQ_RAM_MB");
        if (!s) return default_ram_limit();
        char * end = nullptr;
        const auto v = std::strtoull(s, &end, 10);
        if (*s == '-' || end == s || *end || v > (SIZE_MAX >> 20)) throw std::runtime_error("invalid OPTIQ_RAM_MB");
        return size_t(v) << 20;
    }();
    return n;
}
// Serialize admission for both ordinary and CUDA pinned allocations. Account for
// claims made since the OS sample, including allocations still in flight at refresh.
struct ram_admission {
    std::mutex mutex;
    size_t pending = 0, growth = 0, rss = 0, available = 0;
    std::map<void *, size_t> ordinary;
    long long stamp = 0;
};
inline ram_admission & admission() { static ram_admission a; return a; }
inline size_t page_size() {
#ifdef _WIN32
    static const size_t page = [] {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwPageSize ? size_t(si.dwPageSize) : size_t(4096);
    }();
    return page;
#else
    static const size_t page = size_t(sysconf(_SC_PAGESIZE));
    return page;
#endif
}
// Count only pages not resident at the sample. Partial allocator pages are
// conservatively charged in full; mincore / QueryWorkingSetEx do not touch the payload.
// On Windows, QueryWorkingSetEx.Valid reports working-set membership rather than physical RAM
// residency (standby pages count as nonresident), which is conservative relative to Linux mincore.
inline size_t nonresident_bytes(void * p, size_t n) {
    const size_t page = page_size();
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const size_t prefix = std::min(n, (page - addr % page) % page);
    const size_t pages = (n - prefix) / page;
    size_t missing = n - pages * page;
#ifdef _WIN32
    PSAPI_WORKING_SET_EX_INFORMATION info[1024];
    for (size_t i = 0; i < pages;) {
        const size_t count = std::min(pages - i, size_t(1024));
        for (size_t j = 0; j < count; ++j)
            info[j].VirtualAddress = reinterpret_cast<void *>(addr + prefix + (i + j) * page);
        if (!K32QueryWorkingSetEx(GetCurrentProcess(), info, DWORD(count * sizeof(info[0]))))
            return n;
        for (size_t j = 0; j < count; ++j)
            if (!info[j].VirtualAttributes.Valid) missing += page;
        i += count;
    }
#else
    unsigned char vec[4096];
    for (size_t i = 0; i < pages;) {
        const size_t count = std::min(pages - i, sizeof(vec));
        if (mincore(reinterpret_cast<void *>(addr + prefix + i * page), count * page, vec))
            return n;
        for (size_t j = 0; j < count; ++j)
            if (!(vec[j] & 1)) missing += page;
        i += count;
    }
#endif
    return missing;
}
// Caller holds admission().mutex. Both planning and claims use this budget.
inline size_t incremental_room_locked(ram_admission & a) {
    const size_t old = ram_used().load(), limit = ram_limit();
    const auto now = optiq_mem::now_ms();
    if (!a.stamp || now - a.stamp >= 100 || !optiq_mem::stamp().load() || !optiq_mem::rss_stamp().load()) {
        // Sample residency before RSS: concurrent first touches can then
        // overestimate, rather than disappear between the two samples.
        a.growth = a.pending;
        for (const auto & e : a.ordinary) a.growth += nonresident_bytes(e.first, e.second);
        optiq_mem::invalidate();
        a.rss = optiq_mem::process_rss();
        a.available = optiq_mem::available();
        a.stamp = now;
    }
    const size_t ceiling = optiq_mem::ceiling(), reserve = optiq_mem::reserve();
    const auto remaining = [](size_t budget, size_t used) {
        return budget > used ? budget - used : size_t(0);
    };
    return std::min({remaining(limit, old), remaining(ceiling, old),
                     remaining(remaining(ceiling, a.rss), a.growth),
                     remaining(remaining(a.available, reserve), a.growth)});
}
inline size_t incremental_room() {
    auto & a = admission();
    std::lock_guard<std::mutex> lock(a.mutex);
    return incremental_room_locked(a);
}
inline bool claim(size_t n) {
    auto & a = admission();
    std::lock_guard<std::mutex> lock(a.mutex);
    if (n > incremental_room_locked(a)) return false;
    a.pending += n;
    a.growth += n;
    ram_used().fetch_add(n);
    return true;
}
inline void finish_claim(size_t n, bool success, void * ordinary = nullptr) {
    auto & a = admission();
    std::lock_guard<std::mutex> lock(a.mutex);
    if (success && ordinary) a.ordinary.emplace(ordinary, n);
    a.pending -= n;
    if (!success) {
        a.growth -= n;
        ram_used().fetch_sub(n);
    }
}
inline void unclaim(size_t n) {
    auto & a = admission();
    std::lock_guard<std::mutex> lock(a.mutex);
    ram_used().fetch_sub(n);
    // Refresh rather than subtracting from a sample that may predate this block.
    a.stamp = 0;
}
// Called before a RAM block goes back to the system or to the pool: the driver registration of its pages has to end first.
inline void (*before_free)(void *, size_t) = nullptr;
// Big RAM blocks are kept for the next buffer of about their size instead of going back to the system: a fresh block is
// page-faulted on first touch, and the dump of every stage is tens of GiB. A pooled block is unpinned and discarded with MADV_DONTNEED: the
// kernel may take its pages back when the memory is wanted (the page cache of a big table was starved by pooled blocks that could
// not be reclaimed), and when nobody wants it the block comes back with its address range mapped. Its
// content is garbage either way. It still counts against the budget; it is given back when a claim needs the room (and
// only if that makes the claim succeed).
struct pooled { void * p; size_t bytes; };
inline std::mutex & pool_mutex() { static std::mutex m; return m; }
inline std::vector<pooled> & pool_list() { static std::vector<pooled> v; return v; }
inline std::atomic<size_t> & pool_bytes() { static std::atomic<size_t> n{0}; return n; }
constexpr size_t pool_min = size_t(256) << 20;
#ifdef _WIN32
constexpr size_t virtual_min = size_t(64) << 10;
inline void release_ram(void * p, size_t bytes, bool is_virtual = false) {
    if (before_free) before_free(p, bytes);
    auto & a = admission();
    std::lock_guard<std::mutex> lock(a.mutex);
    a.ordinary.erase(p);
    if (is_virtual) VirtualFree(p, 0, MEM_RELEASE);
    else std::free(p);
    ram_used().fetch_sub(bytes);
    a.stamp = 0;
}
inline void trim_pool() {
    std::lock_guard<std::mutex> lock(pool_mutex());
    for (const auto & e : pool_list()) release_ram(e.p, e.bytes, true);
    pool_list().clear();
    pool_bytes().store(0);
}
inline void * take_pooled(size_t n, size_t & bytes) {
    if (n < pool_min) return nullptr;
    std::lock_guard<std::mutex> lock(pool_mutex());
    auto & v = pool_list();
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < v.size(); ++i) if (v[i].bytes >= n && v[i].bytes <= 4 * n && (best == SIZE_MAX || v[i].bytes < v[best].bytes)) best = i;
    if (best == SIZE_MAX) return nullptr;
    void * p = v[best].p; bytes = v[best].bytes;
    v.erase(v.begin() + best);
    pool_bytes().fetch_sub(bytes);
    if (!VirtualAlloc(p, bytes, MEM_COMMIT, PAGE_READWRITE)) {
        release_ram(p, bytes, true);
        return nullptr;
    }
    return p;
}
#else
inline void release_ram(void * p, size_t bytes) {
    if (before_free) before_free(p, bytes);
    auto & a = admission();
    std::lock_guard<std::mutex> lock(a.mutex);
    a.ordinary.erase(p);
    std::free(p);
    ram_used().fetch_sub(bytes);
    a.stamp = 0;
}
inline void trim_pool() {
    std::lock_guard<std::mutex> lock(pool_mutex());
    for (const auto & e : pool_list()) release_ram(e.p, e.bytes);
    pool_list().clear();
    pool_bytes().store(0);
}
inline void * take_pooled(size_t n, size_t & bytes) {
    if (n < pool_min) return nullptr;
    std::lock_guard<std::mutex> lock(pool_mutex());
    auto & v = pool_list();
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < v.size(); ++i) if (v[i].bytes >= n && v[i].bytes <= 4 * n && (best == SIZE_MAX || v[i].bytes < v[best].bytes)) best = i;
    if (best == SIZE_MAX) return nullptr;
    void * p = v[best].p; bytes = v[best].bytes;
    v.erase(v.begin() + best);
    pool_bytes().fetch_sub(bytes);
    return p;
}
#endif
inline bool claim_evicting(size_t n) {
    if (claim(n)) return true;
    const size_t pooled_now = pool_bytes().load(), used = ram_used().load();
    if (!pooled_now || pooled_now > used || n > ram_limit() || used - pooled_now > ram_limit() - n) return false;
    trim_pool();
    optiq_mem::invalidate();
    return claim(n);
}
// With 4 KiB pages the first touch of every page of a big block is a fault, which is slow on a virtual machine. 2 MiB pages touch much
// faster on an idle machine, but when the memory is full of page cache (as it is during a run: the model's file) every such fault
// compacts memory synchronously with the default defrag=madvise, and the capture slows down many times over. So it is opt-in: OPTIQ_HUGEPAGES=1, for a machine with
// /sys/kernel/mm/transparent_hugepage/defrag set to defer+madvise or with free memory to spare.
inline void * alloc_ram(size_t n) {
#ifdef _WIN32
    if (n >= virtual_min) return VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    return std::malloc(n);
#else
    constexpr size_t huge = size_t(2) << 20;
    static const bool want = optiq_env_bool("OPTIQ_HUGEPAGES", false);
    if (!want || n < 8 * huge) return std::malloc(n);
    void * p = nullptr;
    if (posix_memalign(&p, huge, n)) return nullptr;
#ifdef MADV_HUGEPAGE
    madvise(p, n, MADV_HUGEPAGE);
#endif
    return p;
#endif
}
struct block {
    void * p = nullptr;
    size_t bytes = 0;
#ifdef _WIN32
    bool virtual_ram = false;
#else
    int fd = -1;
#endif
    bool mapped = false;
    bool trimmed = false;
    size_t tail_charge = 0;
    ~block() {
#ifdef _WIN32
        if (mapped) { if (p) UnmapViewOfFile(p); }
        else if (p) {
            if (!trimmed && virtual_ram && bytes >= pool_min) {
                try {
                    if (before_free) before_free(p, bytes);
                    {
                        auto & a = admission();
                        std::lock_guard<std::mutex> lock(a.mutex);
                        VirtualFree(p, bytes, MEM_DECOMMIT);
                        a.stamp = 0;
                    }
                    std::lock_guard<std::mutex> lock(pool_mutex());
                    pool_list().push_back({p, bytes});
                    pool_bytes().fetch_add(bytes);
                    p = nullptr;
                } catch (...) {}
            }
            if (p) release_ram(p, bytes + tail_charge, virtual_ram);
        }
#else
        if (mapped) { if (p) munmap(p, bytes); }
        else if (p) {
            if (!trimmed && bytes >= pool_min) {
                try {
                    if (before_free) before_free(p, bytes);       // pinned pages cannot be reclaimed
#ifdef MADV_DONTNEED
                    // Discard only complete payload pages, never allocator metadata.
                    const size_t page = size_t(sysconf(_SC_PAGESIZE));
                    const size_t prefix = (page - reinterpret_cast<uintptr_t>(p) % page) % page;
                    if (bytes > prefix && (bytes - prefix) / page) {
                        auto & a = admission();
                        std::lock_guard<std::mutex> lock(a.mutex);
                        madvise(static_cast<char *>(p) + prefix, (bytes - prefix) / page * page, MADV_DONTNEED);
                        a.stamp = 0;
                    }
#endif
                    std::lock_guard<std::mutex> lock(pool_mutex());
                    pool_list().push_back({p, bytes});
                    pool_bytes().fetch_add(bytes);
                    p = nullptr;
                } catch (...) {}
            }
            if (p) release_ram(p, bytes + tail_charge);
        }
        if (fd >= 0) close(fd);
#endif
    }
    // Retire complete unused tail pages without allocating a second payload.
    // malloc still owns the virtual range; a trimmed block must never enter the pool.
    void trim_tail(size_t keep) {
        if (keep >= bytes) return;
        const size_t page = page_size();
        const size_t pad = (page - (reinterpret_cast<uintptr_t>(p) + keep) % page) % page;
        if (pad >= bytes - keep) return;
        const size_t retained = keep + pad;
#ifdef _WIN32
        // Win32 cannot partially unmap a file view in place (remapping would move p), and sub-64 KiB
        // blocks live on the CRT heap; both are no-ops so trimmed tails (e.g. legacy_q_backing) stay
        // until ~block() releases the backing.
        if (mapped || !virtual_ram) return;
        const size_t discard = (bytes - retained) / page * page;
        if (!discard) return;
        if (before_free) before_free(p, bytes);
        auto & a = admission();
        std::lock_guard<std::mutex> lock(a.mutex);
        if (!VirtualFree(static_cast<char *>(p) + retained, discard, MEM_DECOMMIT)) return;
        tail_charge += bytes - retained - discard;
        const size_t released = discard;
        auto it = a.ordinary.find(p);
        if (it == a.ordinary.end()) std::terminate();
        bytes = retained;
        it->second = retained;
        ram_used().fetch_sub(released);
        trimmed = true;
        a.stamp = 0;
#else
        if (mapped) {
            if (munmap(static_cast<char *>(p) + retained, bytes - retained) == 0) bytes = retained;
            return;
        }
        const size_t discard = (bytes - retained) / page * page;
        if (!discard) return;
        if (before_free) before_free(p, bytes);
        auto & a = admission();
        std::lock_guard<std::mutex> lock(a.mutex);
        if (madvise(static_cast<char *>(p) + retained, discard, MADV_DONTNEED) != 0) return;
        tail_charge += bytes - retained - discard;
        const size_t released = discard;
        auto it = a.ordinary.find(p);
        if (it == a.ordinary.end()) std::terminate();
        bytes = retained;
        it->second = retained;
        ram_used().fetch_sub(released);
        trimmed = true;
        a.stamp = 0;
#endif
    }
    explicit block(size_t n, bool file = false) : bytes(n) {
        if (!file) {
            size_t pooled_bytes = 0;
            if (void * q = take_pooled(n, pooled_bytes)) {
                p = q; bytes = pooled_bytes;
#ifdef _WIN32
                virtual_ram = true;
#endif
                return;
            }
            if (claim_evicting(n)) {
                p = alloc_ram(n);
#ifdef _WIN32
                virtual_ram = (p != nullptr && n >= virtual_min);
#endif
                try { finish_claim(n, p != nullptr, p); }
                catch (...) {
#ifdef _WIN32
                    if (p) { if (virtual_ram) VirtualFree(p, 0, MEM_RELEASE); else std::free(p); }
#else
                    std::free(p);
#endif
                    p = nullptr; finish_claim(n, false); throw;
                }
                if (p) return;
                // The budget let the buffer in, but the system refused the
                // memory: on Windows, the commit limit, which the budget
                // does not read. Go on to the scratch file, as for a buffer
                // the budget refused.
                if (require_ram().load())
                    throw std::runtime_error(
                        "looped OptiQ: the system refused " +
                        std::to_string(n) + " bytes of RAM within the "
                        "budget; refusing scratch-file offload");
            }
        }
        if (require_ram().load()) throw std::runtime_error("looped OptiQ: RAM budget exhausted; refusing scratch-file offload");
#ifdef _WIN32
        const wchar_t * env = _wgetenv(L"OPTIQ_OFFLOAD_DIR");
        const auto dir = env && *env ? std::filesystem::path(env) : std::filesystem::temp_directory_path();
#else
        const char * env = std::getenv("OPTIQ_OFFLOAD_DIR");
        const auto dir = env && *env ? std::filesystem::path(env) : std::filesystem::temp_directory_path();
#endif
        std::filesystem::create_directories(dir);
#ifdef _WIN32
        if (n > size_t(std::numeric_limits<LONGLONG>::max())) throw std::length_error("OptiQ scratch file too large");
        static std::atomic<uint64_t> seq{0};
        const DWORD pid = GetCurrentProcessId();
        HANDLE hfile = INVALID_HANDLE_VALUE;
        for (int attempt = 0; attempt < 1024; ++attempt) {
            const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
            const auto wpath = (dir / ("optiq-" + std::to_string(pid) + "-" + std::to_string(id) + ".tmp")).wstring();
            hfile = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
            if (hfile != INVALID_HANDLE_VALUE) break;
            const DWORD err = GetLastError();
            if (err != ERROR_FILE_EXISTS) throw std::system_error(int(err), std::system_category(), "create OptiQ scratch file");
        }
        if (hfile == INVALID_HANDLE_VALUE) throw std::runtime_error("create OptiQ scratch file: name collision limit");
        LARGE_INTEGER li{};
        li.QuadPart = LONGLONG(n);
        if (!SetFilePointerEx(hfile, li, nullptr, FILE_BEGIN) || !SetEndOfFile(hfile)) {
            const DWORD err = GetLastError();
            CloseHandle(hfile);
            throw std::system_error(int(err), std::system_category(), "reserve OptiQ scratch space");
        }
        const uint64_t n64 = uint64_t(n);
        HANDLE hmap = CreateFileMappingW(hfile, nullptr, PAGE_READWRITE, DWORD(n64 >> 32), DWORD(n64 & 0xffffffffu), nullptr);
        if (!hmap) {
            const DWORD err = GetLastError();
            CloseHandle(hfile);
            throw std::system_error(int(err), std::system_category(), "create OptiQ scratch mapping");
        }
        p = MapViewOfFile(hmap, FILE_MAP_ALL_ACCESS, 0, 0, n);
        const DWORD map_err = p ? 0 : GetLastError();
        // The view holds kernel references to section and file; DELETE_ON_CLOSE removes the file on UnmapViewOfFile.
        CloseHandle(hmap);
        CloseHandle(hfile);
        if (!p) throw std::system_error(int(map_err), std::system_category(), "map OptiQ scratch file");
        mapped = true;
#else
        std::string path = (dir / "optiq-XXXXXX").string();
        std::vector<char> name(path.begin(), path.end()); name.push_back(0);
        fd = mkstemp(name.data());
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "create OptiQ scratch file");
        unlink(name.data());
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        if (n > size_t(std::numeric_limits<off_t>::max())) { close(fd); fd = -1; throw std::length_error("OptiQ scratch file too large"); }
        // Reserve real space before touching the mapping; ENOSPC must not become SIGBUS.
        int err = posix_fallocate(fd, 0, off_t(n));
        if (err) { close(fd); fd = -1; throw std::system_error(err, std::generic_category(), "reserve OptiQ scratch space"); }
        p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { p = nullptr; const int e = errno; close(fd); fd = -1; throw std::system_error(e, std::generic_category(), "map OptiQ scratch file"); }
        mapped = true;
        // The mapping keeps the unlinked inode alive; no descriptor per sequence.
        close(fd); fd = -1;
#endif
    }
};
}

namespace optiq_mem {
// Set by the monitor when the available memory has stayed below a quarter of the reserve for OPTIQ_RAM_ABORT_S seconds (default
// 30; 0 turns it off): giving the pool and the heap back did not help, and a machine in that state is killed by its hypervisor
// or its container, with whatever the layer had done. The run stops itself instead, at a point where it can: the rows of the
// layers that are finished are on disk and the run is taken up again with --ol-from and --ol-load-rows.
inline std::atomic<bool> & exhausted() { static std::atomic<bool> f{false}; return f; }
inline void check_exhausted() { if (exhausted().load()) throw std::runtime_error("the memory is exhausted"); }
// Give back what can be given back: the pool of big blocks, the recycled arrays, what the allocator keeps.
inline void shed() {
    optiq_storage_detail::trim_pool();
    optiq_array_pool_trim();
    trim_heap();
    invalidate();
}
// A reservation for a host allocation that is about to be touched (the gather of the input rows of an expert, a prefetched
// batch). MemAvailable only falls when the pages are written, so the reservations in flight are counted too (a little too
// carefully: an array already written is counted twice). If it does not fit with the reserve, the pool and the allocator are
// shed first, and then the caller waits for the holders to finish; the first holder is never made to wait, and nobody waits
// for ever (after OPTIQ_RAM_WAIT_S, default 120, it goes on and says so). Acquire in the order the items will be used, release
// when the item is used up, and the oldest holder can always finish.
class gate {
    size_t held = 0;
    bool refused = false;
    struct state { std::mutex m; std::condition_variable cv; size_t in_flight = 0; };
    static state & st() { static state s; return s; }
public:
    gate() = default;
    // wait = false: take the reservation only if it fits now (for an item prepared ahead that nobody needs yet); ok() says
    // whether it was taken. The oldest item, the one that is needed, is acquired with wait = true.
    explicit gate(size_t bytes, const char * what = "", bool wait = true) : held(bytes) {
        if (!bytes) return;
        state & s = st();
        static const long limit_s = (long) optiq_env_int("OPTIQ_RAM_WAIT_S", 120, 0, 1 << 30);
        const auto t0 = std::chrono::steady_clock::now();
        bool shed_done = false;
        std::unique_lock<std::mutex> lock(s.m);
        for (;;) {
            if (s.in_flight == 0 || (available() >= reserve() + s.in_flight + bytes && process_rss() + s.in_flight + bytes <= ceiling())) break;
            if (!shed_done) { lock.unlock(); shed(); lock.lock(); shed_done = true; continue; }
            if (!wait) { held = 0; refused = true; return; }
            if (exhausted().load()) break;                 // the run is being stopped: the caller finds out at its next check
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(limit_s)) {
                std::fprintf(stderr, "optiq: %s waited %ld s for %zu MiB of memory (available %zu MiB, reserve %zu MiB), going on\n", what, limit_s,
                             bytes >> 20, available() >> 20, reserve() >> 20);
                break;
            }
            s.cv.wait_for(lock, std::chrono::milliseconds(200));
            invalidate();
        }
        s.in_flight += bytes;
    }
    gate(const gate &) = delete;
    gate & operator=(const gate &) = delete;
    gate(gate && o) noexcept : held(o.held), refused(o.refused) { o.held = 0; o.refused = false; }
    gate & operator=(gate && o) noexcept { if (this != &o) { release(); held = o.held; refused = o.refused; o.held = 0; o.refused = false; } return *this; }
    bool ok() const { return !refused; }
    ~gate() { release(); }
    void release() {
        if (!held) return;
        state & s = st();
        { std::lock_guard<std::mutex> lock(s.m); s.in_flight -= std::min(s.in_flight, held); }
        held = 0;
        s.cv.notify_all();
    }
};
// What a run holds, for the log at the end of a stage: resident anonymous memory, the budget of the buffers (and the pooled part
// of it), what is available, and what the allocator keeps although the program freed it (fordblks: free chunks inside the
// arenas, the number that grows when threads leave fragments behind).
inline std::string report() {
    const double gib = 1.0 / (1024.0 * 1024.0 * 1024.0);
#ifdef _WIN32
    const double anon = double(process_rss()) * gib;
#else
    const double anon = double(read_kb("/proc/self/status", "RssAnon:") * 1024) * gib;
#endif
    double in_use = 0, kept = 0;
#ifdef __GLIBC__
#if __GLIBC_PREREQ(2, 33)
    const struct mallinfo2 mi = mallinfo2();
    in_use = double(mi.uordblks) * gib; kept = double(mi.fordblks) * gib;
#endif
#endif
    char buf[256];
    std::snprintf(buf, sizeof(buf), "memory: resident anon %.1f GiB, buffers %.1f GiB of %.1f (pooled %.1f), malloc in use %.1f / kept free %.1f GiB, available %.1f GiB (reserve %.1f)",
                  anon, double(optiq_storage_detail::ram_used().load()) * gib, double(optiq_storage_detail::ram_limit()) * gib,
                  double(optiq_storage_detail::pool_bytes().load()) * gib, in_use, kept, double(available()) * gib, double(reserve()) * gib);
    return buf;
}
// A thread that gives the pool and the heap back when the available memory is below the reserve, whoever is holding it.
// Started once; it ends with the process, before the statics it uses are destroyed.
inline void start_monitor() {
    struct monitor {
        std::atomic<bool> stop{false};
        std::thread t;
        monitor() {
            t = std::thread([this] {
                const long abort_s = (long) optiq_env_int("OPTIQ_RAM_ABORT_S", 30, 0, 1 << 30);
                long long low_since = 0;
                while (!stop.load()) {
                    for (int i = 0; i < 5 && !stop.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    invalidate();
                    const size_t a = available();
                    if (a < reserve() || process_rss() > ceiling()) shed();
                    if (abort_s > 0 && a < reserve() / 4) {
                        const long long now = now_ms();
                        if (!low_since) low_since = now;
                        else if (now - low_since > abort_s * 1000 && !exhausted().exchange(true))
                            std::fprintf(stderr, "optiq: the memory is exhausted (available %zu MiB, a quarter of the reserve is %zu MiB, for %ld s); "
                                         "stopping. The rows of the finished layers are in the output directory: continue with "
                                         "--ol-from <first layer without rows> --ol-load-rows <that directory>\n", a >> 20, (reserve() / 4) >> 20, abort_s);
                    } else {
                        low_since = 0;
                    }
                }
            });
        }
        ~monitor() { stop.store(true); if (t.joinable()) t.join(); }
    };
    static const bool once = [] {
        optiq_storage_detail::pool_mutex(); optiq_storage_detail::pool_list(); optiq_storage_detail::pool_bytes();   // created before the monitor, destroyed after it
        optiq_array_pool_detail::pool();
        static monitor m;
        return true;
    }();
    (void) once;
}
// The facts the budget is made of, for the log at the start of a run.
inline std::string describe() {
    const double gib = 1.0 / (1024.0 * 1024.0 * 1024.0);
    const size_t head = cgroup_headroom();
    char limit[64];
    if (head == SIZE_MAX) std::snprintf(limit, sizeof(limit), "no cgroup limit");
    else std::snprintf(limit, sizeof(limit), "cgroup headroom %.1f GiB", double(head) * gib);
    char buf[320];
#ifdef _WIN32
    const size_t avail_start = available();
#else
    const size_t avail_start = read_kb("/proc/meminfo", "MemAvailable:") * 1024;
#endif
    std::snprintf(buf, sizeof(buf), "memory at the start: total %.1f GiB, available %.1f GiB (%s), reserve %.1f GiB, ceiling of the process %.1f GiB, budget of the buffers %.1f GiB",
                  double(total()) * gib, double(avail_start) * gib, limit, double(reserve()) * gib,
                  double(ceiling()) * gib, double(optiq_storage_detail::ram_limit()) * gib);
    return buf;
}
// Call first in main, before any thread.
inline void init() {
    tune_malloc();
    start_monitor();
}
}

template<class T> class optiq_buffer {
    static_assert(std::is_trivially_copyable<T>::value, "OptiQ storage holds scalar data");
    std::shared_ptr<optiq_storage_detail::block> b;
    size_t len = 0;
    void writable(size_t capacity) {
        if (capacity > SIZE_MAX / sizeof(T)) throw std::length_error("OptiQ buffer size overflow");
        const size_t bytes = capacity * sizeof(T);
        if (b && b.unique() && bytes <= b->bytes) return;
        if (!bytes) return;
        auto next = std::make_shared<optiq_storage_detail::block>(bytes, b && b->mapped);
        if (len) optiq_parallel_copy(next->p, b->p, len * sizeof(T));
        b = std::move(next);
    }
public:
    using value_type = T;
    using iterator = T *;
    using const_iterator = const T *;
    optiq_buffer() = default;
    optiq_buffer(const optiq_buffer &) = default;
    optiq_buffer & operator=(const optiq_buffer &) = default;
    optiq_buffer(optiq_buffer && other) noexcept : b(std::move(other.b)), len(other.len) { other.len = 0; }
    optiq_buffer & operator=(optiq_buffer && other) noexcept {
        if (this != &other) { b = std::move(other.b); len = other.len; other.len = 0; }
        return *this;
    }
    explicit optiq_buffer(size_t n, T value = T{}) { resize(n, value); }
    size_t size() const { return len; }
    size_t capacity() const { return b ? b->bytes / sizeof(T) : 0; }
    bool empty() const { return len == 0; }
    bool file_backed() const { return b && b->mapped; }
    const T * data() const { return b ? static_cast<const T *>(b->p) : nullptr; }
    T * data() { writable(capacity()); return b ? static_cast<T *>(b->p) : nullptr; }
    const T * begin() const { return data(); }
    const T * end() const { return len ? data() + len : data(); }
    T * begin() { return data(); }
    T * end() { return len ? data() + len : data(); }
    const T & operator[](size_t n) const { return data()[n]; }
    T & operator[](size_t n) { return data()[n]; }
    void reserve(size_t n) { if (n > capacity()) writable(n); }
    void resize_uninitialized(size_t n) { writable(std::max(n, capacity())); len = n; }
    void resize(size_t n, T value = T{}) {
        const size_t old = len; resize_uninitialized(n);
        if (n > old) std::fill(data() + old, data() + n, value);
    }
    void trim_tail(size_t n) {
        if (n > len || !b || !b.unique()) throw std::logic_error("OptiQ trim requires unique backing");
        b->trim_tail(n * sizeof(T));
        len = n;
    }
    void clear() { b.reset(); len = 0; }
    void assign(size_t n, T value) { clear(); resize(n, value); }
    template<class It> void assign(It first, It last) {
        const size_t n = size_t(std::distance(first, last));
        clear(); resize_uninitialized(n); if (n) std::copy(first, last, data());
    }
    template<class It> void insert(T * where, It first, It last) {
        if (where != end()) throw std::logic_error("OptiQ storage only supports append");
        const size_t n = size_t(std::distance(first, last)), old = len;
        if (n > SIZE_MAX - old) throw std::length_error("OptiQ append size overflow");
        resize_uninitialized(old + n); if (n) std::copy(first, last, data() + old);
    }
    void swap(optiq_buffer & other) noexcept { b.swap(other.b); std::swap(len, other.len); }
};
