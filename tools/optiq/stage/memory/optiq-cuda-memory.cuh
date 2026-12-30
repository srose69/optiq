// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <vector>
#include "optiq-copy.h"
#include "../util/optiq-env.h"
#include "optiq-storage.h"

// Track every temporary allocation, including the ones made before an error.
// Explicit frees remove entries; persistent shared-A state must be detached.
struct oq_cuda_allocations;
inline thread_local oq_cuda_allocations * oq_current_allocations = nullptr;       // (inline: one for all the translation units of the engine)
struct oq_cuda_allocations {
    struct entry { void * p; int device; size_t bytes; };
    std::vector<entry> live;
    size_t limit = SIZE_MAX, external = 0, allocated = 0;
    oq_cuda_allocations * previous = oq_current_allocations;
    oq_cuda_allocations() { oq_current_allocations = this; }
    oq_cuda_allocations(const oq_cuda_allocations &) = delete;
    oq_cuda_allocations & operator=(const oq_cuda_allocations &) = delete;
    void forget(void * p) {
        const auto it = std::find_if(live.begin(), live.end(), [=](const entry & e) { return e.p == p; });
        if (it != live.end()) { allocated -= it->bytes; live.erase(it); }
    }
    ~oq_cuda_allocations() {
        int original = 0; cudaGetDevice(&original);
        std::array<bool, 16> touched{};
        for (const auto & e : live) {
            cudaSetDevice(e.device);
            cudaFreeAsync(e.p, cudaStreamPerThread);
            if (e.device >= 0 && e.device < 16) touched[e.device] = true;
        }
        for (int d = 0; d < 16; ++d) if (touched[d]) {
            cudaSetDevice(d); cudaStreamSynchronize(cudaStreamPerThread);
        }
        cudaSetDevice(original);
        oq_current_allocations = previous;
    }
};

static size_t oq_env_mb(const char * key, size_t fallback) {
    const char * s = std::getenv(key);
    if (!s) return fallback;
    char * end = nullptr;
    const auto n = std::strtoull(s, &end, 10);
    if (*s == '-' || end == s || *end || !n || n > (SIZE_MAX >> 20)) {
        fprintf(stderr, "invalid %s (expected positive MiB)\n", key);
        return 0;
    }
    return size_t(n) << 20;
}

// How many calls run on one device at the same time. One, unless a stage whose workers are independent (the row shards of the
// MoE group) asks for more through optiq_engine_set_device_workers while no call is in flight; the workspace of a call is that
// share of the device. A call that is already inside (the same thread) does not take a second slot.
inline std::atomic<int> & oq_device_workers() { static std::atomic<int> w{1}; return w; }
class oq_device_guard {
    struct slots { std::mutex mu; std::condition_variable cv; int used = 0; };
    static slots & of(int device) { static slots s[16]; return s[std::max(0, std::min(device, 15))]; }
    static int & depth(int device) { static thread_local int d[16]; return d[std::max(0, std::min(device, 15))]; }
    int device;
public:
    explicit oq_device_guard(int dev) : device(dev) {
        if (depth(device)++) return;
        slots & s = of(device);
        std::unique_lock<std::mutex> lk(s.mu);
        s.cv.wait(lk, [&] { return s.used < oq_device_workers().load(); });
        ++s.used;
    }
    oq_device_guard(const oq_device_guard &) = delete;
    oq_device_guard & operator=(const oq_device_guard &) = delete;
    ~oq_device_guard() {
        if (--depth(device)) return;
        slots & s = of(device);
        { std::lock_guard<std::mutex> lk(s.mu); --s.used; }
        s.cv.notify_one();
    }
};

// A large host matrix (the activations of a stage) registered with the driver, so the DMA engine reads it in place: no staging
// copy on the CPU, and the full PCIe rate (the staging slots are slower, and two GPUs share the memory bandwidth of the host for them).
// The range is shared by all threads and released with the last user; a file mapping cannot be registered, then the caller falls back
// to the staging path. Registering costs time proportional to the size.
class oq_pinned_range {
    struct entry { size_t bytes = 0; int refs = 0; };
    static std::mutex & lock() { static std::mutex m; return m; }
    static std::map<const void *, entry> & table() { static std::map<const void *, entry> t; return t; }
    static std::set<const void *> & refused() { static std::set<const void *> r; return r; }
    const void * held = nullptr;
public:
    oq_pinned_range() = default;
    oq_pinned_range(const oq_pinned_range &) = delete;
    oq_pinned_range & operator=(const oq_pinned_range &) = delete;
    ~oq_pinned_range() { release(); }
    // The registration of a block lives while the block is in use (the storage calls forget() when the block goes to its pool
    // or back to the system: pinned pages cannot be reclaimed): the gate and up tensors of a stage pin it once, not once each.
    static void forget(void * base, size_t bytes) {
        std::lock_guard<std::mutex> guard(lock());
        const char * lo = static_cast<const char *>(base), * hi = lo + bytes;
        for (auto it = table().begin(); it != table().end();) {
            const char * q = static_cast<const char *>(it->first);
            if (q >= lo && q < hi) { cudaHostUnregister(const_cast<void *>(it->first)); it = table().erase(it); } else ++it;
        }
        for (auto it = refused().begin(); it != refused().end();) {
            const char * q = static_cast<const char *>(*it);
            if (q >= lo && q < hi) it = refused().erase(it); else ++it;
        }
    }
    bool acquire(const void * p, size_t bytes) {
        static const bool hooked = (optiq_storage_detail::before_free = &oq_pinned_range::forget, true);
        (void) hooked;
        if (held || !p || !bytes) return false;
        std::lock_guard<std::mutex> guard(lock());
        auto it = table().find(p);
        if (it != table().end()) {
            if (it->second.bytes >= bytes) { ++it->second.refs; held = p; return true; }
            if (it->second.refs) return false;
            cudaHostUnregister(const_cast<void *>(p));         // a larger matrix in the same block: register it again
            table().erase(it);
        }
        if (refused().count(p)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        const cudaError_t e = cudaHostRegister(const_cast<void *>(p), bytes, cudaHostRegisterPortable);
        if (e != cudaSuccess) {
            cudaGetLastError();
            refused().insert(p);
            // invalid argument is a range that is not page aligned, a file mapping, or one that cuts through a registered range
            const char * lo = static_cast<const char *>(p), * hi = lo + bytes;
            size_t overlaps = 0; const void * first = nullptr; size_t first_bytes = 0;
            for (const auto & kv : table()) {
                const char * q = static_cast<const char *>(kv.first);
                if (q < hi && q + kv.second.bytes > lo) { if (!overlaps++) { first = kv.first; first_bytes = kv.second.bytes; } }
            }
            // and what the process has mapped there: a hole, a file or a mapping that is not read-write private fails the call
            size_t maps = 0, mapped = 0, files = 0, odd = 0;
#ifndef _WIN32
            if (FILE * f = fopen("/proc/self/maps", "r")) {
                char line[512];
                while (fgets(line, sizeof line, f)) {
                    unsigned long s = 0, en = 0, off = 0, ino = 0; char perm[8] = {0}; char dev[16] = {0};
                    if (sscanf(line, "%lx-%lx %7s %lx %15s %lu", &s, &en, perm, &off, dev, &ino) < 6) continue;
                    const unsigned long a = std::max<unsigned long>(s, (unsigned long) lo), b = std::min<unsigned long>(en, (unsigned long) hi);
                    if (a >= b) continue;
                    ++maps; mapped += b - a; files += ino != 0; odd += strncmp(perm, "rw-p", 4) != 0;
                }
                fclose(f);
            }
#endif
            fprintf(stderr, "optiq-engine: cannot pin %zu MiB of activations (%s); staging through pinned slots "
                            "[at %p, page offset %zu, %zu registered ranges overlap, first %p of %zu MiB; mapped %zu of %zu MiB in %zu mappings, "
                            "%zu file-backed, %zu not rw-p]\n",
                    bytes >> 20, cudaGetErrorString(e), p, (size_t) (reinterpret_cast<uintptr_t>(p) & 4095), overlaps, first, first_bytes >> 20,
                    mapped >> 20, bytes >> 20, maps, files, odd);
            return false;
        }
        fprintf(stderr, "optiq-engine: pinned %zu MiB of activations in %.1f s; transfers read them in place\n", bytes >> 20,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        table()[p] = {bytes, 1}; held = p;
        return true;
    }
    void release() {
        if (!held) return;
        std::lock_guard<std::mutex> guard(lock());
        auto it = table().find(held);
        if (it != table().end() && it->second.refs > 0) --it->second.refs;
        held = nullptr;
    }
};

// Pinned and device tile slots, kept per thread between calls. cudaHostAlloc / cudaFreeHost / cudaFree synchronize the whole
// device, so allocating them for every call (thousands of members in a MoE stage) stalled the other workers of the GPU.
// A thread holds at most one set; optiq_engine_release() (every worker calls it before it ends) gives it back.
// Charge pinned staging to the same RAM budget for its entire cached lifetime.
static inline cudaError_t oq_host_alloc(float ** p, size_t bytes) {
    if (!optiq_storage_detail::claim_evicting(bytes)) return cudaErrorMemoryAllocation;
    const auto rc = cudaHostAlloc(reinterpret_cast<void **>(p), bytes, cudaHostAllocDefault);
    optiq_storage_detail::finish_claim(bytes, rc == cudaSuccess);
    return rc;
}
static inline void oq_host_free(float * p, size_t bytes) {
    // CUDA may report an earlier asynchronous error here. Whether the block was freed is then not known: it is neither
    // retried nor given back to the RAM accounting (a leak is counted, never a double use), and the run goes on, so the
    // error that caused it reaches the caller instead of a terminate from a destructor
    const cudaError_t e = cudaFreeHost(p);
    if (e != cudaSuccess) {
        fprintf(stderr, "optiq-engine: cudaFreeHost of %zu MiB failed (%s): the block stays charged to the RAM budget\n",
                bytes >> 20, cudaGetErrorString(e));
        return;
    }
    optiq_storage_detail::unclaim(bytes);
}
struct oq_tile_set {
    int device = -1;
    size_t capacity = 0, element_size = 0;
    float * host[2] = {nullptr, nullptr};
    float * dev[2] = {nullptr, nullptr};
    float * wide = nullptr;
    cudaEvent_t ready[2] = {nullptr, nullptr}, consumed[2] = {nullptr, nullptr};
    cudaStream_t copy = nullptr;
    bool held() const { return copy != nullptr; }
    void release() {
        if (!held()) return;
        int original = 0; cudaGetDevice(&original); cudaSetDevice(device);
        for (int i = 0; i < 2; ++i) {
            if (dev[i]) cudaFree(dev[i]);
            if (host[i]) oq_host_free(host[i], capacity);
            if (ready[i]) cudaEventDestroy(ready[i]);
            if (consumed[i]) cudaEventDestroy(consumed[i]);
        }
        if (wide) cudaFree(wide);
        cudaStreamDestroy(copy);
        cudaSetDevice(original);
        *this = oq_tile_set();
    }
    ~oq_tile_set() { release(); }
};
inline thread_local oq_tile_set oq_tiles_cached;

static __global__ void oq_k_bf16_to_f32(const uint16_t * src, float * dst, int64_t n) {       // (static: a copy in every file of the engine that includes this)
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float((uint32_t) src[i] << 16);
}

// Two independent slots. A slot's host and device memory cannot be overwritten
// until its consumed event completes. Copy(k+1) overlaps compute(k).
// The source can be bf16 (init16): the tiles cross the bus at half the size and are widened to float on the device (one tile at a time), so what
// the compute sees is the same
class oq_activation_tiles {
    struct slot {
        float * host = nullptr;
        float * device = nullptr;
        cudaEvent_t ready = nullptr, consumed = nullptr;
        bool used = false;
    };
    slot slots[2];
    cudaStream_t copy = nullptr;
    const float * source = nullptr;
    const optiq_activation_source * segmented = nullptr;
    int width = 0, device = 0;
    int64_t count = 0, tile = 0;
    uint64_t transferred = 0, passes = 0;
    size_t slot_bytes = 0;
    bool complete = false, direct = false;
    size_t esz = sizeof(float);              // bytes of an element of the source: 4, or 2 for a bf16 source
    float * wide = nullptr;                  // bf16 source: the tile widened to float
    double host_copy_seconds = 0, slot_wait_seconds = 0, pipeline_seconds = 0;
public:
    oq_activation_tiles() = default;
    oq_activation_tiles(const oq_activation_tiles &) = delete;
    oq_activation_tiles & operator=(const oq_activation_tiles &) = delete;
    ~oq_activation_tiles() {
        if (!source && !segmented) return;
        int original = 0; cudaGetDevice(&original); cudaSetDevice(device);
        const auto drain_start = std::chrono::steady_clock::now();
        // Finish both queues before freeing pinned memory or destroying events.
        if (copy) cudaStreamSynchronize(copy);
        cudaStreamSynchronize(cudaStreamPerThread);
        pipeline_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - drain_start).count();
        if (transferred && (optiq_env_flag("OPTIQ_PROFILE") || (count >= 100000 && size_t(count) * width * 4 >= (size_t(1) << 30)))) {
            fprintf(stderr, "transfer [GPU%d] passes %llu, uploaded %.2f GiB, host-copy %.2f s, slot-wait %.2f s, pipeline %.2f s, effective %.2f GiB/s\n",
                    device, (unsigned long long) passes, double(transferred) / (1ULL << 30), host_copy_seconds, slot_wait_seconds,
                    pipeline_seconds, double(transferred) / (1ULL << 30) / std::max(pipeline_seconds, 1e-9));
        }
        if (copy && complete) {                           // idle and fully built: keep it for the next call of this thread
            oq_tile_set & c = oq_tiles_cached;
            c.release();
            c.device = device; c.capacity = slot_bytes; c.element_size = esz; c.copy = copy; c.wide = wide;
            for (int i = 0; i < 2; ++i) { c.host[i] = slots[i].host; c.dev[i] = slots[i].device; c.ready[i] = slots[i].ready; c.consumed[i] = slots[i].consumed; }
            copy = nullptr;
            wide = nullptr;
        } else {
            for (auto & s : slots) {
                if (s.device) cudaFree(s.device);
                if (s.host) oq_host_free(s.host, slot_bytes);
                if (s.ready) cudaEventDestroy(s.ready);
                if (s.consumed) cudaEventDestroy(s.consumed);
            }
            if (copy) cudaStreamDestroy(copy);
        }
        if (wide) cudaFree(wide);
        cudaSetDevice(original);
    }
    int64_t capacity() const { return tile; }
    // A BF16 source uses the same rows per tile and reuses the staging and widening buffers between calls.
    cudaError_t init16(const uint16_t * a, int64_t T, int n, size_t bytes) {
        if (source || segmented || !a || T <= 0 || n <= 0 || !bytes) return cudaErrorInvalidValue;
        source = reinterpret_cast<const float *>(a); esz = sizeof(uint16_t); count = T; width = n; cudaGetDevice(&device);
        tile = std::min<int64_t>(T, std::min<int64_t>(INT_MAX, std::max<size_t>(1, bytes / (size_t(n) * sizeof(float)))));
        return init_slots(size_t(tile) * n * esz);
    }
    // direct: `a` is registered with the driver (oq_pinned_range); its tiles go to the device without a staging copy
    cudaError_t init(const float * a, int64_t T, int n, size_t bytes, bool read_in_place = false, const optiq_activation_source * rows = nullptr) {
        if (source || segmented || (!a && !rows) || T <= 0 || n <= 0 || !bytes ||
            (rows && (!rows->row || rows->width <= 0 || rows->width > n || read_in_place))) return cudaErrorInvalidValue;
        segmented = rows; source = a; count = T; width = n; cudaGetDevice(&device);
        tile = std::min<int64_t>(T, std::min<int64_t>(INT_MAX, std::max<size_t>(1, bytes / (size_t(n) * sizeof(float)))));
        direct = read_in_place;
        return init_slots(size_t(tile) * n * esz);
    }
private:
    cudaError_t init_slots(size_t size) {
        slot_bytes = size;
        const bool bf16 = esz == sizeof(uint16_t);
        oq_tile_set & c = oq_tiles_cached;
        if (!direct && c.held() && c.device == device && c.element_size == esz &&
            c.capacity >= size && (bf16 ? c.capacity == size : c.capacity <= 2 * size + (size_t(8) << 20))) {
            slot_bytes = c.capacity;                  // same-sized set of an earlier call
            copy = c.copy; wide = c.wide;
            for (int i = 0; i < 2; ++i) { slots[i].host = c.host[i]; slots[i].device = c.dev[i]; slots[i].ready = c.ready[i]; slots[i].consumed = c.consumed[i]; }
            c = oq_tile_set(); c.device = -1;         // ownership moved: the cache must not free them
            complete = true;
            return cudaSuccess;
        }
        if (!direct) c.release();
        auto e = cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking); if (e != cudaSuccess) return e;
        for (auto & s : slots) {
            if (!direct) { e = oq_host_alloc(&s.host, size); if (e != cudaSuccess) return e; }
            e = cudaMalloc((void **) &s.device, size); if (e != cudaSuccess) return e;
            e = cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming); if (e != cudaSuccess) return e;
            e = cudaEventCreateWithFlags(&s.consumed, cudaEventDisableTiming); if (e != cudaSuccess) return e;
        }
        if (bf16) {
            e = cudaMalloc((void **) &wide, size_t(tile) * width * sizeof(float));
            if (e != cudaSuccess) return e;
        }
        complete = !direct;                               // an in-place set holds no pinned slots worth keeping
        return cudaSuccess;
    }
public:
    template<class F> int each(F && compute) {
        const auto pass_start = std::chrono::steady_clock::now();
        struct pass_time {
            double & seconds;
            std::chrono::steady_clock::time_point start;
            ~pass_time() { seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }
        } time{pipeline_seconds, pass_start};
        ++passes;
        auto consume = [&](int64_t k) -> int {
            auto & s = slots[k % 2];
            auto e = cudaStreamWaitEvent(cudaStreamPerThread, s.ready, 0);
            if (e != cudaSuccess) return -1;
            const int64_t start = k * tile, size = std::min(tile, count - start);
            const float * tile_data = s.device;
            if (esz == sizeof(uint16_t)) {
                const int64_t elements = size * width;
                oq_k_bf16_to_f32<<<(unsigned) ((elements + 255) / 256), 256, 0, cudaStreamPerThread>>>(reinterpret_cast<const uint16_t *>(s.device), wide, elements);
                tile_data = wide;
            }
            if (compute(tile_data, start, size)) return -1;
            e = cudaEventRecord(s.consumed, cudaStreamPerThread);
            if (e != cudaSuccess) return -1;
            s.used = true;
            return 0;
        };
        const int64_t blocks = (count + tile - 1) / tile;
        for (int64_t k = 0; k < blocks; ++k) {
            auto & s = slots[k % 2];
            const auto wait_start = std::chrono::steady_clock::now();
            if (s.used && cudaEventSynchronize(s.consumed) != cudaSuccess) return -1;
            slot_wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count();
            const int64_t start = k * tile, size = std::min(tile, count - start);
            const void * from = segmented ? nullptr : reinterpret_cast<const char *>(source) + size_t(start) * width * esz;
            if (!direct) {
                const auto copy_start = std::chrono::steady_clock::now();
                if (segmented) {
                    for (int64_t i = 0; i < size;) {
                        const int64_t run = segmented->span ? segmented->span(segmented->context, start + i, size - i) : 1;
                        if (run <= 0 || run > size - i) return -1;
                        float * dst = s.host + size_t(i) * width;
                        const float * src = segmented->row(segmented->context, start + i);
                        if (segmented->width == width) {
                            optiq_parallel_copy(dst, src, size_t(run) * width * sizeof(float));
                        } else for (int64_t j = 0; j < run; ++j) {
                            std::copy_n(src + size_t(j) * segmented->width, segmented->width, dst + size_t(j) * width);
                            std::fill(dst + size_t(j) * width + segmented->width, dst + size_t(j+1) * width, 0.0f);
                        }
                        i += run;
                    }
                } else optiq_parallel_copy(s.host, from, size_t(size) * width * esz);
                host_copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_start).count();
                from = s.host;
            }
            transferred += size_t(size) * width * esz;
            auto e = cudaMemcpyAsync(s.device, from, size_t(size) * width * esz, cudaMemcpyHostToDevice, copy);
            if (e != cudaSuccess) return -1;
            if (cudaEventRecord(s.ready, copy) != cudaSuccess) return -1;
            if (k && consume(k - 1)) return -1;
        }
        if (blocks && consume(blocks - 1)) return -1;
        return 0;
    }
};
