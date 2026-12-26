// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include "optiq-copy.h"
#include "optiq-storage.h"
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <map>
#include <string>

// The decoder snapshots a live tensor into pinned memory and a CPU writer consumes the snapshot while the decoder advances.
// Only the writer touches the destination storage; drain before inspecting or releasing it.
// A tensor on a GPU (snapshot_device) is copied on the device into a buffer of the queue, which takes the bandwidth of the
// device and not of the bus, and only that copy is waited for: the graph goes on while the copy to the host runs on the
// queue's own stream, and the writer waits for it. A tensor in host memory is read as it is (snapshot).
class optiq_capture_queue {
    enum class status { free, filling, queued, writing };
    struct slot {
        void * host = nullptr;
        size_t capacity = 0;
        status state = status::free;
        std::function<void(const void *)> write;
        void * dev = nullptr;              // the device copy of the tensor (snapshot_device)
        size_t dev_capacity = 0;
        int dev_device = -1;
        cudaEvent_t done = nullptr;        // the copy to the host of a device snapshot has ended
        int done_device = -1;
        bool pending = false;
    };
    struct accumulator { void * dev = nullptr; size_t bytes = 0; int device = -1; };
    std::array<slot, 2> slots;
    std::array<size_t, 2> order{};
    size_t head = 0, tail = 0, count = 0;
    std::mutex mutex;
    std::condition_variable ready;
    std::exception_ptr error;
    bool stopping = false;
    std::map<int, cudaStream_t> streams;   // the queue's stream on every device it copies from (the decoder's thread only)
    std::map<std::string, accumulator> sums;
    std::thread writer;
    bool idle() const {
        return slots[0].state == status::free && slots[1].state == status::free;
    }
    static void check(cudaError_t e, const char * what) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("capture ") + what + ": " + cudaGetErrorString(e));
    }
    struct device_scope {
        int original = 0;
        explicit device_scope(int device) { cudaGetDevice(&original); check(cudaSetDevice(device), "device"); }
        ~device_scope() { cudaSetDevice(original); }
    };
public:
    optiq_capture_queue() : writer([this] {
        for (;;) {
            size_t index;
            std::function<void(const void *)> task;
            bool pending = false;
            {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [this] { return stopping || count; });
                if (!count && stopping) return;
                index = order[head]; head = (head + 1) % slots.size(); --count;
                slots[index].state = status::writing;
                task = std::move(slots[index].write);
                pending = slots[index].pending;
            }
            try {
                if (pending) {                     // the copy of a device snapshot to the host
                    const cudaError_t e = cudaEventSynchronize(slots[index].done);
                    slots[index].pending = false;
                    check(e, "copy to the host");
                }
                task(slots[index].host);
            }
            catch (...) {
                std::lock_guard<std::mutex> lock(mutex);
                if (!error) error = std::current_exception();
            }
            task = {};
            { std::lock_guard<std::mutex> lock(mutex); slots[index].state = status::free; }
            ready.notify_all();
        }
    }) {}
    optiq_capture_queue(const optiq_capture_queue &) = delete;
    optiq_capture_queue & operator=(const optiq_capture_queue &) = delete;
    ~optiq_capture_queue() {
        { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
        ready.notify_all();
        if (writer.joinable()) writer.join();
        // All accepted writes have joined (and waited for their copies); the device buffers go with the queue.
        for (auto & s : slots) {
            release(s);
            if (s.dev) { device_scope d(s.dev_device); cudaFree(s.dev); }
            if (s.done) { device_scope d(s.done_device); cudaEventDestroy(s.done); }
        }
        for (auto & kv : sums) if (kv.second.dev) { device_scope d(kv.second.device); cudaFree(kv.second.dev); }
        for (auto & kv : streams) { device_scope d(kv.first); cudaStreamDestroy(kv.second); }
    }
    // the pinned slots are charged to the RAM budget for as long as they are held, like the engine's staging tiles
    static void release(slot & s) {
        if (!s.host) return;
        if (cudaFreeHost(s.host) == cudaSuccess) optiq_storage_detail::unclaim(s.capacity);
        s.host = nullptr; s.capacity = 0;
    }
    template<class Read, class Write> void snapshot(size_t bytes, Read && read, Write && write) {
        std::function<void(const void *)> task(std::forward<Write>(write));
        const size_t index = acquire(bytes);
        auto & s = slots[index];
        try {
            read(s.host); // must complete before the graph can reuse the GPU tensor
            enqueue(index, std::move(task));
        } catch (...) {
            { std::lock_guard<std::mutex> lock(mutex); s.state = status::free; }
            ready.notify_all(); throw;
        }
    }
    // bytes of device memory at src (a tensor of the graph on `device`): copied on the device and waited for, then to the host
    // on the queue's stream while the graph goes on
    template<class Write> void snapshot_device(const void * src, int device, size_t bytes, Write && write) {
        std::function<void(const void *)> task(std::forward<Write>(write));
        const size_t index = acquire(bytes);
        auto & s = slots[index];
        try {
            device_scope scope(device);
            if (s.dev && (s.dev_device != device || s.dev_capacity < bytes)) {
                device_scope d(s.dev_device); cudaFree(s.dev); s.dev = nullptr; s.dev_capacity = 0;
            }
            if (!s.dev) { check(cudaMalloc(&s.dev, bytes), "device staging"); s.dev_capacity = bytes; s.dev_device = device; }
            if (s.done && s.done_device != device) { device_scope d(s.done_device); cudaEventDestroy(s.done); s.done = nullptr; }
            if (!s.done) { check(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "event"); s.done_device = device; }
            cudaStream_t st = stream(device);
            check(cudaMemcpyAsync(s.dev, src, bytes, cudaMemcpyDeviceToDevice, st), "device copy");
            check(cudaStreamSynchronize(st), "device copy");      // the graph may reuse the memory of the tensor after this
            to_host(s, s.dev, bytes, st);
            enqueue(index, std::move(task));
        } catch (...) {
            { std::lock_guard<std::mutex> lock(mutex); s.state = status::free; s.pending = false; }
            ready.notify_all(); throw;
        }
    }
    // A sum over the visits of a batch kept on the device (`key` names it): add(src) adds bytes of device memory at src to it
    // (the first visit sets it), and snapshot_sum sends the sum to the host once. The order of the queue's stream keeps the copy
    // of one batch ahead of the first add of the next.
    template<class Add> void add(const std::string & key, const void * src, int device, size_t bytes, bool first, Add && accumulate) {
        accumulator & a = sums[key];
        device_scope scope(device);
        if (a.dev && (a.device != device || a.bytes != bytes)) {
            check(cudaStreamSynchronize(stream(a.device)), "sum");
            device_scope d(a.device); cudaFree(a.dev); a.dev = nullptr;
        }
        if (!a.dev) { check(cudaMalloc(&a.dev, bytes), "device sum"); a.bytes = bytes; a.device = device; }
        cudaStream_t st = stream(device);
        if (first) check(cudaMemcpyAsync(a.dev, src, bytes, cudaMemcpyDeviceToDevice, st), "device sum");
        else accumulate(a.dev, src, st);
        check(cudaStreamSynchronize(st), "device sum");          // the graph may reuse the memory of the tensor after this
    }
    template<class Write> void snapshot_sum(const std::string & key, Write && write) {
        std::function<void(const void *)> task(std::forward<Write>(write));
        accumulator & a = sums.at(key);
        const size_t index = acquire(a.bytes);
        auto & s = slots[index];
        try {
            device_scope scope(a.device);
            if (s.done && s.done_device != a.device) { device_scope d(s.done_device); cudaEventDestroy(s.done); s.done = nullptr; }
            if (!s.done) { check(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "event"); s.done_device = a.device; }
            to_host(s, a.dev, a.bytes, stream(a.device));
            enqueue(index, std::move(task));
        } catch (...) {
            { std::lock_guard<std::mutex> lock(mutex); s.state = status::free; s.pending = false; }
            ready.notify_all(); throw;
        }
    }
private:
    cudaStream_t stream(int device) {
        auto it = streams.find(device);
        if (it != streams.end()) return it->second;
        cudaStream_t st = nullptr;
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
        streams[device] = st;
        return st;
    }
    void to_host(slot & s, const void * src, size_t bytes, cudaStream_t st) {
        check(cudaMemcpyAsync(s.host, src, bytes, cudaMemcpyDeviceToHost, st), "copy to the host");
        check(cudaEventRecord(s.done, st), "event");
        s.pending = true;
    }
    // a free slot with pinned room for bytes, marked filling
    size_t acquire(size_t bytes) {
        size_t index = 0;
        {
            std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock, [this] {
                return error || slots[0].state == status::free || slots[1].state == status::free;
            });
            if (error) std::rethrow_exception(error);
            index = slots[0].state == status::free ? 0 : 1;
            slots[index].state = status::filling;
        }
        auto & s = slots[index];
        try {
            if (bytes > s.capacity) {
                release(s);
                if (!optiq_storage_detail::claim_evicting(bytes))
                    throw std::runtime_error("capture pinned allocation: " + std::to_string(bytes >> 20) + " MiB over the RAM budget");
                void * next = nullptr;
                const auto rc = cudaHostAlloc(&next, bytes, cudaHostAllocPortable);
                optiq_storage_detail::finish_claim(bytes, rc == cudaSuccess);
                if (rc != cudaSuccess) throw std::runtime_error(std::string("capture pinned allocation: ") + cudaGetErrorString(rc));
                s.host = next; s.capacity = bytes;
            }
        } catch (...) {
            { std::lock_guard<std::mutex> lock(mutex); s.state = status::free; }
            ready.notify_all(); throw;
        }
        return index;
    }
    void enqueue(size_t index, std::function<void(const void *)> task) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            slots[index].write = std::move(task); slots[index].state = status::queued;
            order[tail] = index; tail = (tail + 1) % slots.size(); ++count;
        }
        ready.notify_all();
    }
public:
    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait(lock, [this] { return idle(); });
        if (error) std::rethrow_exception(error);
    }
};
