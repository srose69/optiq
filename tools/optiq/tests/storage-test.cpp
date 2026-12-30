// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/memory/optiq-storage.h"
#include <atomic>
#include <chrono>
#include <filesystem>
#include <random>
#include <cstdio>
#include <thread>

static void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char ** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "ram-only") {
            setenv("OPTIQ_RAM_MB", "1", 1);
            optiq_storage_detail::require_ram().store(true);
            bool refused = false;
            try { optiq_buffer<unsigned char> big(size_t(2) << 20); }
            catch (const std::runtime_error & e) { refused = std::string(e.what()).find("refusing scratch-file offload") != std::string::npos; }
            check(refused, "RAM-only allocation must fail before opening scratch storage");
            check(optiq_storage_detail::ram_used() == 0, "failed allocation leaked RAM claim");
            optiq_buffer<unsigned char> small(128, 7);
            check(!small.file_backed() && small[127] == 7, "RAM-only small allocation failed");
            return 0;
        }
        const bool disk = argc > 1 && std::string(argv[1]) == "disk";
        const bool pool = argc > 1 && std::string(argv[1]) == "pool";    // a budget that holds big blocks: they are recycled
        const bool pressure = argc > 1 && std::string(argv[1]) == "pressure";   // a reserve that the machine cannot give
        if (pressure) {
            setenv("OPTIQ_RAM_MB", "1024", 1);
            setenv("OPTIQ_RAM_RESERVE_MB", "1000000000", 1);       // a million GiB: nothing is available beyond it
            setenv("OPTIQ_RAM_WAIT_S", "1", 1);
            setenv("OPTIQ_RAM_ABORT_S", "1", 1);
            optiq_mem::init();
            check(optiq_mem::available() < optiq_mem::reserve(), "the reserve should not be available");
            {   // a big buffer does not get RAM that is below the reserve: it goes to a file
                optiq_buffer<unsigned char> big(size_t(300) << 20, 5);
                check(big.file_backed() && big[(size_t(300) << 20) - 1] == 5, "a buffer below the reserve should be file backed");
            }
            {   // the first holder never waits; the next one is refused when it does not wait, and waits a second when it does
                optiq_mem::gate first(size_t(64) << 20, "first");
                check(first.ok(), "the first holder was refused");
                optiq_mem::gate second(size_t(64) << 20, "second", false);
                check(!second.ok(), "a second holder should be refused without waiting");
                const auto t0 = std::chrono::steady_clock::now();
                optiq_mem::gate third(size_t(64) << 20, "third", true);
                const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                check(third.ok() && waited >= 0.9 && waited < 5.0, "a waiting holder should go on after OPTIQ_RAM_WAIT_S");
                first.release();
                third.release();
                optiq_mem::gate fourth(size_t(64) << 20, "fourth", false);
                check(fourth.ok(), "with nobody holding, the first holder is not refused");
            }
            {   // a holder released from another thread lets the waiting one in at once
                optiq_mem::gate first(size_t(64) << 20, "first");
                std::thread releaser([&] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); first.release(); });
                const auto t0 = std::chrono::steady_clock::now();
                optiq_mem::gate second(size_t(64) << 20, "second", true);
                const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                releaser.join();
                check(second.ok() && waited < 0.9, "a release should let the waiting holder in");
            }
            optiq_mem::shed();
            const std::string line = optiq_mem::report();
            check(line.find("memory: resident anon") == 0 && line.find("available") != std::string::npos, "the report is malformed");
            optiq_storage_detail::trim_pool();
            check(optiq_storage_detail::ram_used() == 0, "RAM reservation leaked");
            // the monitor declares the memory exhausted after OPTIQ_RAM_ABORT_S (set to 1 here) below a quarter of the reserve
            for (int i = 0; i < 40 && !optiq_mem::exhausted().load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            bool stopped = false;
            try { optiq_mem::check_exhausted(); } catch (const std::runtime_error &) { stopped = true; }
            check(stopped, "the exhausted memory should stop the run");
            printf("storage pressure: reserve respected, gate order and waits, shed, report and the stop OK\n");
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "stress") {   // the pool, the gates and the shedding at the same time (run it under TSan)
            setenv("OPTIQ_RAM_MB", "4096", 1);
            optiq_mem::init();
            std::atomic<bool> go{true};
            std::atomic<long> done{0};
            std::vector<std::thread> workers;
            for (int w = 0; w < 3; ++w) workers.emplace_back([&, w] {
                std::mt19937 rng(w);
                while (go.load()) {
                    const size_t mib = 270 + rng() % 40;                    // pooled sizes: 256 MiB and more
                    optiq_buffer<unsigned char> b(mib << 20, 3);
                    check(b[(mib << 20) - 1] == 3, "stress buffer corrupted");
                    ++done;
                }
            });
            workers.emplace_back([&] { while (go.load()) { optiq_mem::shed(); std::this_thread::sleep_for(std::chrono::milliseconds(3)); } });
            workers.emplace_back([&] { while (go.load()) { optiq_mem::gate g(size_t(8) << 20, "stress", false); std::this_thread::sleep_for(std::chrono::milliseconds(1)); } });
            std::this_thread::sleep_for(std::chrono::seconds(3));
            go = false;
            for (auto & w : workers) w.join();
            optiq_storage_detail::trim_pool();
            check(optiq_storage_detail::ram_used() == 0, "RAM reservation leaked");
            printf("storage stress: %ld buffers through the pool while it was shed and gates came and went OK\n", done.load());
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "ceiling") {     // a ceiling below the size of the buffer: it goes to a file
            setenv("OPTIQ_RAM_MB", "4096", 1);
            setenv("OPTIQ_RAM_CEILING_MB", "100", 1);
            optiq_mem::init();
            optiq_buffer<unsigned char> big(size_t(300) << 20, 7);
            check(big.file_backed() && big[(size_t(300) << 20) - 1] == 7, "a buffer above the ceiling should be file backed");
            check(optiq_mem::ceiling() == (size_t(100) << 20), "the ceiling is not the one asked for");
            optiq_mem::gate first(size_t(64) << 20, "first");
            optiq_mem::gate second(size_t(64) << 20, "second", false);
            check(first.ok() && !second.ok(), "the second holder would cross the ceiling");
            first.release();
            printf("storage ceiling: a buffer and a reservation above the ceiling are refused OK\n");
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "evict") {
            // A claim refused for the ceiling while a block sits in the pool: the pool is given back and the claim is made again
            // at once, with the footprint read again (read from the 100 ms cache it would still count the pooled block, and the
            // buffer would go to a file).
            setenv("OPTIQ_RAM_MB", "4096", 1);
            setenv("OPTIQ_RAM_RESERVE_MB", "64", 1);
            setenv("OPTIQ_RAM_ABORT_S", "0", 1);
            const size_t base = optiq_mem::process_rss();
            setenv("OPTIQ_RAM_CEILING_MB", std::to_string((base >> 20) + 700).c_str(), 1);
            const size_t pooled_size = size_t(300) << 20, wanted = size_t(500) << 20;
            { optiq_buffer<unsigned char> a(pooled_size, 2); check(!a.file_backed(), "the first block should be in RAM"); }   // pooled, still resident
            check(optiq_storage_detail::pool_bytes().load() >= pooled_size, "the freed block should be pooled");
            std::this_thread::sleep_for(std::chrono::milliseconds(150));     // the cached footprint is old: the refusal below reads it fresh
            optiq_buffer<unsigned char> b(wanted, 4);                   // too big for the pooled block; 300 + 500 MiB is above the ceiling
            check(!b.file_backed(), "the pool should have been given back and the buffer put in RAM");
            check(b[wanted - 1] == 4, "the buffer is corrupted");
            printf("storage evict: a claim above the ceiling takes the room of the pool and stays in RAM OK\n");
            return 0;
        }
        setenv("OPTIQ_RAM_MB", disk ? "0" : pool ? "1024" : "4", 1);
        const auto descriptors = [] {
#ifdef _WIN32
            DWORD count = 0;
            GetProcessHandleCount(GetCurrentProcess(), &count);
            return static_cast<std::ptrdiff_t>(count);
#else
            return std::distance(std::filesystem::directory_iterator("/proc/self/fd"), std::filesystem::directory_iterator{});
#endif
        };
#ifdef _WIN32
        {
            // GetProcessHandleCount counts all NT kernel handles (including threads and runtime/loader handles),
            // not just file descriptors like /proc/self/fd. Warm up the copy pool before taking the baseline.
            char z = 0;
            optiq_copies().copy({{&z, &z, 1}});
        }
        // Background Win32 runtime/loader handles can fluctuate by a few handles independent of OptiQ,
        // so strict == before is not reliable here; descriptor and scratch-file leaks are caught by the
        // 1500 live scratch mappings check below and the exact zero-leftover optiq-<pid>-*.tmp check at cleanup.
        constexpr std::ptrdiff_t handle_slack = 16;
#else
        constexpr std::ptrdiff_t handle_slack = 2;
#endif
        const auto before = descriptors();
        {
            optiq_buffer<float> a;
            a.reserve(1024); a.resize(513, 2.0f);
            check(a.file_backed() == disk, "wrong storage backend");
            auto snapshot = a;
            a[7] = 9;
            check(snapshot[7] == 2 && a[7] == 9, "snapshot modified by writer");
            a.resize(2000, 3.0f);
            check(a[7] == 9 && a[512] == 2 && a[513] == 3 && a[1999] == 3, "growth corrupted data");
            auto moved = std::move(a);
            check(a.empty() && moved.size() == 2000, "invalid moved-from buffer");
            a.resize(5, 11);
            check(a[4] == 11 && moved[7] == 9, "move reuse corrupted data");
            const float tail[] = { 4, 5, 6 };
            moved.insert(moved.end(), tail, tail + 3);
            check(moved.size() == 2003 && moved[2002] == 6, "append corrupted data");
            std::vector<optiq_buffer<float>> streams;
            for (int i = 0; i < 1500; ++i) streams.emplace_back(128, float(i));
            check(descriptors() <= before + handle_slack, "scratch mappings leaked descriptors");
            for (int i = 0; i < 1500; ++i) check(streams[i][127] == i, "stream data corrupted");
            try {
                optiq_buffer<float> fail;
                fail.reserve(SIZE_MAX);
                check(false, "overflow was accepted");
            } catch (const std::length_error &) {}
            // Exercise concurrent claims and destruction of the aggregate RAM budget.
            std::vector<std::thread> workers;
            for (int i = 0; i < 4; ++i) workers.emplace_back([] {
                for (int j = 0; j < 8; ++j) {
                    optiq_buffer<float> b(65536, 17);
                    check(b[65535] == 17, "concurrent buffer corrupted");
                }
            });
            for (auto & w : workers) w.join();
        }
        {   // a big block is kept for the next buffer of its size, and given back on demand
            optiq_buffer<unsigned char> first(size_t(300) << 20, 1);
            const void * where = first.data();
            first.clear();
            optiq_buffer<unsigned char> second(size_t(280) << 20, 2);
            check(!pool || second.data() == where, "a freed big block was not reused");
            check(second[0] == 2 && second[(size_t(280) << 20) - 1] == 2, "reused block corrupted");
        }
        optiq_storage_detail::trim_pool();
        check(optiq_storage_detail::ram_used() == 0, "RAM reservation leaked");
#ifdef _WIN32
        check(descriptors() <= before + handle_slack, "descriptor leaked after destruction");
        {
            const wchar_t * env = _wgetenv(L"OPTIQ_OFFLOAD_DIR");
            const auto dir = env && *env ? std::filesystem::path(env) : std::filesystem::temp_directory_path();
            const std::string prefix = "optiq-" + std::to_string(GetCurrentProcessId()) + "-";
            if (std::filesystem::exists(dir)) {
                for (const auto & e : std::filesystem::directory_iterator(dir)) {
                    check(e.path().filename().string().rfind(prefix, 0) != 0, "scratch file leaked after destruction");
                }
            }
        }
#else
        check(descriptors() == before, "descriptor leaked after destruction");
#endif
        printf("storage %s: snapshots, growth, move, 1500 mappings, concurrent allocation, block reuse and cleanup OK\n", disk ? "disk" : pool ? "pool" : "RAM");
        return 0;
    } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
