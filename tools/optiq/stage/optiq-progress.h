// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include "optiq-log.h"

inline std::string optiq_duration(double seconds, bool estimate = false) {
    if (!(seconds >= 0) || !std::isfinite(seconds)) return "--:--:--";
    const auto s = static_cast<unsigned long long>(estimate ? std::ceil(seconds) : seconds);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%02llu:%02llu:%02llu", s / 3600, s / 60 % 60, s % 60);
    return buf;
}

inline std::string optiq_bar(int64_t done, int64_t total, bool final = false) {
    const double fraction = total > 0 ? std::clamp(double(done) / double(total), 0.0, 1.0) : 0.0;
    constexpr int width = 20;
    const int filled = int(fraction * width);
    char percent[16];
    std::snprintf(percent, sizeof(percent), "%5.1f%%", 100.0 * fraction);
    return optiq_log::paint("[" + std::string(filled, '=') + std::string(width - filled, '.') + "]",
                            final ? optiq_log::tone::complete : optiq_log::tone::progress) + " " +
           optiq_log::paint(percent, optiq_log::tone::complete);
}

// A heartbeat must keep running while the caller waits on CPU work, DMA, or a
// long kernel. Destruction always stops and joins the reporter, including errors.
class optiq_progress {
    using clock = std::chrono::steady_clock;
    std::string scope, label, unit;
    int64_t total;
    double expected;
    bool enabled;
    bool limit;
    std::function<std::string()> details;
    clock::time_point started = clock::now();
    std::atomic<int64_t> done{0};
    std::mutex mutex;
    std::condition_variable wake;
    bool stopped = false;
    std::thread reporter;
    void print(bool final = false) const {
        const double elapsed = std::chrono::duration<double>(clock::now() - started).count();
        const auto n = done.load();
        std::string body;
        if (total > 0) {
            body = optiq_bar(n, total, final);
            // Mixed MoE build/search work has no meaningful uniform cost per
            // visit. Empty units suppress its aggregate count and linear ETA.
            const double eta = final ? 0 : !limit && !unit.empty() && n > 0 ? elapsed * double(std::max<int64_t>(0, total - n)) / double(n) : -1;
            body += " | elapsed " + optiq_duration(elapsed) + " | ETA " + optiq_duration(eta, true);
            if (!label.empty()) body += " | " + label;
            if (!unit.empty()) {
                char counts[48];
                const int width = int(std::to_string(total).size());
                std::snprintf(counts, sizeof(counts), "%*lld/%lld", width, (long long) n, (long long) total);
                body += " | " + std::string(counts) + " " + unit;
            }
            if (details) body += " | " + details();
        } else {
            body = final ? "done" : details ? details() : "step " + std::to_string(n);
            body += " | elapsed " + optiq_duration(elapsed);
            if (!final && expected > elapsed) body += " | ETA " + optiq_duration(expected - elapsed, true);
        }
        if (final && total > 0) body += " | done";
        optiq_log::write(stderr, scope, final ? optiq_log::tone::complete : optiq_log::tone::label, "%s", body.c_str());
    }
public:
    optiq_progress(std::string area, std::string name, int64_t count, bool active = true, std::string units = "items", double estimate = 0,
                            std::function<std::string()> description = {}, bool total_is_limit = false)
        : scope(std::move(area)), label(std::move(name)), unit(std::move(units)), total(count), expected(estimate),
          enabled(active && optiq_log::bars_enabled()), limit(total_is_limit), details(std::move(description)) {
        if (!enabled) return;
        print();
        reporter = std::thread([this] {
            std::unique_lock<std::mutex> lock(mutex);
            while (!wake.wait_for(lock, std::chrono::seconds(5), [this] { return stopped; })) {
                lock.unlock(); print(); lock.lock();
            }
        });
    }
    optiq_progress(const optiq_progress &) = delete;
    optiq_progress & operator=(const optiq_progress &) = delete;
    ~optiq_progress() { stop(); }
    void set(int64_t n) { done.store(n); }
    void advance(int64_t n = 1) { done.fetch_add(n); }
    void stop() {
        { std::lock_guard<std::mutex> lock(mutex); stopped = true; }
        wake.notify_all();
        if (reporter.joinable()) reporter.join();
    }
    void finish() { stop(); if (total > 0 && !limit) done.store(total); if (enabled) print(true); }
};
