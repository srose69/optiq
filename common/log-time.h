#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

inline void format_log_elapsed(char * out, size_t size, uint64_t milliseconds) {
    const uint64_t seconds = milliseconds / 1000;
    std::snprintf(out, size, "%02llu:%02llu:%02llu.%03llu",
        (unsigned long long) (seconds / 3600),
        (unsigned long long) (seconds / 60 % 60),
        (unsigned long long) (seconds % 60),
        (unsigned long long) (milliseconds % 1000));
}
