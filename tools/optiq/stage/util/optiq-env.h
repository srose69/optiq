// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

// The environment of the OptiQ tools. A knob is read in one of three ways, and a value that does not fit its way is said and not taken:
//   optiq_env_bool    a switch: unset or empty is the default; 0 / false / no / off is false; 1 / true / yes / on is true; anything else is said and
//                     the default is taken
//   optiq_env_int     a whole number in [lo, hi]: unset is the default; text that is not a whole number or is outside the range is said and the
//                     default is taken
//   optiq_env_choice  one of a list of words: the index, -1 when unset, and a word that is not on the list is said and -1 taken
// optiq_env_ignored says once that a knob is set and what it does not reach, so that a setting is never silently without effect.
// What is said goes to stderr once per knob and process.

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <set>
#include <string>

#ifdef _WIN32
// Note: on Windows _putenv_s(name, "") removes the variable rather than setting an empty value
// (unlike POSIX setenv(name, "", 1)). OptiQ readers treat unset and empty identically (s && *s).
inline int setenv(const char * name, const char * value, int overwrite) {
    if (!name || !*name || std::strchr(name, '=') != nullptr) { errno = EINVAL; return -1; }
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return _putenv_s(name, value ? value : "") == 0 ? 0 : -1;
}
inline int unsetenv(const char * name) {
    if (!name || !*name || std::strchr(name, '=') != nullptr) { errno = EINVAL; return -1; }
    return _putenv_s(name, "") == 0 ? 0 : -1;
}
#endif

namespace optiq_env_detail {
inline bool first_time(const char * name, const char * what) {
    static std::mutex mu;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> lock(mu);
    return said.insert(std::string(name) + "|" + what).second;
}
inline const char * value(const char * name) {
    const char * s = std::getenv(name);
    return s && *s ? s : nullptr;
}
}  // namespace optiq_env_detail

inline bool optiq_env_bool(const char * name, bool fallback) {
    const char * s = optiq_env_detail::value(name);
    if (!s) return fallback;
    if (!std::strcmp(s, "0") || !std::strcmp(s, "false") || !std::strcmp(s, "no") || !std::strcmp(s, "off")) return false;
    if (!std::strcmp(s, "1") || !std::strcmp(s, "true") || !std::strcmp(s, "yes") || !std::strcmp(s, "on")) return true;
    if (optiq_env_detail::first_time(name, "bool")) std::fprintf(stderr, "optiq: %s=%s is not 0 or 1: taking %d\n", name, s, fallback ? 1 : 0);
    return fallback;
}

inline bool optiq_env_flag(const char * name) { return optiq_env_bool(name, false); }

inline long long optiq_env_int(const char * name, long long fallback, long long lo = LLONG_MIN, long long hi = LLONG_MAX) {
    const char * s = optiq_env_detail::value(name);
    if (!s) return fallback;
    char * end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s, &end, 10);
    if (end == s || *end || errno == ERANGE || v < lo || v > hi) {
        if (optiq_env_detail::first_time(name, "int"))
            std::fprintf(stderr, "optiq: %s=%s is not a whole number in [%lld, %lld]: taking %lld\n", name, s, lo, hi, fallback);
        return fallback;
    }
    return v;
}

inline int optiq_env_choice(const char * name, std::initializer_list<const char *> words) {
    const char * s = optiq_env_detail::value(name);
    if (!s) return -1;
    int i = 0;
    for (const char * w : words) { if (!std::strcmp(s, w)) return i; ++i; }
    if (optiq_env_detail::first_time(name, "choice")) {
        std::fprintf(stderr, "optiq: %s=%s is not one of:", name, s);
        for (const char * w : words) std::fprintf(stderr, " %s", w);
        std::fprintf(stderr, "\n");
    }
    return -1;
}

inline void optiq_env_ignored(const char * name, const char * why) {
    const char * s = optiq_env_detail::value(name);
    if (s && optiq_env_detail::first_time(name, why)) std::fprintf(stderr, "optiq: %s=%s has no effect here: %s\n", name, s, why);
}
