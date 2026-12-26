// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include "../../../common/log-time.h"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

// OptiQ's logo palette. File/pipe output stays plain unless color is forced.
namespace optiq_log {
enum class tone { label, progress, complete, warning, error };
enum class detail { silent, full, verbose };

inline detail level() {
    if (const char * progress = std::getenv("OPTIQ_PROGRESS")) {
        if (!std::strcmp(progress, "silent")) return detail::silent;
        if (!std::strcmp(progress, "full")) return detail::full;
        if (!std::strcmp(progress, "verbose")) return detail::verbose;
    }
    return std::getenv("OPTIQ_VERBOSE") ? detail::verbose : detail::silent;
}

inline bool set_level(const char * value) {
    if (std::strcmp(value, "silent") && std::strcmp(value, "full") && std::strcmp(value, "verbose")) return false;
#ifdef _WIN32
    return _putenv_s("OPTIQ_PROGRESS", value) == 0;
#else
    return setenv("OPTIQ_PROGRESS", value, 1) == 0;
#endif
}

inline bool full() { return level() != detail::silent; }
inline bool verbose() { return level() == detail::verbose; }
inline bool bars_enabled() {
    const char * value = std::getenv("OPTIQ_PROGRESS");
    return !value || std::strcmp(value, "0");
}

inline bool color(FILE * stream) {
    if (std::getenv("NO_COLOR")) return false;
    const char * mode = std::getenv("OPTIQ_COLOR");
    if (mode && (!std::strcmp(mode, "never") || !std::strcmp(mode, "0"))) return false;
    if (mode && (!std::strcmp(mode, "always") || !std::strcmp(mode, "1"))) return true;
    const char * term = std::getenv("TERM");
    if (term && !std::strcmp(term, "dumb")) return false;
#ifdef _WIN32
    return _isatty(_fileno(stream)) != 0;
#else
    return isatty(fileno(stream)) != 0;
#endif
}

inline std::string paint(const std::string & text, tone kind, FILE * stream = stderr) {
    if (!color(stream)) return text;
    const char * code = "\033[38;2;157;23;203m"; // purple
    switch (kind) {
        case tone::label: break;
        case tone::progress: code = "\033[38;2;220;24;115m"; break; // pink
        case tone::complete: code = "\033[38;2;255;82;28m"; break;  // orange
        case tone::warning: code = "\033[1;38;2;255;156;55m"; break;
        case tone::error: code = "\033[1;31m"; break;
    }
    return std::string(code) + text + "\033[0m";
}

inline std::string scope(int layer, int stage = 0) {
    return "L" + std::to_string(layer) + (stage > 0 ? "/S" + std::to_string(stage) : "");
}

inline const auto started = std::chrono::steady_clock::now();

// Write a whole record at once. Continuations share the first line's body column.
#if defined(__GNUC__)
__attribute__((format(printf, 4, 5)))
#endif
inline void write(FILE * stream, const std::string & scope, tone kind, const char * format, ...) {
    va_list args, copy;
    va_start(args, format); va_copy(copy, args);
    const int count = std::vsnprintf(nullptr, 0, format, copy);
    va_end(copy);
    if (count < 0) { va_end(args); return; }
    std::vector<char> text(size_t(count) + 1);
    std::vsnprintf(text.data(), text.size(), format, args); va_end(args);
    constexpr size_t scope_width = 13;
    const std::string tag = "[" + scope + "]";
    const size_t padding = tag.size() < scope_width ? scope_width - tag.size() : 0;
    const auto since = std::chrono::steady_clock::now() - started;
    char elapsed[32];
    format_log_elapsed(elapsed, sizeof(elapsed), std::chrono::duration_cast<std::chrono::milliseconds>(since).count());
    std::string line = std::string(elapsed) + "  " + paint(tag, kind, stream) + std::string(padding + 2, ' ');
    const std::string indent(std::strlen(elapsed) + tag.size() + padding + 4, ' ');
    for (int i = 0; i < count; ++i) {
        line += text[i];
        if (text[i] == '\n' && i + 1 < count) line += indent;
    }
    if (line.back() != '\n') line += '\n';
    std::fwrite(line.data(), 1, line.size(), stream);
    std::fflush(stream);
}
} // namespace optiq_log
