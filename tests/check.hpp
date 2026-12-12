// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VEGAS_TEST_CHECK_HPP
#define VEGAS_TEST_CHECK_HPP

#include <cmath>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

inline void check(bool condition, std::string_view message,
                  std::source_location where = std::source_location::current()) {
    if (!condition) {
        throw std::runtime_error(std::string(where.file_name()) + ":" +
                                 std::to_string(where.line()) + ": " + std::string(message));
    }
}

inline void check_close(double value, double expected, double tolerance,
                        std::source_location where = std::source_location::current()) {
    check(std::abs(value - expected) <= tolerance,
          "expected " + std::to_string(expected) + ", got " + std::to_string(value),
          where);
}

template <class Exception, class Function>
void check_throws(Function&& function,
                  std::source_location where = std::source_location::current()) {
    try {
        std::forward<Function>(function)();
    } catch (const Exception&) {
        return;
    }
    check(false, "expected exception", where);
}

#endif
