// SPDX-License-Identifier: GPL-3.0-or-later
#include <vegas/xoshiro256pp.hpp>

#include <array>
#include <random>

#include "check.hpp"

using vegas::xoshiro256pp;
static_assert(std::uniform_random_bit_generator<xoshiro256pp>);
static_assert(xoshiro256pp{}() == 0x53175d61490b23dfULL);

int main() {
    xoshiro256pp rng;
    const std::array expected{
        0x53175d61490b23dfULL, 0x61da6f3dc380d507ULL, 0x5c0fdf91ec9a7bfcULL,
        0x02eebf8c3bbe5e1aULL, 0x7eca04ebaf4a5eeaULL, 0x0543c37757f08d9aULL,
        0xdb7490c75ab5026eULL, 0xd87343e6464bc959ULL};
    for (const auto value : expected) {
        check(rng() == value, "reference integer sequence");
    }

    rng.seed();
    rng.jump();
    check(rng() == 0x2107d23f5380538bULL, "2^128 jump");
    rng.seed();
    rng.long_jump();
    check(rng() == 0x708919b147f78af3ULL, "2^192 jump");

    rng.seed(23);
    auto copy = rng;
    check(copy == rng, "copy preserves state");
    check(rng.uniform() == static_cast<double>(copy() >> 11) * 0x1.0p-53,
          "portable conversion to a uniform double");
    check(copy == rng, "floating draw advances exactly once");
    for (int i = 0; i < 10000; ++i) {
        const double closed = rng.uniform();
        const double open = rng.uniform_open();
        check(closed >= 0 && closed < 1 && open > 0 && open < 1, "uniform ranges");
    }
    std::uniform_int_distribution<int> die(1, 6);
    check(die(rng) >= 1 && die(rng) <= 6, "standard distribution accepts engine");
}
