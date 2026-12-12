// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VEGAS_XOSHIRO256PP_HPP
#define VEGAS_XOSHIRO256PP_HPP

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace vegas {

/// xoshiro256++ 1.0 by David Blackman and Sebastiano Vigna.
/// Models UniformRandomBitGenerator and uses SplitMix64 to expand each seed.
/// See https://prng.di.unimi.it/xoshiro256plusplus.c and
/// https://prng.di.unimi.it/splitmix64.c for the authors' public-domain reference.
class xoshiro256pp {
public:
    /// Unsigned integer returned by a generator call.
    using result_type = std::uint64_t;

    /// Construct a reproducible stream from a 64-bit seed.
    explicit constexpr xoshiro256pp(result_type value = 0) noexcept { seed(value); }

    /// Replace all four state words using SplitMix64.
    constexpr void seed(result_type value = 0) noexcept {
        for (auto& word : state_) {
            value += 0x9e3779b97f4a7c15ULL;
            auto mixed = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
            mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
            word = mixed ^ (mixed >> 31);
        }
    }

    /// Smallest 64-bit output value.
    [[nodiscard]] static constexpr result_type min() noexcept { return 0; }
    /// Largest 64-bit output value.
    [[nodiscard]] static constexpr result_type max() noexcept {
        return std::numeric_limits<result_type>::max();
    }

    /// Return the next 64 random bits and advance the stream.
    constexpr result_type operator()() noexcept {
        const auto result = std::rotl(state_[0] + state_[3], 23) + state_[0];
        const auto shifted = state_[1] << 17;
        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];
        state_[2] ^= shifted;
        state_[3] = std::rotl(state_[3], 45);
        return result;
    }

    /// Draw a double in [0, 1) from the upper 53 bits.
    constexpr double uniform() noexcept {
        return static_cast<double>((*this)() >> 11) * 0x1.0p-53;
    }

    /// Draw one of 2^52 evenly spaced midpoints in (0, 1).
    constexpr double uniform_open() noexcept {
        return (static_cast<double>((*this)() >> 12) + 0.5) * 0x1.0p-52;
    }

    /// Advance by 2^128 steps, for allocating streams to independent runs.
    constexpr void jump() noexcept {
        apply_jump({0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL,
                    0xa9582618e03fc9aaULL, 0x39abdc4529b1661cULL});
    }

    /// Advance by 2^192 steps.
    constexpr void long_jump() noexcept {
        apply_jump({0x76e15d3efefdcbbfULL, 0xc5004e441c522fb3ULL,
                    0x77710069854ee241ULL, 0x39109bb02acbe635ULL});
    }

    /// Compare engine states.
    friend constexpr bool operator==(const xoshiro256pp&, const xoshiro256pp&) = default;

private:
    constexpr void apply_jump(const std::array<result_type, 4>& polynomial) noexcept {
        std::array<result_type, 4> next{};
        for (const auto word : polynomial) {
            for (int bit = 0; bit < std::numeric_limits<result_type>::digits; ++bit) {
                if (((word >> bit) & result_type{1}) != 0) {
                    for (std::size_t i = 0; i < state_.size(); ++i) {
                        next[i] ^= state_[i];
                    }
                }
                (*this)();
            }
        }
        state_ = next;
    }

    std::array<result_type, 4> state_{};
};

}  // namespace vegas

#endif
