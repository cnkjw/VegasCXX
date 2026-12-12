// SPDX-License-Identifier: GPL-3.0-or-later
#include <vegas/adaptive_map.hpp>

#include <array>
#include <limits>
#include <vector>

#include "check.hpp"

int main() {
    const vegas::adaptive_map uniform({{-1, 3}, {2, 4}}, 8);
    std::array unit{0.25, 0.75};
    std::array<double, 2> physical{};
    check(uniform.dimensions() == 2 && uniform.edges(1).size() == 9, "map shape");
    check_close(uniform.map(unit, physical), 8, 1e-15);
    check_close(physical[0], 0, 1e-15);
    check_close(physical[1], 3.5, 1e-15);
    check_close(uniform.inverse(physical, physical), 8, 1e-15);
    check(physical == unit, "inverse round trip supports in-place output");

    const auto custom = vegas::adaptive_map::from_edges({{0, 0.25, 1}});
    std::array in{0.2};
    std::array<double, 1> out{};
    check_close(custom.map(in, out), 0.5, 1e-15);
    check_close(out[0], 0.1, 1e-15);
    check_close(custom.inverse(out, out), 0.5, 1e-15);
    check_close(out[0], 0.2, 1e-15);
    in[0] = 1;
    check_close(custom.map(in, out), 1.5, 1e-15);
    check_close(out[0], 1, 1e-15);
    in[0] = 0.5;
    check_close(custom.map(in, out), 1.5, 1e-15);
    check_close(out[0], 0.25, 1e-15);

    vegas::adaptive_map trained({{0, 1}}, 32);
    std::vector<double> samples;
    std::vector<double> values;
    for (int i = 0; i < 2000; ++i) {
        const double x = (i + 0.5) / 2000;
        samples.push_back(x);
        values.push_back(std::exp(-400 * (x - 0.3) * (x - 0.3)));
    }
    trained.adapt_to_samples(samples, values);
    std::size_t near_peak = 0;
    for (const auto edge : trained.edges(0)) {
        near_peak += (edge > 0.25 && edge < 0.35);
    }
    check(near_peak >= 15, "training concentrates the map near the peak");
    check(trained.edges(0).front() == 0 && trained.edges(0).back() == 1, "fixed bounds");

    const auto initial_edges = std::vector(trained.edges(0).begin(), trained.edges(0).end());
    trained.adapt_to_samples(samples, std::vector<double>(samples.size(), 0));
    check(std::ranges::equal(trained.edges(0), initial_edges), "zero training leaves map intact");
    samples.back() = 2;
    check_throws<std::invalid_argument>([&] { trained.adapt_to_samples(samples, values); });
    check(std::ranges::equal(trained.edges(0), initial_edges), "failed training preserves the map");

    vegas::adaptive_map narrow({{1, std::nextafter(1.0, 2.0)}}, 32);
    check(narrow.edges(0).size() == 2, "grid merges edges beyond coordinate precision");
    check_throws<std::invalid_argument>([] { vegas::adaptive_map invalid({{1, 0}}); });
    check_throws<std::invalid_argument>([] { (void)vegas::adaptive_map::from_edges({{0, 2, 1}}); });
    check_throws<std::invalid_argument>([] {
        (void)vegas::adaptive_map::from_edges({{0, std::numeric_limits<double>::quiet_NaN(), 1}});
    });
    check_throws<std::invalid_argument>([&] { custom.map(unit, out); });
}
