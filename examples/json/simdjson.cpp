#include "simdjson.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>

int main(int argc, char **argv) {
    using clock = std::chrono::steady_clock;

    for (int i = 1; i < argc; ++i) {
        auto input = simdjson::padded_string::load(argv[i]).value();
        simdjson::dom::parser parser;
        std::array<double, 21> samples;
        size_t count = 0;

        for (int round = -5; round < 21; ++round) {
            auto start = clock::now();
            auto doc = parser.parse(input).value();
            auto elapsed = clock::now() - start;

            count = doc.get_array().value().size();
            if (round >= 0) {
                samples[round] = std::chrono::duration<double, std::milli>(elapsed).count();
            }
        }

        std::sort(samples.begin(), samples.end());
        std::printf("%s bytes=%zu rows=%zu simdjson_ms=%.6f\n",
                    argv[i], input.size(), count, samples[samples.size() / 2]);
    }
}
