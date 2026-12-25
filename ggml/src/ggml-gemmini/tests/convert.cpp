#include "convert.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

// Native test: the conversion against its definition, one division and one rounding per value.
using namespace ggml::gemmini::convert;

static double value(F32, uint32_t bits) { return bit_cast<float>(bits); }
static double value(F16, uint32_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const double x = e == 31 ? (m ? std::nan("") : HUGE_VAL) : e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return h & 0x8000 ? -x : x;
}

template <class T>
static void check(const std::vector<typename T::Bits> & x) {
    const auto * p = reinterpret_cast<const char *>(x.data());
    double top = 0;
    bool finite = true;
    for (auto bits : x) {
        const double v = value(T{}, bits);
        if (std::isfinite(v)) { top = std::max(top, std::fabs(v)); } else { finite = false; }
    }
    const float expected = top == 0 ? 1.0f : float(top / 127.0);
    const uint32_t all = largest<T>(p, sizeof(x[0]), x.size(), 0);
    const float scale = scale_of<T>(finite ? all : largest_finite<T>(p, sizeof(x[0]), x.size(), 0));
    std::vector<int8_t> q(2*x.size());
    Quantizer<T>(scale, finite).row(p, sizeof(x[0]), q.data(), 2, x.size());
    bool ok = (all < T::infinity) == finite && scale == expected;
    for (size_t i = 0; ok && i < x.size(); ++i) {
        const double v = value(T{}, x[i]);
        const int want = std::isfinite(v) ? int(std::lrint(std::clamp(v / expected, -128.0, 127.0))) : 0;
        ok = q[2*i] == want;
        if (!ok) { std::printf("bits %x scale %a: %d, expected %d\n", unsigned(x[i]), expected, q[2*i], want); }
    }
    if (!ok) { std::puts("FAIL"); std::exit(1); }
}

int main() {
    std::mt19937 rng(1);
    for (int round = 0; round < 4000; ++round) {
        std::vector<uint32_t> x(1 + rng() % 600);
        const int spread = 1 + rng() % 40, base = rng() % 250;
        for (auto & bits : x) { bits = (rng() & 0x807fffff) | uint32_t(std::min(254, base + int(rng() % spread))) << 23; }
        check<F32>(x);
        // Half integers of the scale, and their neighbours: what a product alone would misround.
        const float s = scale_of<F32>(largest<F32>(reinterpret_cast<const char *>(x.data()), 4, x.size(), 0));
        for (int n = -126; n < 126; ++n) {
            const float half = (n + 0.5f) * s;
            for (float v : {half, std::nextafter(half, 0.0f), std::nextafter(half, 2*half)}) {
                if (std::isfinite(v)) { x.push_back(bit_cast<uint32_t>(v)); }
            }
        }
        check<F32>(x);
        if (round % 4 == 0) {
            const float inf = std::numeric_limits<float>::infinity();
            for (float v : {inf, -inf, std::nanf("")}) { x[rng() % x.size()] = bit_cast<uint32_t>(v); }
            check<F32>(x);
        }
    }
    // Exact ties: a scale that is a power of two, and one with an odd significand.
    for (float s : {1.0f, 0.0078125f, 1.1754944e-38f, 1.4e-45f, 3.0f, 0.75f}) {
        std::vector<uint32_t> x{bit_cast<uint32_t>(127*s)};
        for (int n = -126; n < 127; ++n) { x.push_back(bit_cast<uint32_t>(float((n + 0.5)*s))); }
        check<F32>(x);
    }
    check<F32>({0, 0x80000000});
    check<F32>({0x7f800000, 0x7fc00000});
    for (uint32_t limit : {0x7bffu, 0x3c00u, 0x5bf0u, 0x0400u, 0x0010u, 0xffffu}) {
        std::vector<uint16_t> x;
        for (uint32_t h = 0; h < 65536; ++h) { if ((h & 0x7fff) <= limit) { x.push_back(uint16_t(h)); } }
        check<F16>(x);
    }
    // The product of the scales is applied at once: the same bits as one after the other.
    for (int i = 0; i < 2000000; ++i) {
        const float a = std::ldexp(float(1 + rng() % 0xffffff), -30), b = std::ldexp(float(1 + rng() % 0xffffff), -27);
        const int32_t c = int32_t(rng()) >> 3;
        if (float(double(c)*a*b) != float(double(c)*(double(a)*b))) { std::puts("FAIL dequant"); return 1; }
    }
    std::puts("ok");
}
