#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

// Conversion of float operands to the array's int8, one scale per operand:
//   scale = max |x| / 127 over the finite x (1 when all are 0)
//   q     = round half to even (x / scale), 0 for a non-finite x
namespace ggml::gemmini::convert {

template <class To, class From>
inline To bit_cast(From from) {
    static_assert(sizeof(To) == sizeof(From), "bit_cast keeps the size");
    To to;
    std::memcpy(&to, &from, sizeof(to));
    return to;
}

// Tensor data is aligned to its type. Told so, the compiler reads a value with one load.
template <class V>
inline V load(const char * p) {
    V v;
    std::memcpy(&v, __builtin_assume_aligned(p, sizeof(V)), sizeof(v));
    return v;
}

// A finite value of either type is as_float(bits) * unit.
struct F32 {
    using Bits = uint32_t;
    static constexpr uint32_t magnitude = 0x7fffffff, infinity = 0x7f800000;
    static constexpr double   unit = 1.0;
    static float as_float(uint32_t bits) { return bit_cast<float>(bits); }
    static float value(const char * p) { return load<float>(p); }
};

struct F16 {
    using Bits = uint16_t;
    static constexpr uint32_t magnitude = 0x7fff, infinity = 0x7c00;
    static constexpr double   unit = 5192296858534827628530496329220096.0;  // 2^112, the difference of the biases
    static float as_float(uint32_t bits) { return bit_cast<float>((bits & magnitude) << 13 | (bits & 0x8000) << 16); }
    static float value(const char * p) { return as_float(load<uint16_t>(p)); }
};

// The largest magnitude as bits, which order like the values. Not below T::infinity when a value is not finite.
template <class T>
inline uint32_t largest(const char * p, size_t stride, size_t n, uint32_t top) {
    for (size_t k = 0; k < n; ++k, p += stride) {
        const uint32_t m = load<typename T::Bits>(p) & T::magnitude;
        if (m > top) { top = m; }
    }
    return top;
}

template <class T>
inline uint32_t largest_finite(const char * p, size_t stride, size_t n, uint32_t top) {
    for (size_t k = 0; k < n; ++k, p += stride) {
        const uint32_t m = load<typename T::Bits>(p) & T::magnitude;
        if (m > top && m < T::infinity) { top = m; }
    }
    return top;
}

template <class T>
inline float scale_of(uint32_t top) {
    return top ? float(double(T::as_float(top)) * T::unit / 127.0) : 1.0f;
}

// Multiplies by 1/scale instead of dividing. x and scale have 24-bit significands, so x/scale is
// a half integer or at least 2^-25 away from one, and the product is within 2^-44 of it. Adding
// `snap` rounds the product to a multiple of 2^-30, which puts back exactly the half integers,
// and adding `whole` rounds half to even with the integer in the low bits.
template <class T>
struct Quantizer {
    static constexpr double snap  = 6291456.0;           // 1.5 * 2^22
    static constexpr double whole = 6755399441055744.0;  // 1.5 * 2^52
    double inverse;
    bool   finite;

    Quantizer(float scale, bool all_finite) : inverse(T::unit / double(scale)), finite(all_finite) {}

    double rounded(const char * p) const {
        const double snapped = double(T::value(p)) * inverse + snap;
        return (snapped - snap) + whole;
    }
    static int8_t low(double x) { return int8_t(bit_cast<uint64_t>(x)); }

    void row(const char * p, size_t stride, int8_t * out, size_t step, size_t n) const {
        size_t k = 0;
        if (!finite) {
            for (; k < n; ++k, p += stride, out += step) {
                *out = (load<typename T::Bits>(p) & T::magnitude) < T::infinity ? low(rounded(p)) : 0;
            }
            return;
        }
        // Four at a time: an in-order core fills the latency of one with the others.
        for (; k + 4 <= n; k += 4, p += 4*stride, out += 4*step) {
            const double a = rounded(p), b = rounded(p + stride), c = rounded(p + 2*stride), d = rounded(p + 3*stride);
            out[0] = low(a); out[step] = low(b); out[2*step] = low(c); out[3*step] = low(d);
        }
        for (; k < n; ++k, p += stride, out += step) { *out = low(rounded(p)); }
    }
};

} // namespace ggml::gemmini::convert
