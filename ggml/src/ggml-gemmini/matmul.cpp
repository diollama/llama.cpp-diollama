#include "matmul.hpp"
#include "convert.hpp"
#include "stage-span.hpp"
#include "matmul/tiling.hpp"
#include "npu_config.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace ggml::gemmini {
namespace {
#if NPU_PRECISION_CODE != 0 || defined(GGML_GEMMINI_FP32_READOUT)
// DMA cannot fault in pages. The NPU overwrites the entire contiguous output.
void touch(void * data, size_t bytes) {
    constexpr size_t page_size = 4096;
    auto * out = static_cast<volatile unsigned char *>(data);
    for (size_t offset = 0; offset < bytes; offset += page_size - uintptr_t(out + offset) % page_size) { out[offset] = 0; }
}
#endif

#if NPU_PRECISION_CODE == 0
struct Operand {
    float scale;
    bool  finite;
};

template <class T>
Operand measure(const ggml_tensor & t) {
    const int64_t rows = t.ne[1]*t.ne[2]*t.ne[3];  // a maximum: any split of the rows gives the same
    const auto scan = [&](auto largest) {
        uint32_t top = 0;
#if defined(GGML_GEMMINI_HAS_OPENMP)
#pragma omp parallel reduction(max : top)
        {
#if DIO_EVENTS
            DIO_SPAN(DIO_TEAM_NAME("quant.scale"));
#endif
#pragma omp for nowait
#endif
            for (int64_t r = 0; r < rows; ++r) {
                const char * p = static_cast<const char *>(t.data) + (r % t.ne[1])*t.nb[1] +
                                 (r / t.ne[1]) % t.ne[2] * t.nb[2] + r / (t.ne[1]*t.ne[2]) * t.nb[3];
                top = largest(p, t.nb[0], t.ne[0], top);
            }
#if defined(GGML_GEMMINI_HAS_OPENMP)
        }
#endif
        return top;
    };
    const uint32_t top = scan(convert::largest<T>);
    if (top < T::infinity) { return {convert::scale_of<T>(top), true}; }
    return {convert::scale_of<T>(scan(convert::largest_finite<T>)), false};
}

Operand operand(const ggml_tensor & t) {
    DIO_SPAN("quant.scale");
    return t.type == GGML_TYPE_F16 ? measure<convert::F16>(t) : measure<convert::F32>(t);
}

void quantize(ggml_type type, const Operand & by, const char * p, size_t stride, int8_t * out, size_t step, size_t n) {
    if (type == GGML_TYPE_F16) {
        convert::Quantizer<convert::F16>(by.scale, by.finite).row(p, stride, out, step, n);
    } else {
        convert::Quantizer<convert::F32>(by.scale, by.finite).row(p, stride, out, step, n);
    }
}

#ifdef GGML_GEMMINI_FP32_READOUT
uint32_t bits_of(float x) { return convert::bit_cast<uint32_t>(x); }

// Without the stage the array would store integers here. 3 * 5 * 0.5 tells them apart.
bool scales_to_fp32(const gemmini_transport_t * transport, const gemmini_hw_config_t & cfg) {
    alignas(64) static int8_t a[NPU_D] = {3}, b[NPU_D] = {5};
    alignas(64) static float c[NPU_D] = {};
    tiling::Matmul mm;
    mm.dim_i = mm.dim_j = mm.dim_k = 1;
    mm.a = uintptr_t(a); mm.b = uintptr_t(b); mm.c = uintptr_t(c);
    mm.stride_a = mm.stride_b = mm.stride_c = 1;
    mm.full_c = true;
    mm.a_scale_bits = mm.b_scale_bits = mm.d_scale_bits = mm.config_ex_acc_scale_bits = bits_of(1.0f);
    mm.acc_scale_bits = bits_of(0.5f);
    const auto tiles = tiling::select_ws_tiles(cfg, 1, 1, 1, mm.act);
    return tiling::run_ws(transport, cfg, mm, tiles) == GEMMINI_OK && *static_cast<volatile float *>(c) == 7.5f;
}
#endif
#else
#if defined(NPU_PRECISION_FP32)
using Input = float;
constexpr ggml_type input_type = GGML_TYPE_F32;
Input from_float(float x) { return x; }
#elif defined(NPU_PRECISION_FP16)
using Input = ggml_fp16_t;
constexpr ggml_type input_type = GGML_TYPE_F16;
Input from_float(float x) { return ggml_fp32_to_fp16(x); }
#elif defined(NPU_PRECISION_BF16)
using Input = ggml_bf16_t;
constexpr ggml_type input_type = GGML_TYPE_BF16;
Input from_float(float x) { return ggml_fp32_to_bf16(x); }
#endif
static_assert(sizeof(Input) == NPU_INPUT_STORAGE_BYTES && NPU_ACC_BITS == 32);
constexpr uint32_t mvin_one = input_type == GGML_TYPE_F16 ? 0x3c00 : 0x3f800000;

Input element(const ggml_tensor & t, size_t k, size_t row, size_t i2, size_t i3) {
    const char * p = static_cast<const char *>(t.data) + k*t.nb[0] + row*t.nb[1] + i2*t.nb[2] + i3*t.nb[3];
    if (t.type == input_type) return *reinterpret_cast<const Input *>(p);
    if (t.type == GGML_TYPE_F16) return from_float(ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t *>(p)));
    if (t.type == GGML_TYPE_BF16) return from_float(ggml_bf16_to_fp32(*reinterpret_cast<const ggml_bf16_t *>(p)));
    return from_float(*reinterpret_cast<const float *>(p));
}

#endif

} // namespace

bool attention_node(const ggml_tensor * op) {
#if GGML_GEMMINI_TENSOR_ATTENTION
    // These names are assigned by llama's attention graph callback, before scheduling.
    return !strncmp(op->name, "kq-", 3) || !strncmp(op->name, "kqv-", 4);
#else
    (void) op;
    return false;
#endif
}

bool supports(const ggml_tensor * op) {
#ifdef GGML_GEMMINI_CPU_MATMUL
    (void) op;
    return false;
#else
#ifdef GGML_GEMMINI_FP_WEIGHTS
    if (op->op == GGML_OP_NONE) { return is_weight(op); }
#endif
    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) { return false; }
    const auto & w = *op->src[0];
    const auto & x = *op->src[1];
#if NPU_PRECISION_CODE == 0
    const ggml_tensor * scale = op->src[2];  // the weight's scale, from ggml_mul_mat_ext
    if (x.type != GGML_TYPE_F32 || op->src[3]) { return false; }
    if (attention_node(op)) { return !scale && (w.type == GGML_TYPE_F32 || w.type == GGML_TYPE_F16); }
    // Q8_T: the int8 weight is the array's operand as it is, its one scale applied to the result.
    return w.type == GGML_TYPE_Q8_T && ggml_is_matrix(&w) && ggml_is_contiguous(&w) &&
           scale && scale->type == GGML_TYPE_F32 && ggml_is_scalar(scale);
#else
    if (x.type != GGML_TYPE_F32) { return false; }
    if (attention_node(op)) {
        return !op->src[2] && !op->src[3] &&
               (w.type == GGML_TYPE_F32 || w.type == GGML_TYPE_F16 || w.type == GGML_TYPE_BF16);
    }
    if (!ggml_is_matrix(&w) || !ggml_is_contiguous(&w) ||
        !ggml_is_matrix(&x) || !ggml_is_contiguous(&x)) { return false; }
    if (is_weight(&w)) {
        // Leave aligned native weights in the original host buffer.
        return (w.type != input_type || w.ne[1] % NPU_D || op->src[2]) &&
               (w.type == GGML_TYPE_F32 || ggml_get_type_traits(w.type)->to_float);
    }
    return w.type == input_type && !op->src[2] && !op->src[3];
#endif
#endif
}

bool mul_mat(ggml_tensor * op) {
    if (!supports(op)) { return false; }
    const auto & w = *op->src[0];
    const auto & x = *op->src[1];
    const size_t I = x.ne[1], J = w.ne[1], K = w.ne[0];
    const bool packed = attention_node(op);
    const auto * transport = gemmini_rocc_transport();
    const auto & cfg = *gemmini_hw_config_build();
    const gemmini_flush_desc_t flush{false};
    gemmini_command_t cmd;
    StageSpan flush_span("npu.flush");
    if (gemmini_encode_flush(&flush, &cmd) != GEMMINI_OK || gemmini_issue(transport, &cmd, nullptr) != GEMMINI_OK) { return false; }
    flush_span.end();
#if NPU_PRECISION_CODE == 0
    const Operand wq = packed ? operand(w) : Operand{*static_cast<const float *>(op->src[2]->data), true};
    const Operand xq = operand(x);
    const float ws = wq.scale, xs = xq.scale;
#ifdef GGML_GEMMINI_FP32_READOUT
    static const bool ready = scales_to_fp32(transport, cfg);
    if (!ready) { GGML_ABORT("GGML_GEMMINI_FP32_READOUT: this NPU does not scale full-width results to fp32"); }
#endif
    StageSpan buffers("npu.alloc");
    std::vector<int8_t> a(I*K), b(packed ? K*J : 0);
#ifdef GGML_GEMMINI_FP32_READOUT
    touch(op->data, ggml_nbytes(op));
#else
    std::vector<int32_t> c(I*J);
#endif

    const size_t r2 = x.ne[2]/w.ne[2], r3 = x.ne[3]/w.ne[3];
    buffers.end();
    size_t last = SIZE_MAX;
    for (size_t h3 = 0; h3 < size_t(x.ne[3]); ++h3) {
        for (size_t h2 = 0; h2 < size_t(x.ne[2]); ++h2) {
            const size_t head = (h3/r3)*w.ne[2] + h2/r2;
            if (packed && last != head) {
                DIO_SPAN("quant.weights");
                constexpr size_t line = 16;  // float32 values in a cache line
                const char * wp = static_cast<const char *>(w.data) + h2/r2*w.nb[2] + h3/r3*w.nb[3];
#ifdef GGML_GEMMINI_HAS_OPENMP
#pragma omp parallel
                {
#if DIO_EVENTS
                    DIO_SPAN(DIO_TEAM_NAME("quant.weights"));
#endif
#pragma omp for nowait
#endif
                    for (size_t k = 0; k < K; k += line) {
                        for (size_t j = 0; j < J; ++j) {
                            quantize(w.type, wq, wp + j*w.nb[1] + k*w.nb[0], w.nb[0], b.data() + k*J + j, J, std::min(line, K - k));
                        }
                    }
#ifdef GGML_GEMMINI_HAS_OPENMP
                }
#endif
                last = head;
            }
            StageSpan quant("quant.activation");
            const char * xp = static_cast<const char *>(x.data) + h2*x.nb[2] + h3*x.nb[3];
#ifdef GGML_GEMMINI_HAS_OPENMP
#pragma omp parallel
            {
#if DIO_EVENTS
                DIO_SPAN(DIO_TEAM_NAME("quant.activation"));
#endif
#pragma omp for nowait
#endif
                for (size_t i = 0; i < I; ++i) {
                    quantize(x.type, xq, xp + i*x.nb[1], x.nb[0], a.data() + i*K, 1, K);
                }
#ifdef GGML_GEMMINI_HAS_OPENMP
            }
#endif
            quant.end();
            auto * out = reinterpret_cast<float *>(static_cast<char *>(op->data) + h2*op->nb[2] + h3*op->nb[3]);
            StageSpan issue(submit_span);
            tiling::Matmul mm;
            mm.dim_i = I; mm.dim_j = J; mm.dim_k = K;
            mm.a = uintptr_t(a.data()); mm.b = uintptr_t(packed ? b.data() : w.data);
            mm.stride_a = K; mm.stride_b = packed ? J : K; mm.stride_c = J;
            mm.b_transpose = !packed;
            mm.full_c = true;
            mm.a_scale_bits = mm.b_scale_bits = mm.d_scale_bits = mm.acc_scale_bits = mm.config_ex_acc_scale_bits = 0x3f800000;
#ifdef GGML_GEMMINI_FP32_READOUT
            mm.c = uintptr_t(out);
            mm.acc_scale_bits = bits_of(ws*xs);
#else
            mm.c = uintptr_t(c.data());
#endif
            auto tiles = tiling::select_ws_tiles(cfg, I, J, K, mm.act);
            if (tiling::run_ws(transport, cfg, mm, tiles) != GEMMINI_OK) { return false; }
            issue.end();
#ifndef GGML_GEMMINI_FP32_READOUT
            DIO_SPAN("npu.dequant");
            const double factor = double(ws)*xs;  // exact: 24 bits by 24
#ifdef GGML_GEMMINI_HAS_OPENMP
#pragma omp parallel
            {
#if DIO_EVENTS
                DIO_SPAN(DIO_TEAM_NAME("npu.dequant"));
#endif
#pragma omp for nowait
#endif
                for (size_t i = 0; i < I; ++i) {
                    const int32_t * from = c.data() + i*J;
                    float * to = out + i*J;
                    if (packed) {
                        for (size_t j = 0; j < J; ++j) { to[j] = float(from[j]) * (ws*xs); }
                    } else {
                        for (size_t j = 0; j < J; ++j) { to[j] = float(double(from[j]) * factor); }
                    }
                }
#ifdef GGML_GEMMINI_HAS_OPENMP
            }
#endif
#endif
        }
    }
#else
    StageSpan buffers("npu.alloc");
    const bool direct = op->nb[1] == J*sizeof(float);
    // LOOP_WS loads whole DIM-row blocks of B: packed B has K rows, transposed B has J rows.
    const size_t b_rows = packed ? K : J;
    const size_t b_rows_padded = (b_rows + cfg.dim - 1) / cfg.dim * cfg.dim;
#ifdef GGML_GEMMINI_FP_WEIGHTS
    const bool stage_b = packed || (b_rows != b_rows_padded && !is_weight(&w));
#else
    const bool stage_b = packed;
#endif
    std::vector<Input> a(I*K), b(stage_b ? b_rows_padded*(packed ? J : K) : 0);
    std::vector<float> c(direct ? 0 : I*J);
    if (direct) { touch(op->data, ggml_nbytes(op)); }
    const size_t r2 = x.ne[2]/w.ne[2], r3 = x.ne[3]/w.ne[3];
    buffers.end();
    if (!packed && stage_b) {
        StageSpan weights("npu.pack");
        std::memcpy(b.data(), w.data, J*K*sizeof(Input));
    }

    tiling::Matmul mm;
    mm.dim_i = I; mm.dim_j = J; mm.dim_k = K;
    mm.a = uintptr_t(a.data()); mm.b = uintptr_t(stage_b ? b.data() : w.data);
    mm.stride_a = K; mm.stride_b = packed ? J : K; mm.stride_c = J;
    mm.b_transpose = !packed;
    mm.full_c = true;
    mm.a_scale_bits = mm.b_scale_bits = mm.d_scale_bits = mvin_one;
    mm.acc_scale_bits = mm.config_ex_acc_scale_bits = 0x3f800000;
    size_t last = SIZE_MAX;
    for (size_t h3 = 0; h3 < size_t(x.ne[3]); ++h3) {
        for (size_t h2 = 0; h2 < size_t(x.ne[2]); ++h2) {
            const size_t head = (h3/r3)*w.ne[2] + h2/r2;
            if (packed && last != head) {
                StageSpan weights(w.type != input_type ? "quant.activation" : "npu.pack");
                for (size_t k = 0; k < K; ++k) {
                    for (size_t j = 0; j < J; ++j) { b[k*J+j] = element(w,k,j,h2/r2,h3/r3); }
                }
                last = head;
            }
            StageSpan activation(input_type == GGML_TYPE_F32 ? "npu.pack" : "quant.activation");
            for (size_t i = 0; i < I; ++i) {
                for (size_t k = 0; k < K; ++k) { a[i*K+k] = element(x,k,i,h2,h3); }
            }
            activation.end();
            auto * out = static_cast<char *>(op->data) + h2*op->nb[2] + h3*op->nb[3];
            mm.c = direct ? uintptr_t(out) : uintptr_t(c.data());
            StageSpan issue(submit_span);
            auto tiles = tiling::select_ws_tiles(cfg, I, J, K, mm.act);
            if (tiling::run_ws(transport, cfg, mm, tiles) != GEMMINI_OK) { return false; }
            issue.end();
            if (!direct) {
                for (size_t i = 0; i < I; ++i) {
                    std::memcpy(out + i*op->nb[1], c.data() + i*J, J*sizeof(float));
                }
            }
        }
    }
#endif
    return true;
}
} // namespace ggml::gemmini
