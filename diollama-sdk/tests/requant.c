/* Build with the engine's workloads/gemmini-tests Makefile:
 * TESTS= LOCAL_TESTS=requant VPATH=<sdk>/tests
 * CC="riscv64-linux-gnu-gcc -U__linux__ -I<generated-header-dir>"
 * Add -DREQUANT_NAN for the device fault case. No backend changes needed. */
#include <stdint.h>
#include <stdio.h>
#include "diollama_npu_config.h"
#include "include/gemmini.h"

#if DIM != 16 || DIO_NPU_DIM != DIM
#error "The directed REQUANT stream requires D16"
#endif

static elem_t input[DIM][DIM] row_align(1);
static elem_t identity[DIM][DIM] row_align(1);
static elem_t output[2][DIM][DIM] row_align(1);
static uint32_t scales[DIM] __attribute__((aligned(64))) = {
    0x40000000, 0x40000000, 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000, 0, 1,
    0xbf800000, 0xbf800000, 0x3f800000, 0x3f800000, 0, 0x3e800000, 1, 0
};
static int32_t limits[DIM] __attribute__((aligned(64))) = {
    INT32_MIN, INT32_MAX, -5, -7, 5, 7, 90, -90, 3, -3, -1, 1, 0, 10, INT32_MIN, INT32_MAX
};

static void multiply(uint32_t src, uint32_t dst)
{
    gemmini_preload(DIM, 0x80000000u | dst);
    gemmini_compute_preloaded(src, GARBAGE_ADDR);
}

int main(void)
{
    static const elem_t expected[DIM] = {-128,127,-2,-4,2,4,0,0,-3,3,-1,1,0,2,0,0};
    for (int i = 0; i < DIM; ++i) {
        identity[i][i] = 1;
        for (int j = 0; j < DIM; ++j)
            input[i][j] = j < 2 ? expected[j] : (elem_t)limits[j];
    }
    (void)*(volatile int32_t *)limits;
    (void)*(volatile uint32_t *)scales;
    ((volatile elem_t *)output)[0] = 1;
#ifdef REQUANT_NAN
    scales[15] = 0x7fc00000;
#endif
    gemmini_config_ld(64);
    gemmini_extended_mvin(scales, 0x80000040u, DIM, 1);
    gemmini_config_ld(DIM);
    gemmini_mvin(input, 0);
    gemmini_mvin(identity, DIM);
    gemmini_config_ex(WEIGHT_STATIONARY, 0, 0);
    gemmini_config_st(DIM);
    multiply(0, 0);
    dio_npu_requant(0, 64, 32, DIM, 0);
#ifdef REQUANT_NAN
    gemmini_fence();
    return 0;
#endif
    multiply(32, 96);
    gemmini_mvout(output[0], 0x80000060u);
    gemmini_config_ld(64);
    gemmini_extended_mvin(limits, 0x80000000u, DIM, 1);
    dio_npu_requant(0, 64, 32, 1, 1);
    gemmini_extended_mvout(output[1], 32, DIM, 1);
    gemmini_fence();
    printf("S3 ");
    for (int r = 0; r <= DIM; ++r) {
        for (int c = 0; c < DIM; ++c) {
            elem_t value = output[r / DIM][r % DIM][c];
            if (value != (r == DIM && expected[c] < 0 ? 0 : expected[c]))
                return 1;
            printf("%02x", (uint8_t)value);
        }
    }
    printf("\n");
    return 0;
}
