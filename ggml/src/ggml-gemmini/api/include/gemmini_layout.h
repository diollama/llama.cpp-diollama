/*
 * Where each command of the encoder carries its fields.
 *
 * Rendered by DioLlama Studio (service/accelerator/layout.py) from the engine's command
 * catalog. A build for a design with an encoding of its own takes the design's instead
 * (NPU_LAYOUT_HEADER). A field is slot, low, width, value: slot 0 is rs1 and 1 rs2, and over
 * the commands of one LOOP_WS 2n and 2n + 1 are those of the n-th. Slot -1: no command carries
 * the field, and it is always that value.
 */
#ifndef GEMMINI_LAYOUT_H
#define GEMMINI_LAYOUT_H

/* funct7 values. */
#define GEMMINI_FUNCT_CONFIG                           0
#define GEMMINI_FUNCT_MVIN2                            1
#define GEMMINI_FUNCT_MVIN                             2
#define GEMMINI_FUNCT_MVOUT                            3
#define GEMMINI_FUNCT_COMPUTE_PRELOADED                4
#define GEMMINI_FUNCT_COMPUTE_ACCUMULATE               5
#define GEMMINI_FUNCT_PRELOAD                          6
#define GEMMINI_FUNCT_FLUSH                            7
#define GEMMINI_FUNCT_MVIN3                            14
#define GEMMINI_FUNCT_COUNTER                          126

#define GEMMINI_AT_CONFIG_EX_KIND                      0, 0, 2, 0 /* rs1[1:0] */
#define GEMMINI_AT_CONFIG_EX_DATAFLOW                  0, 2, 1, 0 /* rs1[2:2] */
#define GEMMINI_AT_CONFIG_EX_ACTIVATION                0, 3, 2, 0 /* rs1[4:3] */
#define GEMMINI_AT_CONFIG_EX_SET_ONLY_STRIDES          0, 7, 1, 0 /* rs1[7:7] */
#define GEMMINI_AT_CONFIG_EX_A_TRANSPOSE               0, 8, 1, 0 /* rs1[8:8] */
#define GEMMINI_AT_CONFIG_EX_B_TRANSPOSE               0, 9, 1, 0 /* rs1[9:9] */
#define GEMMINI_AT_CONFIG_EX_A_STRIDE                  0, 16, 16, 0 /* rs1[31:16] */
#define GEMMINI_AT_CONFIG_EX_ACC_SCALE_BITS            0, 32, 32, 0 /* rs1[63:32] */
#define GEMMINI_AT_CONFIG_EX_IN_SHIFT                  1, 0, 32, 0 /* rs2[31:0] */
#define GEMMINI_AT_CONFIG_EX_RELU6_SHIFT               1, 32, 16, 0 /* rs2[47:32] */
#define GEMMINI_AT_CONFIG_EX_C_STRIDE                  1, 48, 16, 0 /* rs2[63:48] */

#define GEMMINI_AT_CONFIG_LD_KIND                      0, 0, 2, 0 /* rs1[1:0] */
#define GEMMINI_AT_CONFIG_LD_SHRINK                    0, 2, 1, 0 /* rs1[2:2] */
#define GEMMINI_AT_CONFIG_LD_STATE_ID                  0, 3, 2, 0 /* rs1[4:3] */
#define GEMMINI_AT_CONFIG_LD_PIXEL_REPEATS             0, 8, 8, 0 /* rs1[15:8] */
#define GEMMINI_AT_CONFIG_LD_BLOCK_STRIDE              0, 16, 16, 0 /* rs1[31:16] */
#define GEMMINI_AT_CONFIG_LD_SCALE_BITS                0, 32, 32, 0 /* rs1[63:32] */
#define GEMMINI_AT_CONFIG_LD_DRAM_STRIDE_BYTES         1, 0, 64, 0 /* rs2[63:0] */

#define GEMMINI_AT_CONFIG_ST_KIND                      0, 0, 2, 0 /* rs1[1:0] */
#define GEMMINI_AT_CONFIG_ST_ACTIVATION                0, 2, 2, 0 /* rs1[3:2] */
#define GEMMINI_AT_CONFIG_ST_POOL_STRIDE               0, 4, 2, 0 /* rs1[5:4] */
#define GEMMINI_AT_CONFIG_ST_POOL_SIZE                 0, 6, 2, 0 /* rs1[7:6] */
#define GEMMINI_AT_CONFIG_ST_UPAD                      0, 8, 2, 0 /* rs1[9:8] */
#define GEMMINI_AT_CONFIG_ST_LPAD                      0, 10, 2, 0 /* rs1[11:10] */
#define GEMMINI_AT_CONFIG_ST_POOL_OUT_DIM              0, 24, 8, 0 /* rs1[31:24] */
#define GEMMINI_AT_CONFIG_ST_POROWS                    0, 32, 8, 0 /* rs1[39:32] */
#define GEMMINI_AT_CONFIG_ST_POCOLS                    0, 40, 8, 0 /* rs1[47:40] */
#define GEMMINI_AT_CONFIG_ST_OROWS                     0, 48, 8, 0 /* rs1[55:48] */
#define GEMMINI_AT_CONFIG_ST_OCOLS                     0, 56, 8, 0 /* rs1[63:56] */
#define GEMMINI_AT_CONFIG_ST_DRAM_STRIDE_BYTES         1, 0, 32, 0 /* rs2[31:0] */
#define GEMMINI_AT_CONFIG_ST_ACC_SCALE_BITS            1, 32, 32, 0 /* rs2[63:32] */

#define GEMMINI_MVIN_ALIKE                             1 /* one layout for MVIN, MVIN2, MVIN3 */
#define GEMMINI_AT_MVIN_DRAM_ADDR                      0, 0, 64, 0 /* rs1[63:0] */
#define GEMMINI_AT_MVIN_LOCAL_ADDR                     1, 0, 32, 0 /* rs2[31:0] */
#define GEMMINI_AT_MVIN_COLS                           1, 32, 16, 0 /* rs2[47:32] */
#define GEMMINI_AT_MVIN_ROWS                           1, 48, 16, 0 /* rs2[63:48] */

#define GEMMINI_COMPUTE_ALIKE                          1 /* one layout for COMPUTE_PRELOADED, COMPUTE_ACCUMULATE */
#define GEMMINI_AT_COMPUTE_A_ADDR                      0, 0, 32, 0 /* rs1[31:0] */
#define GEMMINI_AT_COMPUTE_A_COLS                      0, 32, 16, 0 /* rs1[47:32] */
#define GEMMINI_AT_COMPUTE_A_ROWS                      0, 48, 16, 0 /* rs1[63:48] */
#define GEMMINI_AT_COMPUTE_D_ADDR                      1, 0, 32, 0 /* rs2[31:0] */
#define GEMMINI_AT_COMPUTE_D_COLS                      1, 32, 16, 0 /* rs2[47:32] */
#define GEMMINI_AT_COMPUTE_D_ROWS                      1, 48, 16, 0 /* rs2[63:48] */

#define GEMMINI_AT_MVOUT_DRAM_ADDR                     0, 0, 64, 0 /* rs1[63:0] */
#define GEMMINI_AT_MVOUT_LOCAL_ADDR                    1, 0, 32, 0 /* rs2[31:0] */
#define GEMMINI_AT_MVOUT_COLS                          1, 32, 16, 0 /* rs2[47:32] */
#define GEMMINI_AT_MVOUT_ROWS                          1, 48, 16, 0 /* rs2[63:48] */

#define GEMMINI_AT_PRELOAD_B_ADDR                      0, 0, 32, 0 /* rs1[31:0] */
#define GEMMINI_AT_PRELOAD_B_COLS                      0, 32, 16, 0 /* rs1[47:32] */
#define GEMMINI_AT_PRELOAD_B_ROWS                      0, 48, 16, 0 /* rs1[63:48] */
#define GEMMINI_AT_PRELOAD_C_ADDR                      1, 0, 32, 0 /* rs2[31:0] */
#define GEMMINI_AT_PRELOAD_C_COLS                      1, 32, 16, 0 /* rs2[47:32] */
#define GEMMINI_AT_PRELOAD_C_ROWS                      1, 48, 16, 0 /* rs2[63:48] */

/* One LOOP_WS, in the order it is issued. */
#define GEMMINI_LOOP_WS_COMMANDS                       6
#define GEMMINI_LOOP_WS_FUNCT_0                        9
#define GEMMINI_LOOP_WS_FUNCT_1                        10
#define GEMMINI_LOOP_WS_FUNCT_2                        11
#define GEMMINI_LOOP_WS_FUNCT_3                        12
#define GEMMINI_LOOP_WS_FUNCT_4                        13
#define GEMMINI_LOOP_WS_FUNCT_5                        8
#define GEMMINI_AT_LOOP_WS_PAD_I                       0, 0, 16, 0 /* rs1[15:0] */
#define GEMMINI_AT_LOOP_WS_PAD_J                       0, 16, 16, 0 /* rs1[31:16] */
#define GEMMINI_AT_LOOP_WS_PAD_K                       0, 32, 16, 0 /* rs1[47:32] */
#define GEMMINI_AT_LOOP_WS_I                           1, 0, 16, 0 /* rs2[15:0] */
#define GEMMINI_AT_LOOP_WS_J                           1, 16, 16, 0 /* rs2[31:16] */
#define GEMMINI_AT_LOOP_WS_K                           1, 32, 16, 0 /* rs2[47:32] */
#define GEMMINI_AT_LOOP_WS_A                           2, 0, 64, 0 /* rs1[63:0] */
#define GEMMINI_AT_LOOP_WS_B                           3, 0, 64, 0 /* rs2[63:0] */
#define GEMMINI_AT_LOOP_WS_D                           4, 0, 64, 0 /* rs1[63:0] */
#define GEMMINI_AT_LOOP_WS_C                           5, 0, 64, 0 /* rs2[63:0] */
#define GEMMINI_AT_LOOP_WS_A_STRIDE                    6, 0, 64, 0 /* rs1[63:0] */
#define GEMMINI_AT_LOOP_WS_B_STRIDE                    7, 0, 64, 0 /* rs2[63:0] */
#define GEMMINI_AT_LOOP_WS_D_STRIDE                    8, 0, 64, 0 /* rs1[63:0] */
#define GEMMINI_AT_LOOP_WS_C_STRIDE                    9, 0, 64, 0 /* rs2[63:0] */
#define GEMMINI_AT_LOOP_WS_EX_ACCUMULATE               10, 0, 1, 0 /* rs1[0:0] */
#define GEMMINI_AT_LOOP_WS_FULL_C                      10, 1, 1, 0 /* rs1[1:1] */
#define GEMMINI_AT_LOOP_WS_LOW_D                       10, 2, 1, 0 /* rs1[2:2] */
#define GEMMINI_AT_LOOP_WS_ACTIVATION                  10, 8, 3, 0 /* rs1[10:8] */
#define GEMMINI_AT_LOOP_WS_B_SPAD_ID                   10, 16, 2, 0 /* rs1[17:16] */
#define GEMMINI_AT_LOOP_WS_A_SPAD_ID                   10, 18, 2, 0 /* rs1[19:18] */
#define GEMMINI_AT_LOOP_WS_A_TRANSPOSE                 11, 0, 1, 0 /* rs2[0:0] */
#define GEMMINI_AT_LOOP_WS_B_TRANSPOSE                 11, 1, 1, 0 /* rs2[1:1] */
#define GEMMINI_AT_LOOP_WS_IS_RESADD                   11, 2, 1, 0 /* rs2[2:2] */

#endif /* GEMMINI_LAYOUT_H */
