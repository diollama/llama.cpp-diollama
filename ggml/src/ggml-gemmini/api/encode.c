#ifdef GEMMINI_LAYOUT_HEADER
#include <stdio.h>
#endif
#include "gemmini_command.h"
#include "gemmini_isa.h"

#define FITS(value, bits) ((uint64_t) (value) < ((uint64_t) 1 << (bits)))

/* gemmini_layout.h: `at` is slot, low, width, value. PUT is what a field adds to one slot. */
#define PUT_(slot, at_slot, low, width, fixed, v) ((at_slot) == (slot) ? (uint64_t) (v) << ((low) & 63) : (uint64_t) 0)
#define PUT(...) PUT_(__VA_ARGS__) /* slot, at, value */

/*
 * Whether the command can say `v`. The base's own layout needs no more than the checks written
 * out below; one with narrower or fixed fields does.
 */
#ifdef GEMMINI_LAYOUT_HEADER
#define HOLDS_(slot, low, width, fixed, v) \
    ((slot) < 0 ? (uint64_t) (v) == (uint64_t) (fixed) : (width) > 63 || ((uint64_t) (v) >> ((width) & 63)) == 0)
#define HOLDS(at, v) (HOLDS_(at, v) || too_large(#at, (uint64_t) (v), at))

/* The design is at fault, not the program: name the field. */
static int too_large(const char *at, uint64_t value, int slot, unsigned low, unsigned width, uint64_t fixed) {
    const char *field = at + sizeof("GEMMINI_AT_") - 1;
    (void) low;
    if (slot < 0) {
        fprintf(stderr, "error: this design always sends %s as %llu, and the program needs %llu\n", field,
                (unsigned long long) fixed, (unsigned long long) value);
    } else {
        fprintf(stderr, "error: this design has %u bits for %s, and the program needs 0x%llx in it\n", width, field,
                (unsigned long long) value);
    }
    return 0;
}
#else
#define HOLDS(...) 1
#endif
/* A local address: one field, or in a design that has it in pieces each of them (_EACH). */
#ifdef GEMMINI_ADDRESSES_SPLIT
#define PIECE(v, from, bits) ((uint64_t) (v) >> (from) & (((uint64_t) 1 << (bits)) - 1))
#define PUT_PIECE(slot, v, from, bits, at) | PUT(slot, at, PIECE(v, from, bits))
#define PUT_ADDR(slot, at, v) ((uint64_t) 0 at##_EACH(PUT_PIECE, slot, v))
#define HOLDS_PIECE(slot, v, from, bits, at) \
    && (HOLDS_(at, PIECE(v, from, bits)) || too_large(#at, PIECE(v, from, bits), at))
#define HOLDS_ADDR(at, v) (1 at##_EACH(HOLDS_PIECE, 0, v))
#else
#define PUT_ADDR PUT
#define HOLDS_ADDR HOLDS
#endif
/* A field no caller sets is sent as 0. */
#define SENT_AS_ZERO_(slot, low, width, fixed) ((slot) >= 0 || (fixed) == 0)
#define SENT_AS_ZERO(at) _Static_assert(SENT_AS_ZERO_(at), "the encoder sends 0 in " #at)

static void set_command(gemmini_command_t *command, uint32_t funct, uint64_t rs1, uint64_t rs2) {
    command->funct = funct;
    command->xd    = (uint8_t) gemmini_funct_has_response(funct);
    command->xs1   = 1;
    command->xs2   = 1;
    command->rs1   = rs1;
    command->rs2   = rs2;
}

/* One of the two operands of a command: a row count, a column count and a local address, given as what
 * PUT_ADDR makes of it: the name of an address would be expanded on its way through here. */
#define OPERAND(slot, at_rows, rows, at_cols, cols, addr) (PUT(slot, at_rows, rows) | PUT(slot, at_cols, cols) | addr)

static int rows_cols_fit(uint32_t rows, uint32_t cols) {
    return rows <= GEMMINI_ROWS_COLS_MAX && cols <= GEMMINI_ROWS_COLS_MAX;
}

int gemmini_funct_is_supported(uint32_t funct) {
    switch (funct) {
        case GEMMINI_FUNCT_CONFIG:
        case GEMMINI_FUNCT_MVIN2:
        case GEMMINI_FUNCT_MVIN:
        case GEMMINI_FUNCT_MVOUT:
        case GEMMINI_FUNCT_COMPUTE_PRELOADED:
        case GEMMINI_FUNCT_COMPUTE_ACCUMULATE:
        case GEMMINI_FUNCT_PRELOAD:
        case GEMMINI_FUNCT_FLUSH:
        case GEMMINI_LOOP_WS_FUNCT_0:
#if GEMMINI_LOOP_WS_COMMANDS > 1
        case GEMMINI_LOOP_WS_FUNCT_1:
#endif
#if GEMMINI_LOOP_WS_COMMANDS > 2
        case GEMMINI_LOOP_WS_FUNCT_2:
#endif
#if GEMMINI_LOOP_WS_COMMANDS > 3
        case GEMMINI_LOOP_WS_FUNCT_3:
#endif
#if GEMMINI_LOOP_WS_COMMANDS > 4
        case GEMMINI_LOOP_WS_FUNCT_4:
#endif
#if GEMMINI_LOOP_WS_COMMANDS > 5
        case GEMMINI_LOOP_WS_FUNCT_5:
#endif
        case GEMMINI_FUNCT_MVIN3:
        case GEMMINI_FUNCT_COUNTER:
            return 1;
        default:
            return 0;
    }
}

int gemmini_funct_has_response(uint32_t funct) {
    return funct == GEMMINI_FUNCT_COUNTER;
}

/* Set `command` and answer OK, or say that its fields cannot hold the values. */
#define ENCODED(command, funct, holds, rs1, rs2) \
    ((holds) ? (set_command(command, funct, rs1, rs2), GEMMINI_OK) : GEMMINI_ERR_INVALID_ARGUMENT)

#define TRANSFER_SLOT(at, slot) \
    (PUT(slot, at##_DRAM_ADDR, desc->dram_addr) | \
     OPERAND(slot, at##_ROWS, desc->rows, at##_COLS, desc->cols, PUT_ADDR(slot, at##_LOCAL_ADDR, desc->local_addr)))
#define TRANSFER(at, funct) \
    ENCODED(command, funct, HOLDS(at##_DRAM_ADDR, desc->dram_addr) && HOLDS_ADDR(at##_LOCAL_ADDR, desc->local_addr) && \
            HOLDS(at##_ROWS, desc->rows) && HOLDS(at##_COLS, desc->cols), TRANSFER_SLOT(at, 0), TRANSFER_SLOT(at, 1))

gemmini_status_t gemmini_encode_mvin(const gemmini_mvin_desc_t *desc, gemmini_command_t *command) {
    if (!desc || !command || desc->id > 2 || !rows_cols_fit(desc->rows, desc->cols)) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
#if GEMMINI_MVIN_ALIKE
    static const uint32_t funct_by_id[3] = { GEMMINI_FUNCT_MVIN, GEMMINI_FUNCT_MVIN2, GEMMINI_FUNCT_MVIN3 };
    return TRANSFER(GEMMINI_AT_MVIN, funct_by_id[desc->id]);
#else
    return desc->id == 0 ? TRANSFER(GEMMINI_AT_MVIN, GEMMINI_FUNCT_MVIN) :
           desc->id == 1 ? TRANSFER(GEMMINI_AT_MVIN2, GEMMINI_FUNCT_MVIN2) :
                           TRANSFER(GEMMINI_AT_MVIN3, GEMMINI_FUNCT_MVIN3);
#endif
}

gemmini_status_t gemmini_encode_mvout(const gemmini_mvout_desc_t *desc, gemmini_command_t *command) {
    if (!desc || !command || !rows_cols_fit(desc->rows, desc->cols)) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
    return TRANSFER(GEMMINI_AT_MVOUT, GEMMINI_FUNCT_MVOUT);
}

gemmini_status_t gemmini_encode_preload(const gemmini_preload_desc_t *desc, gemmini_command_t *command) {
    if (!desc || !command || !rows_cols_fit(desc->bd_rows, desc->bd_cols) || !rows_cols_fit(desc->c_rows, desc->c_cols)) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
#define PRELOAD_SLOT(slot) \
    (OPERAND(slot, GEMMINI_AT_PRELOAD_B_ROWS, desc->bd_rows, GEMMINI_AT_PRELOAD_B_COLS, desc->bd_cols, \
             PUT_ADDR(slot, GEMMINI_AT_PRELOAD_B_ADDR, desc->bd_addr)) | \
     OPERAND(slot, GEMMINI_AT_PRELOAD_C_ROWS, desc->c_rows, GEMMINI_AT_PRELOAD_C_COLS, desc->c_cols, \
             PUT_ADDR(slot, GEMMINI_AT_PRELOAD_C_ADDR, desc->c_addr)))
    return ENCODED(command, GEMMINI_FUNCT_PRELOAD,
                   HOLDS(GEMMINI_AT_PRELOAD_B_ROWS, desc->bd_rows) && HOLDS(GEMMINI_AT_PRELOAD_B_COLS, desc->bd_cols) &&
                       HOLDS_ADDR(GEMMINI_AT_PRELOAD_B_ADDR, desc->bd_addr) && HOLDS(GEMMINI_AT_PRELOAD_C_ROWS, desc->c_rows) &&
                       HOLDS(GEMMINI_AT_PRELOAD_C_COLS, desc->c_cols) && HOLDS_ADDR(GEMMINI_AT_PRELOAD_C_ADDR, desc->c_addr),
                   PRELOAD_SLOT(0), PRELOAD_SLOT(1));
}

gemmini_status_t gemmini_encode_compute(const gemmini_compute_desc_t *desc, gemmini_command_t *command) {
    if (!desc || !command || !rows_cols_fit(desc->a_rows, desc->a_cols) || !rows_cols_fit(desc->bd_rows, desc->bd_cols)) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
#define COMPUTE_SLOT(at, slot) \
    (OPERAND(slot, at##_A_ROWS, desc->a_rows, at##_A_COLS, desc->a_cols, PUT_ADDR(slot, at##_A_ADDR, desc->a_addr)) | \
     OPERAND(slot, at##_D_ROWS, desc->bd_rows, at##_D_COLS, desc->bd_cols, PUT_ADDR(slot, at##_D_ADDR, desc->bd_addr)))
#define COMPUTE(at, funct) \
    ENCODED(command, funct, HOLDS(at##_A_ROWS, desc->a_rows) && HOLDS(at##_A_COLS, desc->a_cols) && \
            HOLDS_ADDR(at##_A_ADDR, desc->a_addr) && HOLDS(at##_D_ROWS, desc->bd_rows) && \
            HOLDS(at##_D_COLS, desc->bd_cols) && HOLDS_ADDR(at##_D_ADDR, desc->bd_addr), COMPUTE_SLOT(at, 0), COMPUTE_SLOT(at, 1))
#if GEMMINI_COMPUTE_ALIKE
    return COMPUTE(GEMMINI_AT_COMPUTE, desc->accumulate ? GEMMINI_FUNCT_COMPUTE_ACCUMULATE : GEMMINI_FUNCT_COMPUTE_PRELOADED);
#else
    return desc->accumulate ? COMPUTE(GEMMINI_AT_COMPUTE_ACCUMULATE, GEMMINI_FUNCT_COMPUTE_ACCUMULATE) :
                              COMPUTE(GEMMINI_AT_COMPUTE_PRELOADED, GEMMINI_FUNCT_COMPUTE_PRELOADED);
#endif
}

gemmini_status_t gemmini_encode_config_ex(const gemmini_config_ex_desc_t *desc, gemmini_command_t *command) {
    if (!desc || !command || desc->dataflow > GEMMINI_DATAFLOW_WS || !FITS(desc->activation, 4) ||
        !FITS(desc->a_stride, 16) || !FITS(desc->c_stride, 16)) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
    SENT_AS_ZERO(GEMMINI_AT_CONFIG_EX_RELU6_SHIFT);
#define CONFIG_EX_SLOT(slot) \
    (PUT(slot, GEMMINI_AT_CONFIG_EX_ACC_SCALE_BITS, desc->acc_scale_bits) | \
     PUT(slot, GEMMINI_AT_CONFIG_EX_A_STRIDE, desc->a_stride) | \
     PUT(slot, GEMMINI_AT_CONFIG_EX_B_TRANSPOSE, desc->b_transpose) | \
     PUT(slot, GEMMINI_AT_CONFIG_EX_A_TRANSPOSE, desc->a_transpose) | \
     PUT(slot, GEMMINI_AT_CONFIG_EX_SET_ONLY_STRIDES, desc->set_only_strides) | \
     PUT(slot, GEMMINI_AT_CONFIG_EX_ACTIVATION, desc->activation) | \
     PUT(slot, GEMMINI_AT_CONFIG_EX_DATAFLOW, desc->dataflow) | \
     PUT(slot, GEMMINI_AT_CONFIG_EX_KIND, GEMMINI_CONFIG_EX) | \
     PUT(slot, GEMMINI_AT_CONFIG_EX_C_STRIDE, desc->c_stride) | \
     PUT(slot, GEMMINI_AT_CONFIG_EX_IN_SHIFT, desc->sys_shift))
    return ENCODED(command, GEMMINI_FUNCT_CONFIG,
                   HOLDS(GEMMINI_AT_CONFIG_EX_ACC_SCALE_BITS, desc->acc_scale_bits) &&
                       HOLDS(GEMMINI_AT_CONFIG_EX_A_STRIDE, desc->a_stride) &&
                       HOLDS(GEMMINI_AT_CONFIG_EX_B_TRANSPOSE, desc->b_transpose) &&
                       HOLDS(GEMMINI_AT_CONFIG_EX_A_TRANSPOSE, desc->a_transpose) &&
                       HOLDS(GEMMINI_AT_CONFIG_EX_SET_ONLY_STRIDES, desc->set_only_strides) &&
                       HOLDS(GEMMINI_AT_CONFIG_EX_ACTIVATION, desc->activation) &&
                       HOLDS(GEMMINI_AT_CONFIG_EX_DATAFLOW, desc->dataflow) &&
                       HOLDS(GEMMINI_AT_CONFIG_EX_C_STRIDE, desc->c_stride) &&
                       HOLDS(GEMMINI_AT_CONFIG_EX_IN_SHIFT, desc->sys_shift),
                   CONFIG_EX_SLOT(0), CONFIG_EX_SLOT(1));
}

gemmini_status_t gemmini_encode_config_ld(const gemmini_config_ld_desc_t *desc, gemmini_command_t *command) {
    if (!desc || !command || desc->id > 2 || !FITS(desc->block_mvin_stride, 16) || !FITS(desc->pixel_repeats, 8)) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
#define CONFIG_LD_SLOT(slot) \
    (PUT(slot, GEMMINI_AT_CONFIG_LD_SCALE_BITS, desc->scale_bits) | \
     PUT(slot, GEMMINI_AT_CONFIG_LD_BLOCK_STRIDE, desc->block_mvin_stride) | \
     PUT(slot, GEMMINI_AT_CONFIG_LD_PIXEL_REPEATS, desc->pixel_repeats) | \
     PUT(slot, GEMMINI_AT_CONFIG_LD_STATE_ID, desc->id) | \
     PUT(slot, GEMMINI_AT_CONFIG_LD_SHRINK, desc->shrunk) | \
     PUT(slot, GEMMINI_AT_CONFIG_LD_KIND, GEMMINI_CONFIG_LD) | \
     PUT(slot, GEMMINI_AT_CONFIG_LD_DRAM_STRIDE_BYTES, desc->stride))
    return ENCODED(command, GEMMINI_FUNCT_CONFIG,
                   HOLDS(GEMMINI_AT_CONFIG_LD_SCALE_BITS, desc->scale_bits) &&
                       HOLDS(GEMMINI_AT_CONFIG_LD_BLOCK_STRIDE, desc->block_mvin_stride) &&
                       HOLDS(GEMMINI_AT_CONFIG_LD_PIXEL_REPEATS, desc->pixel_repeats) &&
                       HOLDS(GEMMINI_AT_CONFIG_LD_STATE_ID, desc->id) &&
                       HOLDS(GEMMINI_AT_CONFIG_LD_SHRINK, desc->shrunk) &&
                       HOLDS(GEMMINI_AT_CONFIG_LD_DRAM_STRIDE_BYTES, desc->stride),
                   CONFIG_LD_SLOT(0), CONFIG_LD_SLOT(1));
}

gemmini_status_t gemmini_encode_config_st(const gemmini_config_st_desc_t *desc, gemmini_command_t *command) {
    if (!desc || !command || !FITS(desc->activation, 2)) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
    SENT_AS_ZERO(GEMMINI_AT_CONFIG_ST_POOL_STRIDE);
    SENT_AS_ZERO(GEMMINI_AT_CONFIG_ST_POOL_SIZE);
    SENT_AS_ZERO(GEMMINI_AT_CONFIG_ST_UPAD);
    SENT_AS_ZERO(GEMMINI_AT_CONFIG_ST_LPAD);
    SENT_AS_ZERO(GEMMINI_AT_CONFIG_ST_POOL_OUT_DIM);
    SENT_AS_ZERO(GEMMINI_AT_CONFIG_ST_POROWS);
    SENT_AS_ZERO(GEMMINI_AT_CONFIG_ST_POCOLS);
    SENT_AS_ZERO(GEMMINI_AT_CONFIG_ST_OROWS);
    SENT_AS_ZERO(GEMMINI_AT_CONFIG_ST_OCOLS);
#define CONFIG_ST_SLOT(slot) \
    (PUT(slot, GEMMINI_AT_CONFIG_ST_ACTIVATION, desc->activation) | \
     PUT(slot, GEMMINI_AT_CONFIG_ST_KIND, GEMMINI_CONFIG_ST) | \
     PUT(slot, GEMMINI_AT_CONFIG_ST_ACC_SCALE_BITS, desc->acc_scale_bits) | \
     PUT(slot, GEMMINI_AT_CONFIG_ST_DRAM_STRIDE_BYTES, desc->stride))
    return ENCODED(command, GEMMINI_FUNCT_CONFIG,
                   HOLDS(GEMMINI_AT_CONFIG_ST_ACTIVATION, desc->activation) &&
                       HOLDS(GEMMINI_AT_CONFIG_ST_ACC_SCALE_BITS, desc->acc_scale_bits) &&
                       HOLDS(GEMMINI_AT_CONFIG_ST_DRAM_STRIDE_BYTES, desc->stride),
                   CONFIG_ST_SLOT(0), CONFIG_ST_SLOT(1));
}

gemmini_status_t gemmini_encode_flush(const gemmini_flush_desc_t *desc, gemmini_command_t *command) {
    if (!desc || !command) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
    set_command(command, GEMMINI_FUNCT_FLUSH, (uint64_t) desc->skip, 0);
    return GEMMINI_OK;
}

gemmini_status_t gemmini_encode_loop_ws(const gemmini_loop_ws_desc_t *desc,
                                        gemmini_command_t commands[GEMMINI_LOOP_WS_COMMANDS]) {
    if (!desc || !commands || !FITS(desc->i, 16) || !FITS(desc->j, 16) || !FITS(desc->k, 16) ||
        !FITS(desc->pad_i, 16) || !FITS(desc->pad_j, 16) || !FITS(desc->pad_k, 16) || !FITS(desc->activation, 8) ||
        !FITS(desc->a_spad_id, 2) || !FITS(desc->b_spad_id, 2)) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
    if (!(HOLDS(GEMMINI_AT_LOOP_WS_PAD_K, desc->pad_k) &&
          HOLDS(GEMMINI_AT_LOOP_WS_PAD_J, desc->pad_j) &&
          HOLDS(GEMMINI_AT_LOOP_WS_PAD_I, desc->pad_i) &&
          HOLDS(GEMMINI_AT_LOOP_WS_K, desc->k) &&
          HOLDS(GEMMINI_AT_LOOP_WS_J, desc->j) &&
          HOLDS(GEMMINI_AT_LOOP_WS_I, desc->i) &&
          HOLDS(GEMMINI_AT_LOOP_WS_A, desc->a) &&
          HOLDS(GEMMINI_AT_LOOP_WS_B, desc->b) &&
          HOLDS(GEMMINI_AT_LOOP_WS_D, desc->d) &&
          HOLDS(GEMMINI_AT_LOOP_WS_C, desc->c) &&
          HOLDS(GEMMINI_AT_LOOP_WS_A_STRIDE, desc->a_stride) &&
          HOLDS(GEMMINI_AT_LOOP_WS_B_STRIDE, desc->b_stride) &&
          HOLDS(GEMMINI_AT_LOOP_WS_D_STRIDE, desc->d_stride) &&
          HOLDS(GEMMINI_AT_LOOP_WS_C_STRIDE, desc->c_stride) &&
          HOLDS(GEMMINI_AT_LOOP_WS_A_SPAD_ID, desc->a_spad_id) &&
          HOLDS(GEMMINI_AT_LOOP_WS_B_SPAD_ID, desc->b_spad_id) &&
          HOLDS(GEMMINI_AT_LOOP_WS_ACTIVATION, desc->activation) &&
          HOLDS(GEMMINI_AT_LOOP_WS_LOW_D, desc->low_d) &&
          HOLDS(GEMMINI_AT_LOOP_WS_FULL_C, desc->full_c) &&
          HOLDS(GEMMINI_AT_LOOP_WS_EX_ACCUMULATE, desc->ex_accumulate) &&
          HOLDS(GEMMINI_AT_LOOP_WS_IS_RESADD, desc->is_resadd) &&
          HOLDS(GEMMINI_AT_LOOP_WS_B_TRANSPOSE, desc->b_transpose) &&
          HOLDS(GEMMINI_AT_LOOP_WS_A_TRANSPOSE, desc->a_transpose))) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
#define LOOP_WS_SLOT(slot) \
    (PUT(slot, GEMMINI_AT_LOOP_WS_PAD_K, desc->pad_k) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_PAD_J, desc->pad_j) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_PAD_I, desc->pad_i) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_K, desc->k) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_J, desc->j) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_I, desc->i) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_A, desc->a) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_B, desc->b) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_D, desc->d) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_C, desc->c) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_A_STRIDE, desc->a_stride) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_B_STRIDE, desc->b_stride) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_D_STRIDE, desc->d_stride) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_C_STRIDE, desc->c_stride) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_A_SPAD_ID, desc->a_spad_id) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_B_SPAD_ID, desc->b_spad_id) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_ACTIVATION, desc->activation) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_LOW_D, desc->low_d) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_FULL_C, desc->full_c) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_EX_ACCUMULATE, desc->ex_accumulate) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_IS_RESADD, desc->is_resadd) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_B_TRANSPOSE, desc->b_transpose) | \
     PUT(slot, GEMMINI_AT_LOOP_WS_A_TRANSPOSE, desc->a_transpose))
#define LOOP_WS_COMMAND(n) set_command(&commands[n], GEMMINI_LOOP_WS_FUNCT_##n, LOOP_WS_SLOT(2 * n), LOOP_WS_SLOT(2 * n + 1))
    LOOP_WS_COMMAND(0);
#if GEMMINI_LOOP_WS_COMMANDS > 1
    LOOP_WS_COMMAND(1);
#endif
#if GEMMINI_LOOP_WS_COMMANDS > 2
    LOOP_WS_COMMAND(2);
#endif
#if GEMMINI_LOOP_WS_COMMANDS > 3
    LOOP_WS_COMMAND(3);
#endif
#if GEMMINI_LOOP_WS_COMMANDS > 4
    LOOP_WS_COMMAND(4);
#endif
#if GEMMINI_LOOP_WS_COMMANDS > 5
    LOOP_WS_COMMAND(5);
#endif
    return GEMMINI_OK;
}

gemmini_status_t gemmini_encode_counter(const gemmini_counter_desc_t *desc, gemmini_command_t *command) {
    if (!desc || !command) {
        return GEMMINI_ERR_INVALID_ARGUMENT;
    }
    uint64_t rs1 = 0;
    switch (desc->op) {
        case GEMMINI_COUNTER_OP_READ:
            if (desc->index >= GEMMINI_COUNTER_SLOTS) {
                return GEMMINI_ERR_INVALID_ARGUMENT;
            }
            rs1 = (uint64_t) desc->index << GEMMINI_COUNTER_INDEX_SHIFT;
            break;
        case GEMMINI_COUNTER_OP_CONFIGURE: {
            const uint32_t max_event = GEMMINI_EVENT_WDMA_TOTAL_LATENCY;
            if (desc->index >= GEMMINI_COUNTER_SLOTS || desc->event > max_event) {
                return GEMMINI_ERR_INVALID_ARGUMENT;
            }
            const int      external = desc->event > GEMMINI_COUNTER_INCREMENTAL_EVENTS;
            const uint32_t code     = external ? desc->event - GEMMINI_COUNTER_INCREMENTAL_EVENTS : desc->event;
            rs1 = ((uint64_t) desc->index << GEMMINI_COUNTER_INDEX_SHIFT) | GEMMINI_COUNTER_CONFIGURE |
                  ((uint64_t) (code & GEMMINI_COUNTER_EVENT_MASK) << GEMMINI_COUNTER_EVENT_SHIFT) |
                  ((uint64_t) external << GEMMINI_COUNTER_EXTERNAL_BIT);
            break;
        }
        case GEMMINI_COUNTER_OP_SNAPSHOT_TAKE:
            rs1 = GEMMINI_COUNTER_SNAPSHOT_TAKE;
            break;
        case GEMMINI_COUNTER_OP_SNAPSHOT_RESET:
            rs1 = GEMMINI_COUNTER_SNAPSHOT_RESET;
            break;
        case GEMMINI_COUNTER_OP_RESET:
            rs1 = GEMMINI_COUNTER_RESET;
            break;
        default:
            return GEMMINI_ERR_INVALID_ARGUMENT;
    }
    set_command(command, GEMMINI_FUNCT_COUNTER, rs1, 0);
    return GEMMINI_OK;
}
