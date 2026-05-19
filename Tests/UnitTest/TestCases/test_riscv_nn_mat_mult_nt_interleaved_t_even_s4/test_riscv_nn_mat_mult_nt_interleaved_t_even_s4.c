/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 C-SKY Microsystems Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <limits.h>
#include <string.h>

#include "riscv_nnsupportfunctions.h"
#include "unity.h"

/*
 * Scalar reference for riscv_nn_mat_mult_nt_interleaved_t_even_s4.
 *
 * packed_rhs layout (4 rows per block, rows evaluated as pairs 0&2, 1&3):
 *   row 0: packed_rhs[0 .. rhs_cols/2-1]
 *   row 1: packed_rhs[rhs_cols/2 .. rhs_cols-1]
 *   row 2: packed_rhs[rhs_cols .. 3*rhs_cols/2-1]
 *   row 3: packed_rhs[3*rhs_cols/2 .. 2*rhs_cols-1]
 *
 * lhs is interleaved: two consecutive lhs rows are separated by lhs_cols_offset bytes.
 *
 * dst layout: output rows are stored at stride rhs_rows within each lhs row block.
 */
static void reference_mat_mult_nt_interleaved_t_even_s4(const int8_t *lhs,
                                                        const int8_t *packed_rhs,
                                                        const int32_t *bias,
                                                        int8_t *dst,
                                                        const int32_t *dst_multipliers,
                                                        const int32_t *dst_shifts,
                                                        const int32_t lhs_rows,
                                                        const int32_t rhs_rows,
                                                        const int32_t rhs_cols,
                                                        const int32_t lhs_offset,
                                                        const int32_t dst_offset,
                                                        const int32_t activation_min,
                                                        const int32_t activation_max,
                                                        const int32_t lhs_cols_offset)
{
    const int32_t rhs_cols_int4 = rhs_cols >> 1;

    for (int32_t rhs_rows_idx = 0; rhs_rows_idx <= (rhs_rows - 4); rhs_rows_idx += 4)
    {
        const int8_t *lhs_ptr = &lhs[0];
        int8_t *dst_ptr = &dst[0];

        for (int32_t lhs_rows_idx = (lhs_rows >> 1); lhs_rows_idx > 0; --lhs_rows_idx)
        {
            const int8_t *packed_rhs_ptr = &packed_rhs[0];

            int32_t res00 = 0, res01 = 0, res10 = 0, res11 = 0;
            int32_t spillover00 = 0, spillover01 = 0, spillover10 = 0, spillover11 = 0;

            if (bias)
            {
                res00 = bias[rhs_rows_idx];
                res01 = bias[rhs_rows_idx + 2];
                res10 = bias[rhs_rows_idx];
                res11 = bias[rhs_rows_idx + 2];
            }

            for (int32_t rhs_cols_idx = rhs_cols_int4; rhs_cols_idx != 0; --rhs_cols_idx)
            {
                int8_t rhs_low0 = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;
                int8_t rhs_high0 = packed_rhs_ptr[0] >> 4;
                int8_t rhs_low1 = (int8_t)(packed_rhs_ptr[rhs_cols] << 4) >> 4;
                int8_t rhs_high1 = packed_rhs_ptr[rhs_cols] >> 4;

                int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
                int32_t lhs_high = (int8_t)lhs_ptr[1] + lhs_offset;

                res00 += lhs_low * rhs_low0;
                res00 += lhs_high * rhs_high0;
                res01 += lhs_low * rhs_low1;
                res01 += lhs_high * rhs_high1;

                lhs_low = (int8_t)lhs_ptr[lhs_cols_offset] + lhs_offset;
                lhs_high = (int8_t)lhs_ptr[lhs_cols_offset + 1] + lhs_offset;
                res10 += lhs_low * rhs_low0;
                res10 += lhs_high * rhs_high0;
                res11 += lhs_low * rhs_low1;
                res11 += lhs_high * rhs_high1;

                ++packed_rhs_ptr;
                lhs_ptr += 2;
            }

            lhs_ptr -= rhs_cols;

            res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
            res01 = riscv_nn_requantize(res01, dst_multipliers[rhs_rows_idx + 2], dst_shifts[rhs_rows_idx + 2]);
            res10 = riscv_nn_requantize(res10, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
            res11 = riscv_nn_requantize(res11, dst_multipliers[rhs_rows_idx + 2], dst_shifts[rhs_rows_idx + 2]);

            res00 = MAX(MIN(res00 + dst_offset, activation_max), activation_min);
            res01 = MAX(MIN(res01 + dst_offset, activation_max), activation_min);
            res10 = MAX(MIN(res10 + dst_offset, activation_max), activation_min);
            res11 = MAX(MIN(res11 + dst_offset, activation_max), activation_min);

            dst_ptr[0] = (int8_t)res00;
            dst_ptr[2] = (int8_t)res01;
            dst_ptr += rhs_rows;
            dst_ptr[0] = (int8_t)res10;
            dst_ptr[2] = (int8_t)res11;
            dst_ptr -= rhs_rows;

            /* Process rhs_row[1] and rhs_row[3] */
            res00 = spillover00;
            res01 = spillover01;
            res10 = spillover10;
            res11 = spillover11;
            if (bias)
            {
                res00 += bias[rhs_rows_idx + 1];
                res01 += bias[rhs_rows_idx + 3];
                res10 += bias[rhs_rows_idx + 1];
                res11 += bias[rhs_rows_idx + 3];
            }

            for (int32_t rhs_cols_idx = rhs_cols_int4; rhs_cols_idx != 0; --rhs_cols_idx)
            {
                int8_t rhs_low0 = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;
                int8_t rhs_high0 = packed_rhs_ptr[0] >> 4;
                int8_t rhs_low1 = (int8_t)(packed_rhs_ptr[rhs_cols] << 4) >> 4;
                int8_t rhs_high1 = packed_rhs_ptr[rhs_cols] >> 4;

                int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
                int32_t lhs_high = (int8_t)lhs_ptr[1] + lhs_offset;

                res00 += lhs_low * rhs_low0;
                res00 += lhs_high * rhs_high0;
                res01 += lhs_low * rhs_low1;
                res01 += lhs_high * rhs_high1;

                lhs_low = (int8_t)lhs_ptr[lhs_cols_offset] + lhs_offset;
                lhs_high = (int8_t)lhs_ptr[lhs_cols_offset + 1] + lhs_offset;

                res10 += lhs_low * rhs_low0;
                res10 += lhs_high * rhs_high0;
                res11 += lhs_low * rhs_low1;
                res11 += lhs_high * rhs_high1;

                ++packed_rhs_ptr;
                lhs_ptr += 2;
            }

            res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);
            res01 = riscv_nn_requantize(res01, dst_multipliers[rhs_rows_idx + 3], dst_shifts[rhs_rows_idx + 3]);
            res10 = riscv_nn_requantize(res10, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);
            res11 = riscv_nn_requantize(res11, dst_multipliers[rhs_rows_idx + 3], dst_shifts[rhs_rows_idx + 3]);

            res00 = MAX(MIN(res00 + dst_offset, activation_max), activation_min);
            res01 = MAX(MIN(res01 + dst_offset, activation_max), activation_min);
            res10 = MAX(MIN(res10 + dst_offset, activation_max), activation_min);
            res11 = MAX(MIN(res11 + dst_offset, activation_max), activation_min);

            dst_ptr[1] = (int8_t)res00;
            dst_ptr[3] = (int8_t)res01;
            dst_ptr += rhs_rows;
            dst_ptr[1] = (int8_t)res10;
            dst_ptr[3] = (int8_t)res11;
            dst_ptr += rhs_rows;

            lhs_ptr -= rhs_cols;
            lhs_ptr += 2 * lhs_cols_offset;
        }

        packed_rhs += 2 * rhs_cols;
        dst += 4;
    }
}

/* Pack two s4 values into one byte: low nibble first */
static int8_t pack_s4(int8_t low, int8_t high)
{
    return (int8_t)(((high & 0x0F) << 4) | (low & 0x0F));
}

void mat_mult_nt_interleaved_t_even_s4_basic_riscv(void)
{
    /* lhs_rows=2, rhs_rows=4, rhs_cols=4 (even) */
    /* lhs is interleaved: row 0 and row 1 side by side, lhs_cols_offset = rhs_cols = 4 */
    const int8_t lhs[] = {
        1, 2, 3, 4,   /* lhs row 0 */
        -1, -2, -3, -4, /* lhs row 1 */
    };
    const int32_t lhs_cols_offset = 4;

    /* packed_rhs: 4 rhs rows, each with 4 s4 values (2 packed bytes per row)
     * Layout: row0(2B) row1(2B) row2(2B) row3(2B)
     * rhs_cols=4 so stride between pair rows = rhs_cols = 4 bytes
     * Pair 0&2: row0 at offset 0, row2 at offset 4
     * Pair 1&3: row1 at offset 2, row3 at offset 6
     */
    /* row0: {1,2,3,4} -> pack(1,2), pack(3,4) */
    /* row1: {-1,-2,-3,-4} -> pack(-1,-2), pack(-3,-4) */
    /* row2: {2,1,2,1} -> pack(2,1), pack(2,1) */
    /* row3: {-2,-1,-2,-1} -> pack(-2,-1), pack(-2,-1) */
    const int8_t packed_rhs[] = {
        pack_s4(1, 2), pack_s4(3, 4),       /* row 0 */
        pack_s4(-1, -2), pack_s4(-3, -4),   /* row 1 */
        pack_s4(2, 1), pack_s4(2, 1),       /* row 2 */
        pack_s4(-2, -1), pack_s4(-2, -1),   /* row 3 */
    };

    const int32_t bias[] = {0, 0, 0, 0};
    const int32_t dst_multipliers[] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};
    const int32_t dst_shifts[] = {0, 0, 0, 0};
    const int32_t lhs_offset = 0;
    const int32_t dst_offset = 0;

    int8_t expected[8] = {0};
    int8_t output[8] = {0};

    reference_mat_mult_nt_interleaved_t_even_s4(lhs, packed_rhs, bias, expected, dst_multipliers, dst_shifts,
                                                2, 4, 4, lhs_offset, dst_offset, -128, 127, lhs_cols_offset);

    riscv_cmsis_nn_status result = riscv_nn_mat_mult_nt_interleaved_t_even_s4(
        lhs, packed_rhs, bias, output, dst_multipliers, dst_shifts, 2, 4, 4, lhs_offset, dst_offset, -128, 127,
        lhs_cols_offset);

    TEST_ASSERT_EQUAL(RISCV_CMSIS_NN_SUCCESS, result);
    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, output, 8);
}

void mat_mult_nt_interleaved_t_even_s4_with_offset_riscv(void)
{
    /* lhs_rows=2, rhs_rows=4, rhs_cols=4, lhs_offset=3 */
    const int8_t lhs[] = {
        5, -3, 7, -1,
        -5, 3, -7, 1,
    };
    const int32_t lhs_cols_offset = 4;

    const int8_t packed_rhs[] = {
        pack_s4(1, -1), pack_s4(2, -2),
        pack_s4(3, -3), pack_s4(4, -4),
        pack_s4(-1, 1), pack_s4(-2, 2),
        pack_s4(-3, 3), pack_s4(-4, 4),
    };

    const int32_t bias[] = {10, -10, 5, -5};
    const int32_t dst_multipliers[] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};
    const int32_t dst_shifts[] = {0, 0, 0, 0};
    const int32_t lhs_offset = 3;
    const int32_t dst_offset = 0;

    int8_t expected[8] = {0};
    int8_t output[8] = {0};

    reference_mat_mult_nt_interleaved_t_even_s4(lhs, packed_rhs, bias, expected, dst_multipliers, dst_shifts,
                                                2, 4, 4, lhs_offset, dst_offset, -128, 127, lhs_cols_offset);

    riscv_cmsis_nn_status result = riscv_nn_mat_mult_nt_interleaved_t_even_s4(
        lhs, packed_rhs, bias, output, dst_multipliers, dst_shifts, 2, 4, 4, lhs_offset, dst_offset, -128, 127,
        lhs_cols_offset);

    TEST_ASSERT_EQUAL(RISCV_CMSIS_NN_SUCCESS, result);
    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, output, 8);
}
