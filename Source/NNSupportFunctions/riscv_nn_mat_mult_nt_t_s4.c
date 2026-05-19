/*
 * SPDX-FileCopyrightText: Copyright 2023-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

/* ----------------------------------------------------------------------
 * Project:      CMSIS NN Library
 * Title:        riscv_nn_mat_mult_nt_t_s4.c
 * Description:  Matrix multiplication support function with the right-hand-side (rhs) matrix transposed, and 4 bit rhs.
 *
 * $Date:        21 April 2026
 * $Revision:    V.1.4.0
 *
 * Target :  RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnsupportfunctions.h"

/**
 * @ingroup groupSupport
 */

/**
 * @addtogroup supportConvolution
 * @{
 */

/*
 * s4 matrix multiplication with the right-hand-side matrix transposed
 *
 * Refer header file for details.
 *
 */
riscv_cmsis_nn_status riscv_nn_mat_mult_nt_t_s4(const int8_t *lhs,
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
#if defined(RISCV_MATH_DSP)
    /* SMAQA fast path for even rhs_cols. Each packed rhs row occupies exactly
     * rhs_cols/2 bytes, so adjacent rows are byte-aligned (no nibble straddle).
     * read_s4x4_to_s8x4_packed unpacks 2 bytes → int8x4 matching the int8x4
     * layout produced by riscv_nn_read_s8x4_ia on the lhs side.
     *
     * The SMAQA 4-col loop consumes rhs_cols/4 iterations; any rhs_cols % 4 == 2
     * tail is handled with scalar byte extraction after the SMAQA loop.
     *
     * Math: acc = sum_k (lhs[k] + lhs_offset) * rhs[k]
     *           = sum_k lhs[k]*rhs[k]  +  lhs_offset * sum_k rhs[k]
     *           = SMAQA-accumulated dot  +  lhs_offset * rhs_sum
     * rhs_sum precomputed once per rhs-row-pair using SMAQA(sum, rhs, 0x01010101). */
    if ((rhs_cols & 1) == 0)
    {
        const int32_t lhs_cols_off1 = lhs_cols_offset - 4;
        const int32_t rhs_cols_bytes = rhs_cols >> 1;
        const int32_t col_loop_cnt = rhs_cols >> 2;
        const int32_t col_tail2 = (rhs_cols & 2) != 0;  /* 0 or 1: extra tail byte */
        const int32_t ones = 0x01010101;

        for (int32_t rhs_rows_idx = 0; rhs_rows_idx <= (rhs_rows - 2); rhs_rows_idx += 2)
        {
            /* Precompute per-rhs-row weight sums once for all lhs rows in this pair. */
            int32_t rhs_0_sum = 0;
            int32_t rhs_1_sum = 0;
            {
                const int8_t *p0 = packed_rhs;
                const int8_t *p1 = packed_rhs + rhs_cols_bytes;
                for (int32_t j = col_loop_cnt; j != 0; j--)
                {
                    int32_t rhs_0_4 = read_s4x4_to_s8x4_packed(p0);
                    int32_t rhs_1_4 = read_s4x4_to_s8x4_packed(p1);
                    rhs_0_sum = SMAQA(rhs_0_sum, rhs_0_4, ones);
                    rhs_1_sum = SMAQA(rhs_1_sum, rhs_1_4, ones);
                    p0 += 2;
                    p1 += 2;
                }
                if (col_tail2)
                {
                    /* 2-col tail: 1 byte per row, unpack low/high nibbles */
                    int32_t t0 = (int8_t)(p0[0] << 4) >> 4;
                    int32_t t1 = p0[0] >> 4;
                    int32_t u0 = (int8_t)(p1[0] << 4) >> 4;
                    int32_t u1 = p1[0] >> 4;
                    rhs_0_sum += t0 + t1;
                    rhs_1_sum += u0 + u1;
                }
            }

            int32_t lhs_offset_contribution0 = lhs_offset * rhs_0_sum;
            int32_t lhs_offset_contribution1 = lhs_offset * rhs_1_sum;
            if (bias)
            {
                lhs_offset_contribution0 += bias[rhs_rows_idx];
                lhs_offset_contribution1 += bias[rhs_rows_idx + 1];
            }

            const int8_t *lhs_ptr = &lhs[0];
            int8_t *dst_ptr = &dst[0];

            int32_t lhs_rows_idx = lhs_rows >> 1;
            while (lhs_rows_idx)
            {
                const int8_t *packed_rhs_ptr = packed_rhs;

                int32_t res00 = lhs_offset_contribution0;
                int32_t res01 = lhs_offset_contribution1;
                int32_t res10 = lhs_offset_contribution0;
                int32_t res11 = lhs_offset_contribution1;

                for (int32_t j = col_loop_cnt; j != 0; j--)
                {
                    int32_t rhs_0_4 = read_s4x4_to_s8x4_packed(packed_rhs_ptr);
                    int32_t rhs_1_4 = read_s4x4_to_s8x4_packed(packed_rhs_ptr + rhs_cols_bytes);
                    packed_rhs_ptr += 2;

                    int32_t lhs_0_4 = riscv_nn_read_s8x4_ia((const int8_t **)&lhs_ptr);
                    int32_t lhs_1_4 = riscv_nn_read_s8x4((const int8_t *)&lhs_ptr[lhs_cols_off1]);

                    res00 = SMAQA(res00, lhs_0_4, rhs_0_4);
                    res01 = SMAQA(res01, lhs_0_4, rhs_1_4);
                    res10 = SMAQA(res10, lhs_1_4, rhs_0_4);
                    res11 = SMAQA(res11, lhs_1_4, rhs_1_4);
                }

                if (col_tail2)
                {
                    /* Scalar tail for 2 extra cols */
                    int32_t r0_low = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;
                    int32_t r0_high = packed_rhs_ptr[0] >> 4;
                    int32_t r1_low = (int8_t)(packed_rhs_ptr[rhs_cols_bytes] << 4) >> 4;
                    int32_t r1_high = packed_rhs_ptr[rhs_cols_bytes] >> 4;

                    int32_t l0 = (int8_t)lhs_ptr[0];
                    int32_t l1 = (int8_t)lhs_ptr[1];

                    res00 += l0 * r0_low + l1 * r0_high;
                    res01 += l0 * r1_low + l1 * r1_high;

                    int32_t l0_1 = (int8_t)lhs_ptr[lhs_cols_offset];
                    int32_t l1_1 = (int8_t)lhs_ptr[lhs_cols_offset + 1];

                    res10 += l0_1 * r0_low + l1_1 * r0_high;
                    res11 += l0_1 * r1_low + l1_1 * r1_high;

                    lhs_ptr += 2;  /* (packed_rhs_ptr not advanced — we'll rewind lhs_ptr below) */
                }

                res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
                res01 = riscv_nn_requantize(res01, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);
                res10 = riscv_nn_requantize(res10, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
                res11 = riscv_nn_requantize(res11, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);

                res00 += dst_offset;
                res01 += dst_offset;
                res10 += dst_offset;
                res11 += dst_offset;

                res00 = MAX(res00, activation_min);
                res00 = MIN(res00, activation_max);
                res01 = MAX(res01, activation_min);
                res01 = MIN(res01, activation_max);
                res10 = MAX(res10, activation_min);
                res10 = MIN(res10, activation_max);
                res11 = MAX(res11, activation_min);
                res11 = MIN(res11, activation_max);

                dst_ptr[0] = (int8_t)res00;
                dst_ptr[1] = (int8_t)res01;
                dst_ptr += rhs_rows;
                dst_ptr[0] = (int8_t)res10;
                dst_ptr[1] = (int8_t)res11;
                dst_ptr += rhs_rows;

                lhs_ptr -= rhs_cols;
                lhs_ptr += 2 * lhs_cols_offset;

                lhs_rows_idx--;
            }

            /* Left-over single lhs row */
            if (lhs_rows & 1)
            {
                const int8_t *packed_rhs_ptr = packed_rhs;
                int32_t res00 = lhs_offset_contribution0;
                int32_t res01 = lhs_offset_contribution1;

                for (int32_t j = col_loop_cnt; j != 0; j--)
                {
                    int32_t rhs_0_4 = read_s4x4_to_s8x4_packed(packed_rhs_ptr);
                    int32_t rhs_1_4 = read_s4x4_to_s8x4_packed(packed_rhs_ptr + rhs_cols_bytes);
                    packed_rhs_ptr += 2;

                    int32_t lhs_4 = riscv_nn_read_s8x4_ia((const int8_t **)&lhs_ptr);

                    res00 = SMAQA(res00, lhs_4, rhs_0_4);
                    res01 = SMAQA(res01, lhs_4, rhs_1_4);
                }

                if (col_tail2)
                {
                    int32_t r0_low = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;
                    int32_t r0_high = packed_rhs_ptr[0] >> 4;
                    int32_t r1_low = (int8_t)(packed_rhs_ptr[rhs_cols_bytes] << 4) >> 4;
                    int32_t r1_high = packed_rhs_ptr[rhs_cols_bytes] >> 4;

                    int32_t l0 = (int8_t)lhs_ptr[0];
                    int32_t l1 = (int8_t)lhs_ptr[1];

                    res00 += l0 * r0_low + l1 * r0_high;
                    res01 += l0 * r1_low + l1 * r1_high;
                }

                res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
                res01 = riscv_nn_requantize(res01, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);

                res00 += dst_offset;
                res01 += dst_offset;

                res00 = MAX(res00, activation_min);
                res00 = MIN(res00, activation_max);
                res01 = MAX(res01, activation_min);
                res01 = MIN(res01, activation_max);

                dst_ptr[0] = (int8_t)res00;
                dst_ptr[1] = (int8_t)res01;
            }

            packed_rhs += 2 * rhs_cols_bytes;
            dst += 2;
        }

        /* Left-over single rhs row */
        if (rhs_rows & 1)
        {
            const int8_t *lhs_ptr = &lhs[0];
            int8_t *dst_ptr = &dst[0];

            int32_t rhs_sum = 0;
            {
                const int8_t *p = packed_rhs;
                for (int32_t j = col_loop_cnt; j != 0; j--)
                {
                    int32_t rhs_4 = read_s4x4_to_s8x4_packed(p);
                    rhs_sum = SMAQA(rhs_sum, rhs_4, ones);
                    p += 2;
                }
                if (col_tail2)
                {
                    rhs_sum += ((int8_t)(p[0] << 4) >> 4) + (p[0] >> 4);
                }
            }
            int32_t lhs_offset_contribution = lhs_offset * rhs_sum;
            if (bias)
            {
                lhs_offset_contribution += bias[rhs_rows - 1];
            }

            for (int32_t lhs_rows_idx = 0; lhs_rows_idx < lhs_rows; ++lhs_rows_idx)
            {
                const int8_t *packed_rhs_ptr = packed_rhs;
                int32_t res00 = lhs_offset_contribution;

                for (int32_t j = col_loop_cnt; j != 0; j--)
                {
                    int32_t rhs_4 = read_s4x4_to_s8x4_packed(packed_rhs_ptr);
                    packed_rhs_ptr += 2;
                    int32_t lhs_4 = riscv_nn_read_s8x4_ia((const int8_t **)&lhs_ptr);
                    res00 = SMAQA(res00, lhs_4, rhs_4);
                }

                if (col_tail2)
                {
                    int32_t r_low = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;
                    int32_t r_high = packed_rhs_ptr[0] >> 4;
                    int32_t l0 = (int8_t)lhs_ptr[0];
                    int32_t l1 = (int8_t)lhs_ptr[1];
                    res00 += l0 * r_low + l1 * r_high;
                    lhs_ptr += 2;
                }

                lhs_ptr -= rhs_cols;
                lhs_ptr += lhs_cols_offset;

                res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows - 1], dst_shifts[rhs_rows - 1]);
                res00 += dst_offset;
                res00 = MAX(res00, activation_min);
                res00 = MIN(res00, activation_max);

                dst_ptr[0] = (int8_t)res00;
                dst_ptr += rhs_rows;
            }
        }

        return RISCV_CMSIS_NN_SUCCESS;
    }
    else
    {
        /* ODD rhs_cols SMAQA path. Rows alternate between low-nibble-start (LNS,
         * even-indexed rows: 0, 2, 4, ...) and high-nibble-start (HNS,
         * odd-indexed rows: 1, 3, 5, ...). A (row N, row N+1) pair shares a
         * boundary byte where row N's last nibble is in low and row N+1's first
         * nibble is in high.
         *
         * Byte offset: row (2k) starts at byte   2k*(rhs_cols/2 + 0.5) = k*rhs_cols (byte)
         *              row (2k+1) starts at byte k*rhs_cols + (rhs_cols >> 1) (HNS)
         * Stride from row 2k to row 2k+2 = rhs_cols bytes.
         *
         * read_s4x4_to_s8x4_packed_hi_start() unpacks HNS rows (3-byte reads,
         * advance by 2 bytes per 4-weight chunk — same rhythm as LNS helper).
         * Tail per row ∈ {1, 3} cols; handled scalar. */
        const int32_t lhs_cols_off1 = lhs_cols_offset - 4;
        const int32_t hns_byte_offset = rhs_cols >> 1;
        const int32_t pair_byte_stride = rhs_cols;
        const int32_t col_loop_cnt = rhs_cols >> 2;
        const int32_t col_tail = rhs_cols & 3;  /* 1 or 3 */
        const int32_t ones = 0x01010101;

        for (int32_t rhs_rows_idx = 0; rhs_rows_idx <= (rhs_rows - 2); rhs_rows_idx += 2)
        {
            /* Precompute per-rhs-row sums. */
            int32_t rhs_0_sum = 0;
            int32_t rhs_1_sum = 0;
            {
                const int8_t *p0 = packed_rhs;                    /* LNS */
                const int8_t *p1 = packed_rhs + hns_byte_offset;  /* HNS */
                for (int32_t j = col_loop_cnt; j != 0; j--)
                {
                    int32_t r0 = read_s4x4_to_s8x4_packed(p0);
                    int32_t r1 = read_s4x4_to_s8x4_packed_hi_start(p1);
                    rhs_0_sum = SMAQA(rhs_0_sum, r0, ones);
                    rhs_1_sum = SMAQA(rhs_1_sum, r1, ones);
                    p0 += 2;
                    p1 += 2;
                }
                if (col_tail == 1)
                {
                    rhs_0_sum += (int8_t)(p0[0] << 4) >> 4;  /* LNS: byte 0 low */
                    rhs_1_sum += p1[0] >> 4;                  /* HNS: byte 0 high */
                }
                else  /* col_tail == 3 */
                {
                    rhs_0_sum += ((int8_t)(p0[0] << 4) >> 4) + (p0[0] >> 4)
                               + ((int8_t)(p0[1] << 4) >> 4);
                    rhs_1_sum += (p1[0] >> 4)
                               + ((int8_t)(p1[1] << 4) >> 4)
                               + (p1[1] >> 4);
                }
            }

            int32_t lhs_offset_contribution0 = lhs_offset * rhs_0_sum;
            int32_t lhs_offset_contribution1 = lhs_offset * rhs_1_sum;
            if (bias)
            {
                lhs_offset_contribution0 += bias[rhs_rows_idx];
                lhs_offset_contribution1 += bias[rhs_rows_idx + 1];
            }

            const int8_t *lhs_ptr = &lhs[0];
            int8_t *dst_ptr = &dst[0];

            int32_t lhs_rows_idx = lhs_rows >> 1;
            while (lhs_rows_idx)
            {
                const int8_t *rhs_ptr_0 = packed_rhs;
                const int8_t *rhs_ptr_1 = packed_rhs + hns_byte_offset;

                int32_t res00 = lhs_offset_contribution0;
                int32_t res01 = lhs_offset_contribution1;
                int32_t res10 = lhs_offset_contribution0;
                int32_t res11 = lhs_offset_contribution1;

                for (int32_t j = col_loop_cnt; j != 0; j--)
                {
                    int32_t rhs_0_4 = read_s4x4_to_s8x4_packed(rhs_ptr_0);
                    int32_t rhs_1_4 = read_s4x4_to_s8x4_packed_hi_start(rhs_ptr_1);
                    rhs_ptr_0 += 2;
                    rhs_ptr_1 += 2;

                    int32_t lhs_0_4 = riscv_nn_read_s8x4_ia((const int8_t **)&lhs_ptr);
                    int32_t lhs_1_4 = riscv_nn_read_s8x4((const int8_t *)&lhs_ptr[lhs_cols_off1]);

                    res00 = SMAQA(res00, lhs_0_4, rhs_0_4);
                    res01 = SMAQA(res01, lhs_0_4, rhs_1_4);
                    res10 = SMAQA(res10, lhs_1_4, rhs_0_4);
                    res11 = SMAQA(res11, lhs_1_4, rhs_1_4);
                }

                /* Scalar tail: col_tail weights per row */
                if (col_tail == 1)
                {
                    int32_t r0 = (int8_t)(rhs_ptr_0[0] << 4) >> 4;
                    int32_t r1 = rhs_ptr_1[0] >> 4;
                    int32_t l0 = (int8_t)lhs_ptr[0];
                    int32_t l1 = (int8_t)lhs_ptr[lhs_cols_offset];
                    res00 += l0 * r0;
                    res01 += l0 * r1;
                    res10 += l1 * r0;
                    res11 += l1 * r1;
                    lhs_ptr += 1;
                }
                else  /* col_tail == 3 */
                {
                    int32_t r0_a = (int8_t)(rhs_ptr_0[0] << 4) >> 4;
                    int32_t r0_b = rhs_ptr_0[0] >> 4;
                    int32_t r0_c = (int8_t)(rhs_ptr_0[1] << 4) >> 4;
                    int32_t r1_a = rhs_ptr_1[0] >> 4;
                    int32_t r1_b = (int8_t)(rhs_ptr_1[1] << 4) >> 4;
                    int32_t r1_c = rhs_ptr_1[1] >> 4;

                    int32_t l0_a = (int8_t)lhs_ptr[0];
                    int32_t l0_b = (int8_t)lhs_ptr[1];
                    int32_t l0_c = (int8_t)lhs_ptr[2];
                    int32_t l1_a = (int8_t)lhs_ptr[lhs_cols_offset];
                    int32_t l1_b = (int8_t)lhs_ptr[lhs_cols_offset + 1];
                    int32_t l1_c = (int8_t)lhs_ptr[lhs_cols_offset + 2];

                    res00 += l0_a * r0_a + l0_b * r0_b + l0_c * r0_c;
                    res01 += l0_a * r1_a + l0_b * r1_b + l0_c * r1_c;
                    res10 += l1_a * r0_a + l1_b * r0_b + l1_c * r0_c;
                    res11 += l1_a * r1_a + l1_b * r1_b + l1_c * r1_c;
                    lhs_ptr += 3;
                }

                res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
                res01 = riscv_nn_requantize(res01, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);
                res10 = riscv_nn_requantize(res10, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
                res11 = riscv_nn_requantize(res11, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);

                res00 += dst_offset;
                res01 += dst_offset;
                res10 += dst_offset;
                res11 += dst_offset;

                res00 = MAX(res00, activation_min);
                res00 = MIN(res00, activation_max);
                res01 = MAX(res01, activation_min);
                res01 = MIN(res01, activation_max);
                res10 = MAX(res10, activation_min);
                res10 = MIN(res10, activation_max);
                res11 = MAX(res11, activation_min);
                res11 = MIN(res11, activation_max);

                dst_ptr[0] = (int8_t)res00;
                dst_ptr[1] = (int8_t)res01;
                dst_ptr += rhs_rows;
                dst_ptr[0] = (int8_t)res10;
                dst_ptr[1] = (int8_t)res11;
                dst_ptr += rhs_rows;

                lhs_ptr -= rhs_cols;
                lhs_ptr += 2 * lhs_cols_offset;

                lhs_rows_idx--;
            }

            /* Left-over single lhs row */
            if (lhs_rows & 1)
            {
                const int8_t *rhs_ptr_0 = packed_rhs;
                const int8_t *rhs_ptr_1 = packed_rhs + hns_byte_offset;
                int32_t res00 = lhs_offset_contribution0;
                int32_t res01 = lhs_offset_contribution1;

                for (int32_t j = col_loop_cnt; j != 0; j--)
                {
                    int32_t rhs_0_4 = read_s4x4_to_s8x4_packed(rhs_ptr_0);
                    int32_t rhs_1_4 = read_s4x4_to_s8x4_packed_hi_start(rhs_ptr_1);
                    rhs_ptr_0 += 2;
                    rhs_ptr_1 += 2;

                    int32_t lhs_4 = riscv_nn_read_s8x4_ia((const int8_t **)&lhs_ptr);

                    res00 = SMAQA(res00, lhs_4, rhs_0_4);
                    res01 = SMAQA(res01, lhs_4, rhs_1_4);
                }

                if (col_tail == 1)
                {
                    int32_t r0 = (int8_t)(rhs_ptr_0[0] << 4) >> 4;
                    int32_t r1 = rhs_ptr_1[0] >> 4;
                    int32_t l0 = (int8_t)lhs_ptr[0];
                    res00 += l0 * r0;
                    res01 += l0 * r1;
                }
                else
                {
                    int32_t r0_a = (int8_t)(rhs_ptr_0[0] << 4) >> 4;
                    int32_t r0_b = rhs_ptr_0[0] >> 4;
                    int32_t r0_c = (int8_t)(rhs_ptr_0[1] << 4) >> 4;
                    int32_t r1_a = rhs_ptr_1[0] >> 4;
                    int32_t r1_b = (int8_t)(rhs_ptr_1[1] << 4) >> 4;
                    int32_t r1_c = rhs_ptr_1[1] >> 4;

                    int32_t l0 = (int8_t)lhs_ptr[0];
                    int32_t l1 = (int8_t)lhs_ptr[1];
                    int32_t l2 = (int8_t)lhs_ptr[2];

                    res00 += l0 * r0_a + l1 * r0_b + l2 * r0_c;
                    res01 += l0 * r1_a + l1 * r1_b + l2 * r1_c;
                }

                res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
                res01 = riscv_nn_requantize(res01, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);

                res00 += dst_offset;
                res01 += dst_offset;

                res00 = MAX(res00, activation_min);
                res00 = MIN(res00, activation_max);
                res01 = MAX(res01, activation_min);
                res01 = MIN(res01, activation_max);

                dst_ptr[0] = (int8_t)res00;
                dst_ptr[1] = (int8_t)res01;
            }

            packed_rhs += pair_byte_stride;
            dst += 2;
        }

        /* Left-over single rhs row — always LNS (rhs_rows-1 is even when rhs_rows is odd). */
        if (rhs_rows & 1)
        {
            const int8_t *lhs_ptr = &lhs[0];
            int8_t *dst_ptr = &dst[0];

            int32_t rhs_sum = 0;
            {
                const int8_t *p = packed_rhs;
                for (int32_t j = col_loop_cnt; j != 0; j--)
                {
                    int32_t r = read_s4x4_to_s8x4_packed(p);
                    rhs_sum = SMAQA(rhs_sum, r, ones);
                    p += 2;
                }
                if (col_tail == 1)
                {
                    rhs_sum += (int8_t)(p[0] << 4) >> 4;
                }
                else
                {
                    rhs_sum += ((int8_t)(p[0] << 4) >> 4) + (p[0] >> 4)
                             + ((int8_t)(p[1] << 4) >> 4);
                }
            }
            int32_t lhs_offset_contribution = lhs_offset * rhs_sum;
            if (bias)
            {
                lhs_offset_contribution += bias[rhs_rows - 1];
            }

            for (int32_t lhs_rows_idx = 0; lhs_rows_idx < lhs_rows; ++lhs_rows_idx)
            {
                const int8_t *rhs_ptr = packed_rhs;
                int32_t res00 = lhs_offset_contribution;

                for (int32_t j = col_loop_cnt; j != 0; j--)
                {
                    int32_t r = read_s4x4_to_s8x4_packed(rhs_ptr);
                    rhs_ptr += 2;
                    int32_t lhs_4 = riscv_nn_read_s8x4_ia((const int8_t **)&lhs_ptr);
                    res00 = SMAQA(res00, lhs_4, r);
                }

                if (col_tail == 1)
                {
                    int32_t r = (int8_t)(rhs_ptr[0] << 4) >> 4;
                    int32_t l = (int8_t)lhs_ptr[0];
                    res00 += l * r;
                    lhs_ptr += 1;
                }
                else
                {
                    int32_t r_a = (int8_t)(rhs_ptr[0] << 4) >> 4;
                    int32_t r_b = rhs_ptr[0] >> 4;
                    int32_t r_c = (int8_t)(rhs_ptr[1] << 4) >> 4;
                    int32_t l0 = (int8_t)lhs_ptr[0];
                    int32_t l1 = (int8_t)lhs_ptr[1];
                    int32_t l2 = (int8_t)lhs_ptr[2];
                    res00 += l0 * r_a + l1 * r_b + l2 * r_c;
                    lhs_ptr += 3;
                }

                lhs_ptr -= rhs_cols;
                lhs_ptr += lhs_cols_offset;

                res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows - 1], dst_shifts[rhs_rows - 1]);
                res00 += dst_offset;
                res00 = MAX(res00, activation_min);
                res00 = MIN(res00, activation_max);

                dst_ptr[0] = (int8_t)res00;
                dst_ptr += rhs_rows;
            }
        }

        return RISCV_CMSIS_NN_SUCCESS;
    }
    /* Unreachable — both branches above return. Kept for structural clarity. */
#endif

    /* Scalar path — handles arbitrary rhs_cols (even or odd).
     * Used for non-DSP builds and for DSP build with odd rhs_cols. */
    const int32_t rhs_cols_int4 = rhs_cols >> 1;

    for (int32_t rhs_rows_idx = 0; rhs_rows_idx <= (rhs_rows - 4); rhs_rows_idx += 4)
    {
        const int8_t *lhs_ptr = &lhs[0];
        int8_t *dst_ptr = &dst[0];

        for (int32_t lhs_rows_idx = (lhs_rows >> 1); lhs_rows_idx > 0; --lhs_rows_idx)
        {
            // To avoid the issue of packed values leaking into the next rhs row
            // we instead evaluate the rhs rows in pairs like so:
            // rhs[0] and rhs[2], rhs[1] and rhs[3]

            // Start processing rhs_row[0] and rhs_row[2]
            const int8_t *packed_rhs_ptr = &packed_rhs[0];

            int32_t res00 = 0;
            int32_t res01 = 0;
            int32_t res10 = 0;
            int32_t res11 = 0;

            int32_t spillover00 = 0;
            int32_t spillover01 = 0;
            int32_t spillover10 = 0;
            int32_t spillover11 = 0;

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
            if (rhs_cols % 2)
            {
                int8_t rhs_low0 = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;
                int8_t rhs_high0 = packed_rhs_ptr[0] >> 4;
                int8_t rhs_low1 = (int8_t)(packed_rhs_ptr[rhs_cols] << 4) >> 4;
                int8_t rhs_high1 = packed_rhs_ptr[rhs_cols] >> 4;

                int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
                int32_t lhs_high = (int8_t)lhs_ptr[lhs_cols_offset] + lhs_offset;

                res00 += lhs_low * rhs_low0;
                res01 += lhs_low * rhs_low1;

                res10 += lhs_high * rhs_low0;
                res11 += lhs_high * rhs_low1;

                lhs_ptr -= rhs_cols - 1;

                lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
                lhs_high = (int8_t)lhs_ptr[lhs_cols_offset] + lhs_offset;

                spillover00 += lhs_low * rhs_high0;
                spillover01 += lhs_low * rhs_high1;

                spillover10 += lhs_high * rhs_high0;
                spillover11 += lhs_high * rhs_high1;

                ++packed_rhs_ptr;
                ++lhs_ptr;
            }
            else
            {
                lhs_ptr -= rhs_cols;
            }

            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
            res01 = riscv_nn_requantize(res01, dst_multipliers[rhs_rows_idx + 2], dst_shifts[rhs_rows_idx + 2]);
            res10 = riscv_nn_requantize(res10, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
            res11 = riscv_nn_requantize(res11, dst_multipliers[rhs_rows_idx + 2], dst_shifts[rhs_rows_idx + 2]);

            // Add offset
            res00 += dst_offset;
            res01 += dst_offset;
            res10 += dst_offset;
            res11 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);
            res01 = MAX(res01, activation_min);
            res01 = MIN(res01, activation_max);
            res10 = MAX(res10, activation_min);
            res10 = MIN(res10, activation_max);
            res11 = MAX(res11, activation_min);
            res11 = MIN(res11, activation_max);

            dst_ptr[0] = (int8_t)res00;
            dst_ptr[2] = (int8_t)res01;
            dst_ptr += rhs_rows;
            dst_ptr[0] = (int8_t)res10;
            dst_ptr[2] = (int8_t)res11;
            dst_ptr -= rhs_rows;

            // Start processing rhs_row[1] and rhs_row[3]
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

            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);
            res01 = riscv_nn_requantize(res01, dst_multipliers[rhs_rows_idx + 3], dst_shifts[rhs_rows_idx + 3]);
            res10 = riscv_nn_requantize(res10, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);
            res11 = riscv_nn_requantize(res11, dst_multipliers[rhs_rows_idx + 3], dst_shifts[rhs_rows_idx + 3]);

            // Add offset
            res00 += dst_offset;
            res01 += dst_offset;
            res10 += dst_offset;
            res11 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);
            res01 = MAX(res01, activation_min);
            res01 = MIN(res01, activation_max);
            res10 = MAX(res10, activation_min);
            res10 = MIN(res10, activation_max);
            res11 = MAX(res11, activation_min);
            res11 = MIN(res11, activation_max);

            dst_ptr[1] = (int8_t)res00;
            dst_ptr[3] = (int8_t)res01;
            dst_ptr += rhs_rows;
            dst_ptr[1] = (int8_t)res10;
            dst_ptr[3] = (int8_t)res11;
            dst_ptr += rhs_rows;

            lhs_ptr -= rhs_cols;
            lhs_ptr += 2 * lhs_cols_offset;
        }

        // Left-over row
        if (lhs_rows % 2)
        {
            const int8_t *packed_rhs_ptr = &packed_rhs[0];

            int32_t res00 = 0;
            int32_t res01 = 0;

            int32_t spillover00 = 0;
            int32_t spillover01 = 0;

            if (bias)
            {
                res00 += bias[rhs_rows_idx];
                res01 += bias[rhs_rows_idx + 2];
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

                ++packed_rhs_ptr;
                lhs_ptr += 2;
            }
            if (rhs_cols % 2)
            {
                int8_t rhs_low0 = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;
                int8_t rhs_high0 = packed_rhs_ptr[0] >> 4;
                int8_t rhs_low1 = (int8_t)(packed_rhs_ptr[rhs_cols] << 4) >> 4;
                int8_t rhs_high1 = packed_rhs_ptr[rhs_cols] >> 4;

                int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
                lhs_ptr -= rhs_cols - 1;
                int32_t lhs_high = (int8_t)lhs_ptr[0] + lhs_offset;

                res00 += lhs_low * rhs_low0;
                res01 += lhs_low * rhs_low1;
                spillover00 = lhs_high * rhs_high0;
                spillover01 = lhs_high * rhs_high1;

                ++packed_rhs_ptr;
                ++lhs_ptr;
            }
            else
            {
                lhs_ptr -= rhs_cols;
            }

            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows_idx], dst_shifts[rhs_rows_idx]);
            res01 = riscv_nn_requantize(res01, dst_multipliers[rhs_rows_idx + 2], dst_shifts[rhs_rows_idx + 2]);

            // Add offset
            res00 += dst_offset;
            res01 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);
            res01 = MAX(res01, activation_min);
            res01 = MIN(res01, activation_max);

            dst_ptr[0] = (int8_t)res00;
            dst_ptr[2] = (int8_t)res01;

            res00 = spillover00;
            res01 = spillover01;

            if (bias)
            {
                res00 += bias[rhs_rows_idx + 1];
                res01 += bias[rhs_rows_idx + 3];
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

                ++packed_rhs_ptr;
                lhs_ptr += 2;
            }

            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multipliers[rhs_rows_idx + 1], dst_shifts[rhs_rows_idx + 1]);
            res01 = riscv_nn_requantize(res01, dst_multipliers[rhs_rows_idx + 3], dst_shifts[rhs_rows_idx + 3]);

            // Add offset
            res00 += dst_offset;
            res01 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);
            res01 = MAX(res01, activation_min);
            res01 = MIN(res01, activation_max);

            dst_ptr[1] = (int8_t)res00;
            dst_ptr[3] = (int8_t)res01;
        }

        packed_rhs += 2 * rhs_cols;
        dst += 4;
    }

    int32_t spillover00 = 0;
    const int32_t rhs_rows_finished = rhs_rows - (rhs_rows % 4);
    // Left over rhs rows will be in the range 0 -> 3
    for (int rhs_rows_idx = 0; rhs_rows_idx < rhs_rows % 4; ++rhs_rows_idx)
    {
        const int8_t *lhs_ptr = &lhs[0];
        int8_t *dst_ptr = &dst[0];

        for (int32_t lhs_rows_idx = (lhs_rows >> 1); lhs_rows_idx > 0; --lhs_rows_idx)
        {
            const int8_t *packed_rhs_ptr = &packed_rhs[0];
            int32_t res00 = 0;
            int32_t res10 = 0;
            if (bias)
            {
                res00 = bias[rhs_rows_finished + rhs_rows_idx];
                res10 = bias[rhs_rows_finished + rhs_rows_idx];
            }
            // Since there can only be 3 rhs rows here we only need treat rhs_row_idx[1]
            // differently by dealing with the leftover column from rhs_row_idx[0]
            if (rhs_cols % 2 && rhs_rows_idx == 1)
            {
                int32_t lhs_low = lhs_ptr[0] + lhs_offset;
                res00 += lhs_low * spillover00;

                lhs_low = lhs_ptr[lhs_cols_offset] + lhs_offset;
                res10 += lhs_low * spillover00;

                ++lhs_ptr;
            }
            for (int32_t rhs_cols_idx = rhs_cols_int4; rhs_cols_idx != 0; --rhs_cols_idx)
            {
                int8_t rhs_low = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;
                int8_t rhs_high = packed_rhs_ptr[0] >> 4;

                int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
                int32_t lhs_high = (int8_t)lhs_ptr[1] + lhs_offset;

                res00 += lhs_low * rhs_low;
                res00 += lhs_high * rhs_high;

                lhs_low = (int8_t)lhs_ptr[lhs_cols_offset] + lhs_offset;
                lhs_high = (int8_t)lhs_ptr[lhs_cols_offset + 1] + lhs_offset;

                res10 += lhs_low * rhs_low;
                res10 += lhs_high * rhs_high;

                ++packed_rhs_ptr;
                lhs_ptr += 2;
            }
            if (rhs_cols % 2 && !(rhs_rows_idx % 2))
            {
                int8_t rhs_low = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;

                int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;

                res00 += lhs_low * rhs_low;

                lhs_low = (int8_t)lhs_ptr[lhs_cols_offset] + lhs_offset;

                res10 += lhs_low * rhs_low;

                ++lhs_ptr;
            }

            lhs_ptr -= rhs_cols;
            lhs_ptr += 2 * lhs_cols_offset;

            // Quantize down
            res00 = riscv_nn_requantize(
                res00, dst_multipliers[rhs_rows_finished + rhs_rows_idx], dst_shifts[rhs_rows_finished + rhs_rows_idx]);
            res10 = riscv_nn_requantize(
                res10, dst_multipliers[rhs_rows_finished + rhs_rows_idx], dst_shifts[rhs_rows_finished + rhs_rows_idx]);

            // Add offset
            res00 += dst_offset;
            res10 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);
            res10 = MAX(res10, activation_min);
            res10 = MIN(res10, activation_max);

            dst_ptr[0] = (int8_t)res00;
            dst_ptr += rhs_rows;
            dst_ptr[0] = (int8_t)res10;
            dst_ptr += rhs_rows;
        }
        if (lhs_rows % 2)
        {
            const int8_t *packed_rhs_ptr = &packed_rhs[0];
            int32_t res00 = 0;
            if (bias)
            {
                res00 = bias[rhs_rows_finished + rhs_rows_idx];
            }
            // Since there can only be 3 rhs rows here we only need treat rhs_row_idx[1]
            // differently by dealing with the leftover column from rhs_row_idx[0]
            if (rhs_cols % 2 && rhs_rows_idx == 1)
            {
                int32_t lhs_low = lhs_ptr[0] + lhs_offset;
                res00 += lhs_low * spillover00;

                ++lhs_ptr;
            }
            for (int32_t rhs_cols_idx = rhs_cols_int4; rhs_cols_idx != 0; --rhs_cols_idx)
            {
                int8_t rhs_low = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;
                int8_t rhs_high = packed_rhs_ptr[0] >> 4;

                int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
                int32_t lhs_high = (int8_t)lhs_ptr[1] + lhs_offset;

                res00 += lhs_low * rhs_low;
                res00 += lhs_high * rhs_high;

                ++packed_rhs_ptr;
                lhs_ptr += 2;
            }
            if (rhs_cols % 2 && (rhs_rows_idx != 1))
            {
                int8_t rhs_low = (int8_t)(packed_rhs_ptr[0] << 4) >> 4;

                int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
                res00 += lhs_low * rhs_low;

                ++lhs_ptr;
            }

            // Quantize down
            res00 = riscv_nn_requantize(
                res00, dst_multipliers[rhs_rows_finished + rhs_rows_idx], dst_shifts[rhs_rows_finished + rhs_rows_idx]);

            // Add offset
            res00 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);

            dst_ptr[0] = (int8_t)res00;
        }
        if (rhs_cols % 2 && !(rhs_rows_idx % 2))
        {
            spillover00 = packed_rhs[rhs_cols_int4] >> 4;
            packed_rhs += rhs_cols_int4 + (rhs_cols & 0x1);
        }
        else
        {
            spillover00 = 0;
            packed_rhs += rhs_cols_int4;
        }

        ++dst;
    }

    return RISCV_CMSIS_NN_SUCCESS;
}

/**
 * @} end of Doxygen group
 */
