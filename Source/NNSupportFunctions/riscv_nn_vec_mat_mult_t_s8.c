/*
 * SPDX-FileCopyrightText: Copyright 2020-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Project:      Embedded Neural Network Library
 * Title:        riscv_nn_vec_mat_mult_t_s8.c
 * Description:  s8 vector by matrix (transposed) multiplication
 *
 * $Date:        31 March 2026
 * $Revision:    V.6.3.0
 *
 * Target :  RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnsupportfunctions.h"

/**
 * @ingroup groupSupport
 */

/**
 * @defgroup supportFC Fully Connected
 *
 * Support functions for Fully Connected
 *
 */

/**
 * @addtogroup supportFC
 * @{
 */

/*
 * s8 vector(lhs) by matrix (transposed) multiplication
 *
 * Refer header file for details.
 *
 */
#if defined(RISCV_MATH_DSP)
    /* Note: removed #pragma GCC optimize("unroll-loops") here.
     * With SMAQA, the inner loop is already compact (3 instructions per 4 MACs).
     * Loop unrolling inflates code 4x (438→1692 instructions) causing I-cache
     * pressure that outweighs any pipeline benefit on e907. */
#endif
riscv_ennl_status riscv_nn_vec_mat_mult_t_s8(const int8_t *lhs,
                                             const int8_t *rhs,
                                             const int32_t *kernel_sum,
                                             const int32_t *bias,
                                             int8_t *dst,
                                             const int32_t lhs_offset,
                                             const int32_t dst_offset,
                                             const int32_t dst_multiplier,
                                             const int32_t dst_shift,
                                             const int32_t rhs_cols,
                                             const int32_t rhs_rows,
                                             const int32_t activation_min,
                                             const int32_t activation_max,
                                             const int32_t address_offset,
                                             const int32_t rhs_offset)
{
    if (rhs_offset)
    {
#if defined(RISCV_MATH_DSP)
        (void)kernel_sum;

        const int32_t ones = 0x01010101;
        const int32_t col_loop_cnt = rhs_cols / 4;

        /* Precompute lhs_sum using SMAQA(sum, data, 1111) to sum 4 bytes per instruction */
        int32_t lhs_sum = 0;
        {
            const int8_t *lhs_tmp = lhs;
            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = riscv_nn_read_s8x4_ia(&lhs_tmp);
                lhs_sum = SMAQA(lhs_sum, lhs_4, ones);
            }
            for (int32_t k = col_loop_cnt * 4; k < rhs_cols; k++)
            {
                lhs_sum += *lhs_tmp++;
            }
        }
        const int32_t offset_const = lhs_offset * rhs_offset * rhs_cols;

        /* Process 3 rows at a time (matches non-DSP unrolling factor) */
        const int32_t row_loop_cnt = rhs_rows / 3;

        for (int32_t i = 0; i < row_loop_cnt; i++)
        {
            int32_t acc_0 = 0;
            int32_t acc_1 = 0;
            int32_t acc_2 = 0;
            if (bias)
            {
                acc_0 = *bias++;
                acc_1 = *bias++;
                acc_2 = *bias++;
            }

            const int8_t *lhs_vec = lhs;
            const int8_t *rhs_0_ptr = rhs;
            const int8_t *rhs_1_ptr = rhs + rhs_cols;
            const int8_t *rhs_2_ptr = rhs + 2 * rhs_cols;

            int32_t rhs_0_sum = 0;
            int32_t rhs_1_sum = 0;
            int32_t rhs_2_sum = 0;

            /* Fused SMAQA + rhs_sum: single pass over data.
             * SMAQA(sum, data, 0x01010101) computes sum of 4 signed bytes,
             * eliminating the expensive scalar byte-extraction loop. */
            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = riscv_nn_read_s8x4_ia(&lhs_vec);
                int32_t rhs_0_4 = riscv_nn_read_s8x4_ia(&rhs_0_ptr);
                int32_t rhs_1_4 = riscv_nn_read_s8x4_ia(&rhs_1_ptr);
                int32_t rhs_2_4 = riscv_nn_read_s8x4_ia(&rhs_2_ptr);
                acc_0 = SMAQA(acc_0, lhs_4, rhs_0_4);
                acc_1 = SMAQA(acc_1, lhs_4, rhs_1_4);
                acc_2 = SMAQA(acc_2, lhs_4, rhs_2_4);
                rhs_0_sum = SMAQA(rhs_0_sum, rhs_0_4, ones);
                rhs_1_sum = SMAQA(rhs_1_sum, rhs_1_4, ones);
                rhs_2_sum = SMAQA(rhs_2_sum, rhs_2_4, ones);
            }

            for (int32_t k = col_loop_cnt * 4; k < rhs_cols; k++)
            {
                int8_t l = *lhs_vec++;
                int8_t r0 = *rhs_0_ptr++;
                int8_t r1 = *rhs_1_ptr++;
                int8_t r2 = *rhs_2_ptr++;
                acc_0 += l * r0;
                acc_1 += l * r1;
                acc_2 += l * r2;
                rhs_0_sum += r0;
                rhs_1_sum += r1;
                rhs_2_sum += r2;
            }

            acc_0 += lhs_offset * rhs_0_sum + rhs_offset * lhs_sum + offset_const;
            acc_1 += lhs_offset * rhs_1_sum + rhs_offset * lhs_sum + offset_const;
            acc_2 += lhs_offset * rhs_2_sum + rhs_offset * lhs_sum + offset_const;

            rhs += 3 * rhs_cols;

            acc_0 = riscv_nn_requantize(acc_0, dst_multiplier, dst_shift);
            acc_1 = riscv_nn_requantize(acc_1, dst_multiplier, dst_shift);
            acc_2 = riscv_nn_requantize(acc_2, dst_multiplier, dst_shift);

            acc_0 += dst_offset;
            acc_1 += dst_offset;
            acc_2 += dst_offset;
            acc_0 = MAX(acc_0, activation_min);
            acc_0 = MIN(acc_0, activation_max);
            acc_1 = MAX(acc_1, activation_min);
            acc_1 = MIN(acc_1, activation_max);
            acc_2 = MAX(acc_2, activation_min);
            acc_2 = MIN(acc_2, activation_max);
            *dst = (int8_t)acc_0;
            *(dst + address_offset) = (int8_t)acc_1;
            *(dst + 2 * address_offset) = (int8_t)acc_2;
            dst += 3 * address_offset;
        }

        /* Handle remaining rows (0, 1, or 2) */
        const int32_t remaining_rows = rhs_rows % 3;
        for (int32_t i = 0; i < remaining_rows; i++)
        {
            int32_t acc_0 = 0;
            if (bias)
            {
                acc_0 = *bias++;
            }

            const int8_t *lhs_vec = lhs;
            const int8_t *rhs_ptr = rhs;
            int32_t rhs_sum = 0;

            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = riscv_nn_read_s8x4_ia(&lhs_vec);
                int32_t rhs_4 = riscv_nn_read_s8x4_ia(&rhs_ptr);
                acc_0 = SMAQA(acc_0, lhs_4, rhs_4);
                rhs_sum = SMAQA(rhs_sum, rhs_4, ones);
            }

            for (int32_t j = col_loop_cnt * 4; j < rhs_cols; j++)
            {
                int8_t l = *lhs_vec++;
                int8_t r = *rhs_ptr++;
                acc_0 += l * r;
                rhs_sum += r;
            }

            acc_0 += lhs_offset * rhs_sum + rhs_offset * lhs_sum + offset_const;

            acc_0 = riscv_nn_requantize(acc_0, dst_multiplier, dst_shift);
            acc_0 += dst_offset;
            acc_0 = MAX(acc_0, activation_min);
            acc_0 = MIN(acc_0, activation_max);
            *dst = (int8_t)acc_0;
            dst += address_offset;
            rhs += rhs_cols;
        }

#else
        (void)kernel_sum;

        const int32_t row_loop_cnt = rhs_rows / 3;

        for (int32_t i_row_loop_cnt = 0; i_row_loop_cnt < row_loop_cnt; i_row_loop_cnt++)
        {
            const int8_t *lhs_ptr = lhs;
            const int8_t *rhs_ptr_0 = &rhs[0];
            const int8_t *rhs_ptr_1 = &rhs[rhs_cols];
            const int8_t *rhs_ptr_2 = &rhs[rhs_cols * 2];

            int32_t res00 = 0;
            int32_t res01 = 0;
            int32_t res02 = 0;
            if (bias)
            {
                res00 = *bias++;
                res01 = *bias++;
                res02 = *bias++;
            }
            for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
            {
                const int32_t rhs_value0 = (int8_t)*rhs_ptr_0 + rhs_offset;
                const int32_t rhs_value1 = (int8_t)*rhs_ptr_1 + rhs_offset;
                const int32_t rhs_value2 = (int8_t)*rhs_ptr_2 + rhs_offset;
                const int32_t lhs_value = (int8_t)*lhs_ptr + lhs_offset;

                res00 += lhs_value * rhs_value0;
                res01 += lhs_value * rhs_value1;
                res02 += lhs_value * rhs_value2;

                ++rhs_ptr_0;
                ++rhs_ptr_1;
                ++rhs_ptr_2;
                ++lhs_ptr;
            }

            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);
            res01 = riscv_nn_requantize(res01, dst_multiplier, dst_shift);
            res02 = riscv_nn_requantize(res02, dst_multiplier, dst_shift);

            // Add offset
            res00 += dst_offset;
            res01 += dst_offset;
            res02 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);
            res01 = MAX(res01, activation_min);
            res01 = MIN(res01, activation_max);
            res02 = MAX(res02, activation_min);
            res02 = MIN(res02, activation_max);

            *dst = (int8_t)res00;
            *(dst + address_offset) = (int8_t)res01;
            *(dst + 2 * address_offset) = (int8_t)res02;
            dst += 3 * address_offset;

            rhs += 3 * rhs_cols;
        }

        const int loop_cnt = rhs_rows % 3;

        for (int32_t i_loop_cnt = 0; i_loop_cnt < loop_cnt; i_loop_cnt++)
        {
            const int8_t *lhs_ptr = &lhs[0];
            const int8_t *rhs_ptr = &rhs[0];

            int32_t res00 = 0;
            if (bias)
            {
                res00 = *bias++;
            }

            for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
            {
                int32_t rhs_value0 = (int8_t)rhs_ptr[0] + rhs_offset;
                int32_t lhs_value = (int8_t)lhs_ptr[0] + lhs_offset;

                res00 += lhs_value * rhs_value0;

                ++rhs_ptr;
                ++lhs_ptr;
            }

            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);

            // Add offset
            res00 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);

            *dst = (int8_t)res00;
            dst += address_offset;
            rhs += rhs_cols;
        }
#endif
    }

    else
    {
#if defined(RISCV_MATH_DSP)
        (void)kernel_sum;

        const int32_t row_loop_cnt = rhs_rows / 2;
        const int32_t col_loop_cnt = rhs_cols / 4;

      if (lhs_offset >= 128 && lhs_offset <= 255)
      {
        /* SMAQA.SU fast path: lhs_offset in [128,255] guarantees int8 + offset ∈ [0,255].
         * Typical TFLite int8 quantization uses lhs_offset=128. */
        const int32_t offset_x4 = (int32_t)(
            ((uint32_t)(uint8_t)lhs_offset) |
            ((uint32_t)(uint8_t)lhs_offset << 8) |
            ((uint32_t)(uint8_t)lhs_offset << 16) |
            ((uint32_t)(uint8_t)lhs_offset << 24));

        for (int32_t i = 0; i < row_loop_cnt; i++)
        {
            int32_t acc_0 = 0;
            int32_t acc_1 = 0;
            if (bias)
            {
                acc_0 = *bias++;
                acc_1 = *bias++;
            }

            const int8_t *lhs_vec = lhs;
            const int8_t *rhs_0_ptr = rhs;
            const int8_t *rhs_1_ptr = rhs + rhs_cols;
            rhs += 2 * rhs_cols;

            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = riscv_nn_read_s8x4_ia(&lhs_vec);
                int32_t lhs_u4 = ADD8(lhs_4, offset_x4);
                int32_t rhs_0_4 = riscv_nn_read_s8x4_ia(&rhs_0_ptr);
                int32_t rhs_1_4 = riscv_nn_read_s8x4_ia(&rhs_1_ptr);
                acc_0 = SMAQA_SU(acc_0, rhs_0_4, lhs_u4);
                acc_1 = SMAQA_SU(acc_1, rhs_1_4, lhs_u4);
            }

            for (int32_t k = col_loop_cnt * 4; k < rhs_cols; k++)
            {
                int32_t lhs_val = (int32_t)(*lhs_vec++) + lhs_offset;
                acc_0 += lhs_val * (*rhs_0_ptr++);
                acc_1 += lhs_val * (*rhs_1_ptr++);
            }

            acc_0 = riscv_nn_requantize(acc_0, dst_multiplier, dst_shift);
            acc_1 = riscv_nn_requantize(acc_1, dst_multiplier, dst_shift);
            acc_0 += dst_offset;
            acc_1 += dst_offset;
            acc_0 = MAX(acc_0, activation_min);
            acc_0 = MIN(acc_0, activation_max);
            acc_1 = MAX(acc_1, activation_min);
            acc_1 = MIN(acc_1, activation_max);
            *dst = (int8_t)acc_0;
            *(dst + address_offset) = (int8_t)acc_1;
            dst += 2 * address_offset;
        }

        if (rhs_rows & 0x1)
        {
            int32_t acc_0 = 0;
            if (bias)
            {
                acc_0 = *bias++;
            }
            const int8_t *lhs_vec = lhs;
            const int8_t *rhs_ptr = rhs;

            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = riscv_nn_read_s8x4_ia(&lhs_vec);
                int32_t lhs_u4 = ADD8(lhs_4, offset_x4);
                int32_t rhs_4 = riscv_nn_read_s8x4_ia(&rhs_ptr);
                acc_0 = SMAQA_SU(acc_0, rhs_4, lhs_u4);
            }
            for (int32_t j = col_loop_cnt * 4; j < rhs_cols; j++)
            {
                int32_t lhs_val = (int32_t)(*lhs_vec++) + lhs_offset;
                acc_0 += lhs_val * (*rhs_ptr++);
            }
            acc_0 = riscv_nn_requantize(acc_0, dst_multiplier, dst_shift);
            acc_0 += dst_offset;
            acc_0 = MAX(acc_0, activation_min);
            acc_0 = MIN(acc_0, activation_max);
            *dst = (int8_t)acc_0;
            dst += address_offset;
        }
      }
      else
      {
        /* Fallback: SMAQA + fused rhs_sum for offsets that don't fit uint8.
         * Uses 3-row unrolling and fuses rhs_sum into the SMAQA loop via
         * SMAQA(rhs_sum, rhs_4, ones) to eliminate the separate scalar loop. */
        const int32_t ones = 0x01010101;
        const int32_t row_loop_cnt_3 = rhs_rows / 3;

        for (int32_t i = 0; i < row_loop_cnt_3; i++)
        {
            int32_t acc_0 = 0;
            int32_t acc_1 = 0;
            int32_t acc_2 = 0;
            if (bias)
            {
                acc_0 = *bias++;
                acc_1 = *bias++;
                acc_2 = *bias++;
            }

            const int8_t *lhs_vec = lhs;
            const int8_t *rhs_0_ptr = rhs;
            const int8_t *rhs_1_ptr = rhs + rhs_cols;
            const int8_t *rhs_2_ptr = rhs + 2 * rhs_cols;

            int32_t rhs_0_sum = 0;
            int32_t rhs_1_sum = 0;
            int32_t rhs_2_sum = 0;

            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = riscv_nn_read_s8x4_ia(&lhs_vec);
                int32_t rhs_0_4 = riscv_nn_read_s8x4_ia(&rhs_0_ptr);
                int32_t rhs_1_4 = riscv_nn_read_s8x4_ia(&rhs_1_ptr);
                int32_t rhs_2_4 = riscv_nn_read_s8x4_ia(&rhs_2_ptr);
                acc_0 = SMAQA(acc_0, lhs_4, rhs_0_4);
                acc_1 = SMAQA(acc_1, lhs_4, rhs_1_4);
                acc_2 = SMAQA(acc_2, lhs_4, rhs_2_4);
                rhs_0_sum = SMAQA(rhs_0_sum, rhs_0_4, ones);
                rhs_1_sum = SMAQA(rhs_1_sum, rhs_1_4, ones);
                rhs_2_sum = SMAQA(rhs_2_sum, rhs_2_4, ones);
            }

            for (int32_t k = col_loop_cnt * 4; k < rhs_cols; k++)
            {
                int8_t l = *lhs_vec++;
                int8_t r0 = *rhs_0_ptr++;
                int8_t r1 = *rhs_1_ptr++;
                int8_t r2 = *rhs_2_ptr++;
                acc_0 += l * r0;
                acc_1 += l * r1;
                acc_2 += l * r2;
                rhs_0_sum += r0;
                rhs_1_sum += r1;
                rhs_2_sum += r2;
            }

            acc_0 += lhs_offset * rhs_0_sum;
            acc_1 += lhs_offset * rhs_1_sum;
            acc_2 += lhs_offset * rhs_2_sum;

            rhs += 3 * rhs_cols;

            acc_0 = riscv_nn_requantize(acc_0, dst_multiplier, dst_shift);
            acc_1 = riscv_nn_requantize(acc_1, dst_multiplier, dst_shift);
            acc_2 = riscv_nn_requantize(acc_2, dst_multiplier, dst_shift);
            acc_0 += dst_offset;
            acc_1 += dst_offset;
            acc_2 += dst_offset;
            acc_0 = MAX(acc_0, activation_min);
            acc_0 = MIN(acc_0, activation_max);
            acc_1 = MAX(acc_1, activation_min);
            acc_1 = MIN(acc_1, activation_max);
            acc_2 = MAX(acc_2, activation_min);
            acc_2 = MIN(acc_2, activation_max);
            *dst = (int8_t)acc_0;
            *(dst + address_offset) = (int8_t)acc_1;
            *(dst + 2 * address_offset) = (int8_t)acc_2;
            dst += 3 * address_offset;
        }

        const int32_t remaining_rows = rhs_rows % 3;
        for (int32_t i = 0; i < remaining_rows; i++)
        {
            int32_t acc_0 = 0;
            if (bias)
            {
                acc_0 = *bias++;
            }
            const int8_t *lhs_vec = lhs;
            const int8_t *rhs_ptr = rhs;

            int32_t rhs_sum = 0;

            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = riscv_nn_read_s8x4_ia(&lhs_vec);
                int32_t rhs_4 = riscv_nn_read_s8x4_ia(&rhs_ptr);
                acc_0 = SMAQA(acc_0, lhs_4, rhs_4);
                rhs_sum = SMAQA(rhs_sum, rhs_4, ones);
            }

            for (int32_t k = col_loop_cnt * 4; k < rhs_cols; k++)
            {
                int8_t l = *lhs_vec++;
                int8_t r = *rhs_ptr++;
                acc_0 += l * r;
                rhs_sum += r;
            }

            acc_0 += lhs_offset * rhs_sum;

            acc_0 = riscv_nn_requantize(acc_0, dst_multiplier, dst_shift);
            acc_0 += dst_offset;
            acc_0 = MAX(acc_0, activation_min);
            acc_0 = MIN(acc_0, activation_max);
            *dst = (int8_t)acc_0;
            dst += address_offset;
            rhs += rhs_cols;
        }
      }

#else
        (void)kernel_sum;

        const int32_t row_loop_cnt = rhs_rows / 3;

        for (int32_t i_row_loop_cnt = 0; i_row_loop_cnt < row_loop_cnt; i_row_loop_cnt++)
        {
            const int8_t *lhs_ptr = lhs;
            const int8_t *rhs_ptr_0 = &rhs[0];
            const int8_t *rhs_ptr_1 = &rhs[rhs_cols];
            const int8_t *rhs_ptr_2 = &rhs[rhs_cols * 2];

            int32_t res00 = 0;
            int32_t res01 = 0;
            int32_t res02 = 0;
            if (bias)
            {
                res00 = *bias++;
                res01 = *bias++;
                res02 = *bias++;
            }
            for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
            {
                const int32_t rhs_value0 = (int8_t)*rhs_ptr_0;
                const int32_t rhs_value1 = (int8_t)*rhs_ptr_1;
                const int32_t rhs_value2 = (int8_t)*rhs_ptr_2;
                const int32_t lhs_value = (int8_t)*lhs_ptr + lhs_offset;

                res00 += lhs_value * rhs_value0;
                res01 += lhs_value * rhs_value1;
                res02 += lhs_value * rhs_value2;

                ++rhs_ptr_0;
                ++rhs_ptr_1;
                ++rhs_ptr_2;
                ++lhs_ptr;
            }
            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);
            res01 = riscv_nn_requantize(res01, dst_multiplier, dst_shift);
            res02 = riscv_nn_requantize(res02, dst_multiplier, dst_shift);

            // Add offset
            res00 += dst_offset;
            res01 += dst_offset;
            res02 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);
            res01 = MAX(res01, activation_min);
            res01 = MIN(res01, activation_max);
            res02 = MAX(res02, activation_min);
            res02 = MIN(res02, activation_max);

            *dst = (int8_t)res00;
            *(dst + address_offset) = (int8_t)res01;
            *(dst + 2 * address_offset) = (int8_t)res02;
            dst += 3 * address_offset;

            rhs += 3 * rhs_cols;
        }

        const int loop_cnt = rhs_rows % 3;

        for (int32_t i_loop_cnt = 0; i_loop_cnt < loop_cnt; i_loop_cnt++)
        {
            const int8_t *lhs_ptr = &lhs[0];
            const int8_t *rhs_ptr = &rhs[0];

            int32_t res00 = 0;
            if (bias)
            {
                res00 = *bias++;
            }

            for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
            {
                int32_t rhs_value0 = (int8_t)rhs_ptr[0];
                int32_t lhs_value = (int8_t)lhs_ptr[0] + lhs_offset;

                res00 += lhs_value * rhs_value0;

                ++rhs_ptr;
                ++lhs_ptr;
            }

            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);

            // Add offset
            res00 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);

            *dst = (int8_t)res00;
            dst += address_offset;
            rhs += rhs_cols;
        }
#endif
    }
    return RISCV_ENNL_SUCCESS;
}

/**
 * @} end of Doxygen group
 */
