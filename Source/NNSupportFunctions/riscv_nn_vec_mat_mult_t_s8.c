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
 * Project:      CMSIS NN Library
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
    #pragma GCC optimize("unroll-loops")
#endif

/* Direct 4-byte read, avoids memcpy overhead in riscv_nn_read_s8x4_ia.
 * E907 supports unaligned access, so this is safe. */
#if defined(RISCV_MATH_DSP)
__STATIC_FORCEINLINE int32_t nn_read_s8x4_ia(const int8_t **ptr)
{
    int32_t val = *(const int32_t *)(*ptr);
    *ptr += 4;
    return val;
}
#endif
riscv_cmsis_nn_status riscv_nn_vec_mat_mult_t_s8(const int8_t *lhs,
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

        /* Precompute lhs_sum (same for all rhs rows) */
        int32_t lhs_sum = 0;
        for (int32_t k = 0; k < rhs_cols; k++)
        {
            lhs_sum += lhs[k];
        }
        const int32_t offset_const = lhs_offset * rhs_offset * rhs_cols;

        const int32_t row_loop_cnt = rhs_rows / 2;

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

            /* Compute rhs row sums for offset correction */
            int32_t rhs_0_sum = 0;
            int32_t rhs_1_sum = 0;
            for (int32_t k = 0; k < rhs_cols; k++)
            {
                rhs_0_sum += rhs_0_ptr[k];
                rhs_1_sum += rhs_1_ptr[k];
            }

            /* acc = sum(lhs*rhs) + lhs_offset*rhs_sum + rhs_offset*lhs_sum + lhs_offset*rhs_offset*n */
            acc_0 += lhs_offset * rhs_0_sum + rhs_offset * lhs_sum + offset_const;
            acc_1 += lhs_offset * rhs_1_sum + rhs_offset * lhs_sum + offset_const;

            rhs += 2 * rhs_cols;

            /* SMAQA inner loop: 4 int8 MACs per instruction */
            const int32_t col_loop_cnt = rhs_cols / 4;
            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = nn_read_s8x4_ia(&lhs_vec);
                int32_t rhs_0_4 = nn_read_s8x4_ia(&rhs_0_ptr);
                int32_t rhs_1_4 = nn_read_s8x4_ia(&rhs_1_ptr);
                acc_0 = SMAQA(acc_0, lhs_4, rhs_0_4);
                acc_1 = SMAQA(acc_1, lhs_4, rhs_1_4);
            }

            for (int32_t k = col_loop_cnt * 4; k < rhs_cols; k++)
            {
                acc_0 += (*lhs_vec) * (*rhs_0_ptr++);
                acc_1 += (*lhs_vec) * (*rhs_1_ptr++);
                lhs_vec++;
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

            int32_t rhs_sum = 0;
            for (int32_t k = 0; k < rhs_cols; k++)
            {
                rhs_sum += rhs_ptr[k];
            }
            acc_0 += lhs_offset * rhs_sum + rhs_offset * lhs_sum + offset_const;

            const int32_t col_loop_cnt = rhs_cols / 4;
            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = nn_read_s8x4_ia(&lhs_vec);
                int32_t rhs_4 = nn_read_s8x4_ia(&rhs_ptr);
                acc_0 = SMAQA(acc_0, lhs_4, rhs_4);
            }

            for (int32_t j = col_loop_cnt * 4; j < rhs_cols; j++)
            {
                acc_0 += (*lhs_vec++) * (*rhs_ptr++);
            }

            acc_0 = riscv_nn_requantize(acc_0, dst_multiplier, dst_shift);
            acc_0 += dst_offset;
            acc_0 = MAX(acc_0, activation_min);
            acc_0 = MIN(acc_0, activation_max);
            *dst = (int8_t)acc_0;
            dst += address_offset;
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

            /* Compute rhs row sums for lhs_offset correction */
            int32_t rhs_0_sum = 0;
            int32_t rhs_1_sum = 0;
            for (int32_t k = 0; k < rhs_cols; k++)
            {
                rhs_0_sum += rhs_0_ptr[k];
                rhs_1_sum += rhs_1_ptr[k];
            }
            acc_0 += lhs_offset * rhs_0_sum;
            acc_1 += lhs_offset * rhs_1_sum;

            rhs += 2 * rhs_cols;

            /* SMAQA inner loop: 4 int8 MACs per instruction */
            const int32_t col_loop_cnt = rhs_cols / 4;
            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = nn_read_s8x4_ia(&lhs_vec);
                int32_t rhs_0_4 = nn_read_s8x4_ia(&rhs_0_ptr);
                int32_t rhs_1_4 = nn_read_s8x4_ia(&rhs_1_ptr);
                acc_0 = SMAQA(acc_0, lhs_4, rhs_0_4);
                acc_1 = SMAQA(acc_1, lhs_4, rhs_1_4);
            }

            for (int32_t k = col_loop_cnt * 4; k < rhs_cols; k++)
            {
                acc_0 += (*lhs_vec) * (*rhs_0_ptr++);
                acc_1 += (*lhs_vec) * (*rhs_1_ptr++);
                lhs_vec++;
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

            int32_t rhs_sum = 0;
            for (int32_t k = 0; k < rhs_cols; k++)
            {
                rhs_sum += rhs_ptr[k];
            }
            acc_0 += lhs_offset * rhs_sum;

            const int32_t col_loop_cnt = rhs_cols / 4;
            for (int32_t j = col_loop_cnt; j != 0; j--)
            {
                int32_t lhs_4 = nn_read_s8x4_ia(&lhs_vec);
                int32_t rhs_4 = nn_read_s8x4_ia(&rhs_ptr);
                acc_0 = SMAQA(acc_0, lhs_4, rhs_4);
            }

            for (int32_t j = col_loop_cnt * 4; j < rhs_cols; j++)
            {
                acc_0 += (*lhs_vec++) * (*rhs_ptr++);
            }

            acc_0 = riscv_nn_requantize(acc_0, dst_multiplier, dst_shift);
            acc_0 += dst_offset;
            acc_0 = MAX(acc_0, activation_min);
            acc_0 = MIN(acc_0, activation_max);
            *dst = (int8_t)acc_0;
            dst += address_offset;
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
    return RISCV_CMSIS_NN_SUCCESS;
}

/**
 * @} end of Doxygen group
 */
