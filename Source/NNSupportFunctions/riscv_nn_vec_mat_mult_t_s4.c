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
 * Project:      Embedded Neural Network Library
 * Title:        riscv_nn_vec_mat_mult_t_s4.c
 * Description:  s4 vector by matrix (transposed) multiplication
 *
 * $Date:        2 April 2026
 * $Revision:    V.2.1.0
 *
 * Target :  RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnsupportfunctions.h"
/**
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
 * s4 vector(lhs) by matrix (transposed) multiplication
 *
 * Refer header file for details.
 *
 */
riscv_ennl_status riscv_nn_vec_mat_mult_t_s4(const int8_t *lhs,
                                             const int8_t *packed_rhs,
                                             const int32_t *bias,
                                             int8_t *dst,
                                             const int32_t lhs_offset,
                                             const int32_t dst_offset,
                                             const int32_t dst_multiplier,
                                             const int32_t dst_shift,
                                             const int32_t rhs_cols,
                                             const int32_t rhs_rows,
                                             const int32_t activation_min,
                                             const int32_t activation_max)
{
    const int32_t row_loop_cnt = rhs_rows / 4;
    const int rhs_offset = rhs_cols * row_loop_cnt;
    const int8_t *rhs_ptr = &packed_rhs[0];

    const int rhs_cols_offset = rhs_cols;

#if defined(RISCV_MATH_DSP)
    const uint32_t ones = 0x01010101u;
    int32_t spillover_dot0 = 0;
    int32_t spillover_dot1 = 0;
    int32_t spillover_sum0 = 0;
    int32_t spillover_sum1 = 0;
#else
    int32_t spillover0, spillover1;
#endif

#if defined(RISCV_MATH_DSP)

    for (int32_t i_row_loop_cnt = 0; i_row_loop_cnt < row_loop_cnt; ++i_row_loop_cnt)
    {
        const int8_t *lhs_ptr = &lhs[0];
        int32_t res0 = 0;
        int32_t res1 = 0;
        int32_t rhs0_sum = 0;
        int32_t rhs1_sum = 0;

        if (bias)
        {
            res0 += *bias;
            res1 += bias[2 * row_loop_cnt];
            ++bias;
        }

        for (int rhs_cols_idx = 0; rhs_cols_idx < (rhs_cols / 4); ++rhs_cols_idx)
        {
            int32_t rhs0_4 = read_s4x4_to_s8x4_packed(rhs_ptr);
            int32_t rhs1_4 = read_s4x4_to_s8x4_packed((const int8_t *)&rhs_ptr[rhs_offset]);
            rhs_ptr += 2;

            int32_t lhs_4 = riscv_nn_read_s8x4_ia((const int8_t **)&lhs_ptr);

            res0 = SMAQA(res0, lhs_4, rhs0_4);
            res1 = SMAQA(res1, lhs_4, rhs1_4);
            rhs0_sum = SMAQA(rhs0_sum, rhs0_4, ones);
            rhs1_sum = SMAQA(rhs1_sum, rhs1_4, ones);
        }

        if (((rhs_cols % 4) == 2) || ((rhs_cols % 4) == 3))
        {
            const int32_t rhs_value0 = rhs_ptr[0];
            const int32_t lower0 = (int8_t)(rhs_value0 << 4) >> 4;
            const int32_t higher0 = rhs_value0 >> 4;

            const int32_t rhs_value1 = rhs_ptr[rhs_offset];
            const int32_t lower1 = (int8_t)(rhs_value1 << 4) >> 4;
            const int32_t higher1 = rhs_value1 >> 4;

            const int32_t lhs_value_0 = (int8_t)lhs_ptr[0];
            const int32_t lhs_value_1 = (int8_t)lhs_ptr[1];

            res0 += lhs_value_0 * lower0;
            res0 += lhs_value_1 * higher0;
            res1 += lhs_value_0 * lower1;
            res1 += lhs_value_1 * higher1;

            rhs0_sum += lower0 + higher0;
            rhs1_sum += lower1 + higher1;

            ++rhs_ptr;
            lhs_ptr += 2;
        }

        if (rhs_cols % 2 == 1)
        {
            const int32_t rhs_low0 = (int8_t)(rhs_ptr[0] << 4) >> 4;
            const int32_t rhs_high0 = rhs_ptr[0] >> 4;
            const int32_t rhs_low1 = (int8_t)(rhs_ptr[rhs_offset] << 4) >> 4;
            const int32_t rhs_high1 = rhs_ptr[rhs_offset] >> 4;

            const int32_t lhs_tail = (int8_t)lhs_ptr[0];
            lhs_ptr = &lhs[0];
            const int32_t lhs_first = (int8_t)lhs_ptr[0];
            ++lhs_ptr;

            res0 += lhs_tail * rhs_low0;
            res1 += lhs_tail * rhs_low1;
            rhs0_sum += rhs_low0;
            rhs1_sum += rhs_low1;

            spillover_dot0 = lhs_first * rhs_high0;
            spillover_dot1 = lhs_first * rhs_high1;
            spillover_sum0 = rhs_high0;
            spillover_sum1 = rhs_high1;

            ++rhs_ptr;
        }
        else
        {
            spillover_dot0 = 0;
            spillover_dot1 = 0;
            spillover_sum0 = 0;
            spillover_sum1 = 0;
            lhs_ptr = &lhs[0];
        }

        res0 += lhs_offset * rhs0_sum;
        res1 += lhs_offset * rhs1_sum;

        // Quantize down
        res0 = riscv_nn_requantize(res0, dst_multiplier, dst_shift);
        res1 = riscv_nn_requantize(res1, dst_multiplier, dst_shift);

        // Add offset
        res0 += dst_offset;
        res1 += dst_offset;

        // Clamp the result
        res0 = MAX(res0, activation_min);
        res0 = MIN(res0, activation_max);
        res1 = MAX(res1, activation_min);
        res1 = MIN(res1, activation_max);

        *dst = (int8_t)res0;
        *(dst + 2 * row_loop_cnt) = (int8_t)res1;
        dst++;

        // ===== Second inner block: row i+1 (carry spillover) =====
        res0 = spillover_dot0;
        res1 = spillover_dot1;
        rhs0_sum = spillover_sum0;
        rhs1_sum = spillover_sum1;

        if (bias)
        {
            res0 += *bias;
            res1 += bias[2 * row_loop_cnt];
            ++bias;
        }

        for (int rhs_cols_idx = 0; rhs_cols_idx < rhs_cols / 4; ++rhs_cols_idx)
        {
            int32_t rhs0_4 = read_s4x4_to_s8x4_packed(rhs_ptr);
            int32_t rhs1_4 = read_s4x4_to_s8x4_packed((const int8_t *)&rhs_ptr[rhs_offset]);
            rhs_ptr += 2;

            int32_t lhs_4 = riscv_nn_read_s8x4_ia((const int8_t **)&lhs_ptr);

            res0 = SMAQA(res0, lhs_4, rhs0_4);
            res1 = SMAQA(res1, lhs_4, rhs1_4);
            rhs0_sum = SMAQA(rhs0_sum, rhs0_4, ones);
            rhs1_sum = SMAQA(rhs1_sum, rhs1_4, ones);
        }

        if (((rhs_cols % 4) == 2) || ((rhs_cols % 4) == 3))
        {
            const int32_t rhs_value0 = rhs_ptr[0];
            const int32_t lower0 = (int8_t)(rhs_value0 << 4) >> 4;
            const int32_t higher0 = rhs_value0 >> 4;

            const int32_t rhs_value1 = rhs_ptr[rhs_offset];
            const int32_t lower1 = (int8_t)(rhs_value1 << 4) >> 4;
            const int32_t higher1 = rhs_value1 >> 4;

            const int32_t lhs_value_0 = (int8_t)lhs_ptr[0];
            const int32_t lhs_value_1 = (int8_t)lhs_ptr[1];

            res0 += lhs_value_0 * lower0;
            res0 += lhs_value_1 * higher0;
            res1 += lhs_value_0 * lower1;
            res1 += lhs_value_1 * higher1;

            rhs0_sum += lower0 + higher0;
            rhs1_sum += lower1 + higher1;

            ++rhs_ptr;
            lhs_ptr += 2;
        }

        res0 += lhs_offset * rhs0_sum;
        res1 += lhs_offset * rhs1_sum;

        // Quantize down
        res0 = riscv_nn_requantize(res0, dst_multiplier, dst_shift);
        res1 = riscv_nn_requantize(res1, dst_multiplier, dst_shift);

        // Add offset
        res0 += dst_offset;
        res1 += dst_offset;

        // Clamp the result
        res0 = MAX(res0, activation_min);
        res0 = MIN(res0, activation_max);
        res1 = MAX(res1, activation_min);
        res1 = MIN(res1, activation_max);

        *dst = (int8_t)res0;

        *(dst + 2 * row_loop_cnt) = (int8_t)res1;
        dst++;
    }

#else

    for (int i_row_loop_cnt = 0; i_row_loop_cnt < row_loop_cnt; ++i_row_loop_cnt)
    {
        const int8_t *lhs_ptr = &lhs[0];

        int32_t res0 = 0;
        int32_t res1 = 0;

        if (bias)
        {
            res0 += *bias;
            res1 += bias[2 * row_loop_cnt];
            ++bias;
        }

        for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols / 2; ++rhs_cols_idx)
        {
            const int32_t rhs_low0 = (int8_t)(rhs_ptr[0] << 4) >> 4;
            const int32_t rhs_high0 = rhs_ptr[0] >> 4;
            const int32_t rhs_low1 = (int8_t)(rhs_ptr[rhs_offset] << 4) >> 4;
            const int32_t rhs_high1 = rhs_ptr[rhs_offset] >> 4;

            const int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
            const int32_t lhs_high = (int8_t)lhs_ptr[1] + lhs_offset;

            res0 += lhs_low * rhs_low0;
            res0 += lhs_high * rhs_high0;
            res1 += lhs_low * rhs_low1;
            res1 += lhs_high * rhs_high1;

            ++rhs_ptr;
            lhs_ptr += 2;
        }

        if (rhs_cols % 2 == 1)
        {
            const int32_t rhs_low0 = (int8_t)(rhs_ptr[0] << 4) >> 4;
            const int32_t rhs_high0 = rhs_ptr[0] >> 4;
            const int32_t rhs_low1 = (int8_t)(rhs_ptr[rhs_offset] << 4) >> 4;
            const int32_t rhs_high1 = rhs_ptr[rhs_offset] >> 4;

            const int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
            lhs_ptr = &lhs[0];
            const int32_t lhs_high = (int8_t)lhs_ptr[0] + lhs_offset;
            ++lhs_ptr;

            res0 += lhs_low * rhs_low0;
            spillover0 = lhs_high * rhs_high0;
            res1 += lhs_low * rhs_low1;
            spillover1 = lhs_high * rhs_high1;

            ++rhs_ptr;
        }
        else
        {
            spillover0 = 0;
            spillover1 = 0;
            lhs_ptr = &lhs[0];
        }

        // Quantize down
        res0 = riscv_nn_requantize(res0, dst_multiplier, dst_shift);
        res1 = riscv_nn_requantize(res1, dst_multiplier, dst_shift);

        // Add offset
        res0 += dst_offset;
        res1 += dst_offset;

        // Clamp the result
        res0 = MAX(res0, activation_min);
        res0 = MIN(res0, activation_max);
        res1 = MAX(res1, activation_min);
        res1 = MIN(res1, activation_max);

        *dst = (int8_t)res0;

        *(dst + 2 * row_loop_cnt) = (int8_t)res1;
        dst++;

        res0 = spillover0;
        res1 = spillover1;
        if (bias)
        {
            res0 += *bias;
            res1 += bias[2 * row_loop_cnt];
            ++bias;
        }

        for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols / 2; ++rhs_cols_idx)
        {
            const int32_t rhs_low0 = (int8_t)(rhs_ptr[0] << 4) >> 4;
            const int32_t rhs_high0 = rhs_ptr[0] >> 4;
            const int32_t rhs_low1 = (int8_t)(rhs_ptr[rhs_offset] << 4) >> 4;
            const int32_t rhs_high1 = rhs_ptr[rhs_offset] >> 4;

            const int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
            const int32_t lhs_high = (int8_t)lhs_ptr[1] + lhs_offset;

            res0 += lhs_low * rhs_low0;
            res0 += lhs_high * rhs_high0;
            res1 += lhs_low * rhs_low1;
            res1 += lhs_high * rhs_high1;

            ++rhs_ptr;
            lhs_ptr += 2;
        }

        // Quantize down
        res0 = riscv_nn_requantize(res0, dst_multiplier, dst_shift);
        res1 = riscv_nn_requantize(res1, dst_multiplier, dst_shift);

        // Add offset
        res0 += dst_offset;
        res1 += dst_offset;

        // Clamp the result
        res0 = MAX(res0, activation_min);
        res0 = MIN(res0, activation_max);
        res1 = MAX(res1, activation_min);
        res1 = MIN(res1, activation_max);

        *dst = (int8_t)res0;
        *(dst + 2 * row_loop_cnt) = (int8_t)res1;
        dst++;
    }

#endif

    const int8_t *lhs_ptr = &lhs[0];
#if defined(RISCV_MATH_DSP)
    spillover_dot0 = 0;
    spillover_sum0 = 0;
#else
    spillover0 = 0;
#endif

    for (int32_t i_row_loop_cnt = 0; i_row_loop_cnt < rhs_rows % 4; ++i_row_loop_cnt)
    {
#if defined(RISCV_MATH_DSP)
        int32_t res0 = spillover_dot0;
        int32_t rhs0_sum = spillover_sum0;
#else
        int32_t res0 = spillover0;
#endif
        if (bias)
        {
            res0 += bias[2 * row_loop_cnt];
            ++bias;
        }

#if defined(RISCV_MATH_DSP)
        for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols_offset / 4; ++rhs_cols_idx)
        {
            int32_t rhs_4 = read_s4x4_to_s8x4_packed((const int8_t *)&rhs_ptr[rhs_offset]);
            rhs_ptr += 2;

            int32_t lhs_4 = riscv_nn_read_s8x4_ia((const int8_t **)&lhs_ptr);

            res0 = SMAQA(res0, lhs_4, rhs_4);
            rhs0_sum = SMAQA(rhs0_sum, rhs_4, ones);
        }

        if ((rhs_cols % 4) == 2 || (rhs_cols % 4 == 3))
        {
            const int32_t rhs_value0 = rhs_ptr[rhs_offset];
            const int32_t lower0 = (int8_t)(rhs_value0 << 4) >> 4;
            const int32_t higher0 = rhs_value0 >> 4;

            const int32_t lhs_value_0 = (int8_t)lhs_ptr[0];
            const int32_t lhs_value_1 = (int8_t)lhs_ptr[1];

            res0 += lhs_value_0 * lower0;
            res0 += lhs_value_1 * higher0;
            rhs0_sum += lower0 + higher0;

            ++rhs_ptr;
            lhs_ptr += 2;
        }
#else
        for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols_offset / 2; ++rhs_cols_idx)
        {
            const int32_t rhs_low0 = (int8_t)(rhs_ptr[rhs_offset] << 4) >> 4;
            const int32_t rhs_high0 = rhs_ptr[rhs_offset] >> 4;

            const int32_t lhs_low = (int8_t)lhs_ptr[0] + lhs_offset;
            const int32_t lhs_high = (int8_t)lhs_ptr[1] + lhs_offset;

            res0 += lhs_low * rhs_low0;
            res0 += lhs_high * rhs_high0;

            ++rhs_ptr;
            lhs_ptr += 2;
        }
#endif

        if ((rhs_cols % 2 == 1) && (i_row_loop_cnt % 2 == 0))
        {
            const int32_t rhs_low0 = (int8_t)(rhs_ptr[rhs_offset] << 4) >> 4;
            const int32_t rhs_high0 = rhs_ptr[rhs_offset] >> 4;

            const int32_t lhs_tail = (int8_t)lhs_ptr[0];
            lhs_ptr = &lhs[0];
            const int32_t lhs_first = (int8_t)lhs_ptr[0];
            ++lhs_ptr;

#if defined(RISCV_MATH_DSP)
            res0 += lhs_tail * rhs_low0;
            rhs0_sum += rhs_low0;
            spillover_dot0 = lhs_first * rhs_high0;
            spillover_sum0 = rhs_high0;
#else
            res0 += (lhs_tail + lhs_offset) * rhs_low0;
            spillover0 = (lhs_first + lhs_offset) * rhs_high0;
#endif
            ++rhs_ptr;
        }
        else
        {
#if defined(RISCV_MATH_DSP)
            spillover_dot0 = 0;
            spillover_sum0 = 0;
#else
            spillover0 = 0;
#endif
            lhs_ptr = &lhs[0];
        }

#if defined(RISCV_MATH_DSP)
        res0 += lhs_offset * rhs0_sum;
#endif

        // Quantize down
        res0 = riscv_nn_requantize(res0, dst_multiplier, dst_shift);

        // Add offset
        res0 += dst_offset;

        // Clamp the result
        res0 = MAX(res0, activation_min);
        res0 = MIN(res0, activation_max);

        *(dst + 2 * row_loop_cnt) = (int8_t)res0;
        dst++;
    }

    return RISCV_ENNL_SUCCESS;
}

/**
 * @} end of Doxygen group
 */
