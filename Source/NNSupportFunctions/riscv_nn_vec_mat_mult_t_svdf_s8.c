/*
 * SPDX-FileCopyrightText: Copyright 2021-2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        riscv_nn_vec_mat_mult_t_svdf_s8.c
 * Description:  s8 vector by matrix (transposed) multiplication with
 *               s16 output. Targetted at SVDF operator.
 *
 * $Date:        24 April 2026
 * $Revision:    V.3.4.0
 *
 * Target :  RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnsupportfunctions.h"

/**
 * @ingroup groupSupport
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
riscv_cmsis_nn_status riscv_nn_vec_mat_mult_t_svdf_s8(const int8_t *lhs,
                                                  const int8_t *rhs,
                                                  int16_t *dst,
                                                  const int32_t lhs_offset,
                                                  const int32_t dst_offset,
                                                  const int32_t dst_multiplier,
                                                  const int32_t dst_shift,
                                                  const int32_t rhs_cols,
                                                  const int32_t rhs_rows,
                                                  const int32_t activation_min,
                                                  const int32_t activation_max)
{
    if (rhs_cols < 0 || (NN_Q31_MAX - rhs_cols) < 16 || dst_offset < 0)
    {
        return RISCV_CMSIS_NN_ARG_ERROR;
    }

#if defined(RISCV_MATH_DSP)
    /*
     * SMAQA-based path:
     *   sum((lhs[k] + lhs_offset) * rhs[k])
     *     = SMAQA(0, lhs_4, rhs_4) + lhs_offset * sum(rhs_4)
     * The rhs row-sum is fused into the main loop via
     *   SMAQA(rhs_sum, rhs_4, 0x01010101)
     * so each 4-byte iteration costs ~2 SMAQA + 2 loads, vs. 6 instructions
     * (2 SXTAB16 + 2 SXTB16 + 2 SMLAD) on the legacy SMLAD path.
     *
     * Layout choice:
     *   - 2-row top-level unroll keeps register pressure low (SVDF rhs_cols
     *     are typically very small: 3..20).
     *   - When rhs_cols < 32 the SMAQA main loop's overhead (4 SMAQA serial
     *     latency + rhs_sum fusion + offset multiply-add) outweighs the
     *     savings vs. the non-DSP 3-row scalar implementation, which
     *     amortises lhs reloads across 3 outputs. In that regime we fall
     *     back to the same scalar reference loop used by the non-DSP build,
     *     which keeps parity with (or beats) the no-DSP baseline.
     */
    if (rhs_cols < 32)
    {
        /*
         * Mirror the non-DSP 3-row unrolled implementation: at this size
         * (rhs_cols 1..7) the SMAQA path's per-row setup cost dominates,
         * while the 3-row layout amortises lhs reloads across 3 outputs.
         *
         * Hot-path specialisation: when lhs_offset == 0 (typical for SVDF
         * KWS workloads) we drop the extra add per inner iteration. This
         * also lets the compiler fuse the s8->s32 sign-extend with the
         * multiply, shaving a few cycles per element on tiny rhs_rows.
         */
        const int32_t row_loop_cnt = rhs_rows / 3;
        const int loop_cnt = rhs_rows % 3;

        if (lhs_offset == 0)
        {
            for (int i_row_loop_cnt = 0; i_row_loop_cnt < row_loop_cnt; i_row_loop_cnt++)
            {
                const int8_t *lhs_ptr = lhs;
                const int8_t *rhs_ptr_0 = &rhs[0];
                const int8_t *rhs_ptr_1 = &rhs[rhs_cols];
                const int8_t *rhs_ptr_2 = &rhs[rhs_cols * 2];

                int32_t res00 = 0;
                int32_t res01 = 0;
                int32_t res02 = 0;
                for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
                {
                    const int32_t lhs_value = (int8_t)*lhs_ptr;
                    res00 += lhs_value * (int32_t)(int8_t)*rhs_ptr_0;
                    res01 += lhs_value * (int32_t)(int8_t)*rhs_ptr_1;
                    res02 += lhs_value * (int32_t)(int8_t)*rhs_ptr_2;
                    ++rhs_ptr_0;
                    ++rhs_ptr_1;
                    ++rhs_ptr_2;
                    ++lhs_ptr;
                }

                res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);
                res01 = riscv_nn_requantize(res01, dst_multiplier, dst_shift);
                res02 = riscv_nn_requantize(res02, dst_multiplier, dst_shift);

                res00 = MAX(res00, activation_min);
                res00 = MIN(res00, activation_max);
                res01 = MAX(res01, activation_min);
                res01 = MIN(res01, activation_max);
                res02 = MAX(res02, activation_min);
                res02 = MIN(res02, activation_max);

                *dst = (int16_t)res00;
                *(dst + dst_offset) = (int16_t)res01;
                *(dst + 2 * dst_offset) = (int16_t)res02;
                dst += 3 * dst_offset;
                rhs += 3 * rhs_cols;
            }

            for (int i_loop_cnt = 0; i_loop_cnt < loop_cnt; i_loop_cnt++)
            {
                const int8_t *lhs_ptr = &lhs[0];
                const int8_t *rhs_ptr = &rhs[0];

                int32_t res00 = 0;
                for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
                {
                    res00 += (int32_t)(int8_t)*lhs_ptr * (int32_t)(int8_t)*rhs_ptr;
                    ++rhs_ptr;
                    ++lhs_ptr;
                }

                res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);
                res00 = MAX(res00, activation_min);
                res00 = MIN(res00, activation_max);

                *dst = (int16_t)res00;
                dst += dst_offset;
                rhs += rhs_cols;
            }
        }
        else
        {
            for (int i_row_loop_cnt = 0; i_row_loop_cnt < row_loop_cnt; i_row_loop_cnt++)
            {
                const int8_t *lhs_ptr = lhs;
                const int8_t *rhs_ptr_0 = &rhs[0];
                const int8_t *rhs_ptr_1 = &rhs[rhs_cols];
                const int8_t *rhs_ptr_2 = &rhs[rhs_cols * 2];

                int32_t res00 = 0;
                int32_t res01 = 0;
                int32_t res02 = 0;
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

                res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);
                res01 = riscv_nn_requantize(res01, dst_multiplier, dst_shift);
                res02 = riscv_nn_requantize(res02, dst_multiplier, dst_shift);

                res00 = MAX(res00, activation_min);
                res00 = MIN(res00, activation_max);
                res01 = MAX(res01, activation_min);
                res01 = MIN(res01, activation_max);
                res02 = MAX(res02, activation_min);
                res02 = MIN(res02, activation_max);

                *dst = (int16_t)res00;
                *(dst + dst_offset) = (int16_t)res01;
                *(dst + 2 * dst_offset) = (int16_t)res02;
                dst += 3 * dst_offset;
                rhs += 3 * rhs_cols;
            }

            for (int i_loop_cnt = 0; i_loop_cnt < loop_cnt; i_loop_cnt++)
            {
                const int8_t *lhs_ptr = &lhs[0];
                const int8_t *rhs_ptr = &rhs[0];

                int32_t res00 = 0;
                for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
                {
                    int32_t rhs_value0 = (int8_t)rhs_ptr[0];
                    int32_t lhs_value = (int8_t)lhs_ptr[0] + lhs_offset;

                    res00 += lhs_value * rhs_value0;

                    ++rhs_ptr;
                    ++lhs_ptr;
                }

                res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);
                res00 = MAX(res00, activation_min);
                res00 = MIN(res00, activation_max);

                *dst = (int16_t)res00;
                dst += dst_offset;
                rhs += rhs_cols;
            }
        }

        return RISCV_CMSIS_NN_SUCCESS;
    }

    const uint32_t ones_s8x4 = 0x01010101;
    int32_t row_loop_cnt = rhs_rows / 2;

    for (int32_t i = 0; i < row_loop_cnt; i++)
    {
        int32_t acc_0 = 0;
        int32_t acc_1 = 0;
        int32_t rhs_sum_0 = 0;
        int32_t rhs_sum_1 = 0;

        const int8_t *lhs_vec = lhs;
        const int8_t *rhs_0 = rhs;
        const int8_t *rhs_1 = rhs + rhs_cols;
        rhs += 2 * rhs_cols;

        int32_t rhs_cols_idx = 0;
        int32_t vec, ker_0, ker_1;

        /* 16-byte unroll: 4 SMAQA per row + 4 SMAQA for rhs_sum
         * NOTE: SMAQA(acc, op1, op2) — first arg is the IN-OUT accumulator. */
        for (; rhs_cols_idx <= (rhs_cols - 16); rhs_cols_idx += 16)
        {
            vec   = riscv_nn_read_s8x4_ia(&lhs_vec);
            ker_0 = riscv_nn_read_s8x4_ia(&rhs_0);
            ker_1 = riscv_nn_read_s8x4_ia(&rhs_1);
            acc_0 = SMAQA(acc_0, vec, ker_0);
            acc_1 = SMAQA(acc_1, vec, ker_1);
            rhs_sum_0 = SMAQA(rhs_sum_0, ker_0, ones_s8x4);
            rhs_sum_1 = SMAQA(rhs_sum_1, ker_1, ones_s8x4);

            vec   = riscv_nn_read_s8x4_ia(&lhs_vec);
            ker_0 = riscv_nn_read_s8x4_ia(&rhs_0);
            ker_1 = riscv_nn_read_s8x4_ia(&rhs_1);
            acc_0 = SMAQA(acc_0, vec, ker_0);
            acc_1 = SMAQA(acc_1, vec, ker_1);
            rhs_sum_0 = SMAQA(rhs_sum_0, ker_0, ones_s8x4);
            rhs_sum_1 = SMAQA(rhs_sum_1, ker_1, ones_s8x4);

            vec   = riscv_nn_read_s8x4_ia(&lhs_vec);
            ker_0 = riscv_nn_read_s8x4_ia(&rhs_0);
            ker_1 = riscv_nn_read_s8x4_ia(&rhs_1);
            acc_0 = SMAQA(acc_0, vec, ker_0);
            acc_1 = SMAQA(acc_1, vec, ker_1);
            rhs_sum_0 = SMAQA(rhs_sum_0, ker_0, ones_s8x4);
            rhs_sum_1 = SMAQA(rhs_sum_1, ker_1, ones_s8x4);

            vec   = riscv_nn_read_s8x4_ia(&lhs_vec);
            ker_0 = riscv_nn_read_s8x4_ia(&rhs_0);
            ker_1 = riscv_nn_read_s8x4_ia(&rhs_1);
            acc_0 = SMAQA(acc_0, vec, ker_0);
            acc_1 = SMAQA(acc_1, vec, ker_1);
            rhs_sum_0 = SMAQA(rhs_sum_0, ker_0, ones_s8x4);
            rhs_sum_1 = SMAQA(rhs_sum_1, ker_1, ones_s8x4);
        }

        for (; rhs_cols_idx <= (rhs_cols - 4); rhs_cols_idx += 4)
        {
            vec   = riscv_nn_read_s8x4_ia(&lhs_vec);
            ker_0 = riscv_nn_read_s8x4_ia(&rhs_0);
            ker_1 = riscv_nn_read_s8x4_ia(&rhs_1);
            acc_0 = SMAQA(acc_0, vec, ker_0);
            acc_1 = SMAQA(acc_1, vec, ker_1);
            rhs_sum_0 = SMAQA(rhs_sum_0, ker_0, ones_s8x4);
            rhs_sum_1 = SMAQA(rhs_sum_1, ker_1, ones_s8x4);
        }

        /* Apply the externalised offset contribution */
        acc_0 += lhs_offset * rhs_sum_0;
        acc_1 += lhs_offset * rhs_sum_1;

        /* Scalar tail (rhs_cols % 4) */
        for (; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
        {
            const int32_t lhs_temp = (*lhs_vec + lhs_offset);
            lhs_vec++;
            acc_0 += lhs_temp * (*rhs_0);
            rhs_0++;
            acc_1 += lhs_temp * (*rhs_1);
            rhs_1++;
        }

        acc_0 = riscv_nn_requantize(acc_0, dst_multiplier, dst_shift);
        acc_1 = riscv_nn_requantize(acc_1, dst_multiplier, dst_shift);

        acc_0 = MAX(acc_0, activation_min);
        acc_0 = MIN(acc_0, activation_max);
        acc_1 = MAX(acc_1, activation_min);
        acc_1 = MIN(acc_1, activation_max);

        *dst = (int16_t)acc_0;
        *(dst + dst_offset) = (int16_t)acc_1;
        dst += 2 * dst_offset;
    }

    /* Single tail row (rhs_rows odd) */
    if (rhs_rows & 0x1)
    {
        int32_t acc_0 = 0;
        int32_t rhs_sum_0 = 0;
        const int8_t *lhs_vec = lhs;
        const int8_t *rhs_0 = rhs;

        int32_t rhs_cols_idx = 0;
        int32_t vec, ker_0;

        for (; rhs_cols_idx <= (rhs_cols - 4); rhs_cols_idx += 4)
        {
            vec   = riscv_nn_read_s8x4_ia(&lhs_vec);
            ker_0 = riscv_nn_read_s8x4_ia(&rhs_0);
            acc_0 = SMAQA(acc_0, vec, ker_0);
            rhs_sum_0 = SMAQA(rhs_sum_0, ker_0, ones_s8x4);
        }

        acc_0 += lhs_offset * rhs_sum_0;

        for (; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
        {
            const int32_t lhs_temp = (*lhs_vec + lhs_offset);
            lhs_vec++;
            acc_0 += lhs_temp * (*rhs_0);
            rhs_0++;
        }

        acc_0 = riscv_nn_requantize(acc_0, dst_multiplier, dst_shift);
        acc_0 = MAX(acc_0, activation_min);
        acc_0 = MIN(acc_0, activation_max);
        *dst = (int16_t)acc_0;
    }

#else

    int32_t row_loop_cnt = rhs_rows / 3;

    for (int i_row_loop_cnt = 0; i_row_loop_cnt < row_loop_cnt; i_row_loop_cnt++)
    {
        const int8_t *lhs_ptr = lhs;
        const int8_t *rhs_ptr_0 = &rhs[0];
        const int8_t *rhs_ptr_1 = &rhs[rhs_cols];
        const int8_t *rhs_ptr_2 = &rhs[rhs_cols * 2];

        int32_t res00 = 0;
        int32_t res01 = 0;
        int32_t res02 = 0;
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

        // Clamp the result
        res00 = MAX(res00, activation_min);
        res00 = MIN(res00, activation_max);
        res01 = MAX(res01, activation_min);
        res01 = MIN(res01, activation_max);
        res02 = MAX(res02, activation_min);
        res02 = MIN(res02, activation_max);

        *dst = (int16_t)res00;
        *(dst + dst_offset) = (int16_t)res01;
        *(dst + 2 * dst_offset) = (int16_t)res02;
        dst += 3 * dst_offset;
        rhs += 3 * rhs_cols;
    }

    const int loop_cnt = rhs_rows % 3;

    for (int i_loop_cnt = 0; i_loop_cnt < loop_cnt; i_loop_cnt++)
    {
        const int8_t *lhs_ptr = &lhs[0];
        const int8_t *rhs_ptr = &rhs[0];

        int32_t res00 = 0;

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

        // Clamp the result
        res00 = MAX(res00, activation_min);
        res00 = MIN(res00, activation_max);

        *dst = (int16_t)res00;
        dst += dst_offset;
        rhs += rhs_cols;
    }
#endif

    return RISCV_CMSIS_NN_SUCCESS;
}

/**
 * @} end of Doxygen group
 */
