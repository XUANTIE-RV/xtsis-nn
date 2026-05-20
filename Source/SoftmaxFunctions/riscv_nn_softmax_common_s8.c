/*
 * SPDX-FileCopyrightText: Copyright 2022-2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        riscv_nn_softmax_common_s8.c
 * Description:  Softmax with s8 input and output of s8 or s16.
 *
 * $Date:        01 April 2026
 * $Revision:    V.1.2.0
 *
 * Target :  RISC-V Cores
 * -------------------------------------------------------------------- */

#include "riscv_nnsupportfunctions.h"

#define ACCUM_BITS 12

/**
 * @ingroup groupSupport
 */

/**
 * @defgroup supportSoftmax Softmax
 *
 * Support functions for Softmax
 *
 */

/**
 * @addtogroup supportSoftmax
 * @{
 */

/*
 * Softmax function with s8 input and output of s8 or s16.
 *
 * Refer header file for details.
 *
 */
void riscv_nn_softmax_common_s8(const int8_t *input,
                              const int32_t num_rows,
                              const int32_t row_size,
                              const int32_t mult,
                              const int32_t shift,
                              const int32_t diff_min,
                              const bool int16_output,
                              void *output)
{
    const int32_t mask = (1 << shift);

    int32_t col = 0;
    int32_t row_idx;

    for (row_idx = 0; row_idx < num_rows; ++row_idx)
    {
        // Find the maximum value in order to ensure numerical stability
        int8_t max = *input;

#if defined(RISCV_MATH_DSP)
        /* SIMD path: 4×int8 parallel max via SMAX8.
         * Seed the packed accumulator with input[0] broadcast to all 4 lanes
         * so the result is identical to the scalar path even if row_size < 4. */
        col = 0;
        if (row_size >= 4)
        {
            uint32_t seed = (uint8_t)input[0];
            seed |= seed << 8;
            seed |= seed << 16;
            uint32_t max_x4 = seed;

            for (; col + 4 <= row_size; col += 4)
            {
                uint32_t v = (uint32_t)riscv_nn_read_s8x4(input + col);
                max_x4 = SMAX8(max_x4, v);
            }

            /* Horizontal reduction: unpack 4×int8 -> 4×int16 -> scalar max. */
            int32_t lo = (int32_t)SUNPKD810(max_x4); /* lanes 0,1 */
            int32_t hi = (int32_t)SUNPKD832(max_x4); /* lanes 2,3 */
            int16_t m0 = (int16_t)(lo & 0xFFFF);
            int16_t m1 = (int16_t)(lo >> 16);
            int16_t m2 = (int16_t)(hi & 0xFFFF);
            int16_t m3 = (int16_t)(hi >> 16);
            int16_t mmax = m0;
            mmax = MAX(mmax, m1);
            mmax = MAX(mmax, m2);
            mmax = MAX(mmax, m3);
            max = (int8_t)mmax;
        }
        /* Scalar tail (also handles row_size < 4). */
        for (; col < row_size; ++col)
        {
            max = MAX(max, input[col]);
        }
#else
        for (col = 1; col < row_size; ++col)
        {
            max = MAX(max, input[col]);
        }
#endif

        int32_t diff = 0;
        int32_t sum = 0;

        for (col = 0; col < row_size; ++col)
        {
            diff = input[col] - max;
            if (diff >= diff_min)
            {
                sum += DIV_POW2(EXP_ON_NEG(MUL_SAT(diff * mask, mult)), ACCUM_BITS);
            }
        }

        const int32_t headroom = CLZ(sum);
        const int32_t shifted_scale = ONE_OVER1((sum > 0 ? sum << headroom : 0) - (1 << 31));
        int32_t bits_over_unit;

        if (int16_output)
        {
            int16_t *output_s16 = (int16_t *)output + row_idx * row_size;

            bits_over_unit = ACCUM_BITS - headroom + 15;

            for (col = 0; col < row_size; ++col)
            {
                diff = input[col] - max;

                if (diff >= diff_min)
                {
                    const int32_t res =
                        DIV_POW2(MUL_SAT(shifted_scale, EXP_ON_NEG(MUL_SAT(diff * mask, mult))), bits_over_unit) +
                        NN_Q15_MIN;
                    output_s16[col] = (int16_t)CLAMP(res, (int32_t)NN_Q15_MAX, (int32_t)NN_Q15_MIN);
                }
                else
                {
                    output_s16[col] = NN_Q15_MIN;
                }
            }
        }
        else
        {
            int8_t *output_s8 = (int8_t *)output + row_idx * row_size;

            bits_over_unit = ACCUM_BITS - headroom + 23;

            for (col = 0; col < row_size; ++col)
            {
                diff = input[col] - max;
                if (diff >= diff_min)
                {
                    const int32_t res =
                        DIV_POW2(MUL_SAT(shifted_scale, EXP_ON_NEG(MUL_SAT(diff * mask, mult))), bits_over_unit) +
                        NN_Q7_MIN;
                    output_s8[col] = (int8_t)CLAMP(res, (int32_t)NN_Q7_MAX, (int32_t)NN_Q7_MIN);
                }
                else
                {
                    output_s8[col] = NN_Q7_MIN;
                }
            }
        }

        input += row_size;
    }
}

/**
 * @} end of Doxygen group
 */
