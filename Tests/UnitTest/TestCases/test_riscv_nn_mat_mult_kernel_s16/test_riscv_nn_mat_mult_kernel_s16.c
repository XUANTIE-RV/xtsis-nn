/*
 * SPDX-FileCopyrightText: Copyright 2010-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

#include "riscv_nnsupportfunctions.h"
#include "unity.h"

static void reference_mat_mult_kernel_s16(const int8_t *input_a,
                                          const int16_t *input_b,
                                          int32_t output_ch,
                                          const int32_t *out_shift,
                                          const int32_t *out_mult,
                                          int32_t activation_min,
                                          int32_t activation_max,
                                          int32_t num_col_a,
                                          const cmsis_nn_bias_data *bias_data,
                                          int16_t *out)
{
    const int64_t *bias_s64 = (const int64_t *)bias_data->data;
    const int32_t *bias_s32 = (const int32_t *)bias_data->data;
    int16_t *out_1 = out + output_ch;

    for (int32_t ch = 0; ch < output_ch; ch++)
    {
        const int8_t *row = input_a + ch * num_col_a;
        const int16_t *col_0 = input_b;
        const int16_t *col_1 = input_b + num_col_a;
        int64_t acc_0 = 0;
        int64_t acc_1 = 0;

        for (int32_t col = 0; col < num_col_a; col++)
        {
            acc_0 += row[col] * col_0[col];
            acc_1 += row[col] * col_1[col];
        }

        int32_t res_0;
        int32_t res_1;
        if (bias_data->is_int32_bias)
        {
            if (bias_s32)
            {
                acc_0 += bias_s32[ch];
                acc_1 += bias_s32[ch];
            }

            res_0 = riscv_nn_requantize((int32_t)acc_0, out_mult[ch], out_shift[ch]);
            res_1 = riscv_nn_requantize((int32_t)acc_1, out_mult[ch], out_shift[ch]);
        }
        else
        {
            if (bias_s64)
            {
                acc_0 += bias_s64[ch];
                acc_1 += bias_s64[ch];
            }

            const int32_t reduced_multiplier = REDUCE_MULTIPLIER(out_mult[ch]);
            res_0 = riscv_nn_requantize_s64(acc_0, reduced_multiplier, out_shift[ch]);
            res_1 = riscv_nn_requantize_s64(acc_1, reduced_multiplier, out_shift[ch]);
        }

        res_0 = MAX(res_0, activation_min);
        res_0 = MIN(res_0, activation_max);
        res_1 = MAX(res_1, activation_min);
        res_1 = MIN(res_1, activation_max);

        out[ch] = (int16_t)res_0;
        out_1[ch] = (int16_t)res_1;
    }
}

void mat_mult_kernel_s16_int32_bias_even_riscv(void)
{
    const int8_t input_a[] = {
        4, -3, 2, -1, 5,
        -6, 7, -8, 9, -10,
    };
    const int16_t input_b[] = {
        3, -2, 1, 5, -4,
        -7, 8, -9, 10, -11,
    };
    const int32_t out_shift[] = {0, 0};
    const int32_t out_mult[] = {INT32_MAX, INT32_MAX};
    const int32_t bias[] = {120, -180};
    const cmsis_nn_bias_data bias_data = {
        .data = bias,
        .is_int32_bias = true,
    };
    int16_t expected[4] = {0};
    int16_t output[4] = {0};

    reference_mat_mult_kernel_s16(
        input_a, input_b, 2, out_shift, out_mult, -250, 250, 5, &bias_data, expected);

    int16_t *out = riscv_nn_mat_mult_kernel_s16(
        input_a, input_b, 2, out_shift, out_mult, -250, 250, 5, &bias_data, output);

    TEST_ASSERT_EQUAL_PTR(output + 4, out);
    TEST_ASSERT_EQUAL_INT16_ARRAY(expected, output, 4);
}

void mat_mult_kernel_s16_int64_bias_odd_riscv(void)
{
    enum
    {
        output_ch = 3,
        num_col_a = 12
    };
    int8_t input_a[output_ch * num_col_a];
    int16_t input_b[num_col_a * 2];
    const int32_t out_shift[] = {0, 0, 0};
    const int32_t out_mult[] = {INT32_MAX, INT32_MAX, INT32_MAX};
    const int64_t bias[] = {8000, -12000, 6000};
    const cmsis_nn_bias_data bias_data = {
        .data = bias,
        .is_int32_bias = false,
    };
    int16_t expected[output_ch * 2];
    int16_t output[output_ch * 2];

    for (int32_t row = 0; row < output_ch; row++)
    {
        for (int32_t col = 0; col < num_col_a; col++)
        {
            input_a[row * num_col_a + col] = (int8_t)((row * 13 + col * 5) % 17 - 8);
        }
    }

    for (int32_t col = 0; col < num_col_a; col++)
    {
        input_b[col] = (int16_t)((col * 9) % 23 - 11);
        input_b[num_col_a + col] = (int16_t)((col * 7) % 19 - 9);
    }

    reference_mat_mult_kernel_s16(
        input_a, input_b, output_ch, out_shift, out_mult, -20000, 20000, num_col_a, &bias_data, expected);

    int16_t *out = riscv_nn_mat_mult_kernel_s16(
        input_a, input_b, output_ch, out_shift, out_mult, -20000, 20000, num_col_a, &bias_data, output);

    TEST_ASSERT_EQUAL_PTR(output + (output_ch * 2), out);
    TEST_ASSERT_EQUAL_INT16_ARRAY(expected, output, output_ch * 2);
}
