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
#include <string.h>

#include "riscv_nnsupportfunctions.h"
#include "unity.h"

static void copy_row_offset_column_with_padding_s16(const int16_t *src,
                                                    int32_t num_col_a,
                                                    int32_t aligned_num_col_a,
                                                    int16_t *dst)
{
    int32_t col = 0;

    for (; col < num_col_a; col++)
    {
        dst[col] = src[col];
    }

    for (; col < aligned_num_col_a; col++)
    {
        dst[col] = 0;
    }
}

#if defined(RISCV_MATH_DSP)
static void copy_row_offset_column_unordered_s16(const int16_t *src,
                                                 int32_t num_col_a,
                                                 int32_t aligned_num_col_a,
                                                 int16_t *dst)
{
    int32_t col = 0;
    int32_t dst_idx = 0;

    for (; col + 3 < num_col_a; col += 4)
    {
        dst[dst_idx++] = src[col];
        dst[dst_idx++] = src[col + 2];
        dst[dst_idx++] = src[col + 1];
        dst[dst_idx++] = src[col + 3];
    }

    for (; col < num_col_a; col++)
    {
        dst[dst_idx++] = src[col];
    }

    for (; dst_idx < aligned_num_col_a; dst_idx++)
    {
        dst[dst_idx] = 0;
    }
}
#endif

static int8_t reference_row_offset_value(int32_t sum,
                                         int32_t out_mult,
                                         int32_t out_shift,
                                         int32_t out_offset,
                                         int16_t activation_min,
                                         int16_t activation_max)
{
    sum = riscv_nn_requantize(sum, out_mult, out_shift);
    sum += out_offset;
    sum = MAX(sum, activation_min);
    sum = MIN(sum, activation_max);

    return (int8_t)sum;
}

static void reference_mat_mult_kernel_row_offset_s8_s16(const int8_t *input_a,
                                                        const int16_t *input_b,
                                                        uint16_t output_ch,
                                                        const int32_t *out_shift,
                                                        const int32_t *out_mult,
                                                        int32_t out_offset,
                                                        int16_t activation_min,
                                                        int16_t activation_max,
                                                        int32_t num_col_a,
                                                        int32_t aligned_num_col_a,
                                                        const int32_t *output_bias,
                                                        int32_t row_address_offset,
                                                        int8_t *out)
{
    const int16_t *col_0 = input_b;
    const int16_t *col_1 = input_b + aligned_num_col_a;

    for (int32_t ch = 0; ch < output_ch; ch++)
    {
        int32_t acc_0 = output_bias ? output_bias[ch] : 0;
        int32_t acc_1 = acc_0;
        const int8_t *row = input_a + ch * num_col_a;

        for (int32_t col = 0; col < num_col_a; col++)
        {
            acc_0 += row[col] * col_0[col];
            acc_1 += row[col] * col_1[col];
        }

        out[ch] = reference_row_offset_value(acc_0,
                                             out_mult[ch],
                                             out_shift[ch],
                                             out_offset,
                                             activation_min,
                                             activation_max);
        out[row_address_offset + ch] = reference_row_offset_value(acc_1,
                                                                  out_mult[ch],
                                                                  out_shift[ch],
                                                                  out_offset,
                                                                  activation_min,
                                                                  activation_max);
    }
}

void mat_mult_kernel_row_offset_stride_riscv(void)
{
    const int8_t input_a[] = {
        1, -2, 3, -4, 5,
        -6, 7, -8, 9, -10,
        11, -12, 13, -14, 15,
    };
    const int16_t ordered_col_0[] = {2, -3, 4, -5, 6};
    const int16_t ordered_col_1[] = {-7, 8, -9, 10, -11};
    const int32_t output_bias[] = {140, -260, 320};
    const int32_t out_shift[] = {0, 0, 0};
    const int32_t out_mult[] = {INT32_MAX, INT32_MAX, INT32_MAX};
    int16_t reference_input_b[16] = {0};
    int16_t kernel_input_b[16] = {0};
    int8_t expected[10];
    int8_t output[10];

    memset(expected, 0x5A, sizeof(expected));
    memset(output, 0x5A, sizeof(output));

    copy_row_offset_column_with_padding_s16(ordered_col_0, 5, 8, reference_input_b);
    copy_row_offset_column_with_padding_s16(ordered_col_1, 5, 8, reference_input_b + 8);
#if defined(RISCV_MATH_DSP)
    copy_row_offset_column_unordered_s16(ordered_col_0, 5, 8, kernel_input_b);
    copy_row_offset_column_unordered_s16(ordered_col_1, 5, 8, kernel_input_b + 8);
#else
    copy_row_offset_column_with_padding_s16(ordered_col_0, 5, 8, kernel_input_b);
    copy_row_offset_column_with_padding_s16(ordered_col_1, 5, 8, kernel_input_b + 8);
#endif

    reference_mat_mult_kernel_row_offset_s8_s16(
        input_a, reference_input_b, 3, out_shift, out_mult, 3, -64, 63, 5, 8, output_bias, 5, expected);

    int8_t *out = riscv_nn_mat_mult_kernel_row_offset_s8_s16(
        input_a, kernel_input_b, 3, out_shift, out_mult, 3, -64, 63, 5, 8, output_bias, 5, output);

    TEST_ASSERT_EQUAL_PTR(output + 10, out);
    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, output, 10);
}

void mat_mult_kernel_row_offset_no_bias_riscv(void)
{
    const int8_t input_a[] = {
        4, -3, 2, -1,
        -5, 6, -7, 8,
    };
    const int16_t ordered_col_0[] = {3, -2, 1, 5};
    const int16_t ordered_col_1[] = {-4, 6, -8, 10};
    const int32_t out_shift[] = {0, 0};
    const int32_t out_mult[] = {INT32_MAX, INT32_MAX};
    int16_t reference_input_b[8] = {0};
    int16_t kernel_input_b[8] = {0};
    int8_t expected[8];
    int8_t output[8];

    memset(expected, (int8_t)0x33, sizeof(expected));
    memset(output, (int8_t)0x33, sizeof(output));

    copy_row_offset_column_with_padding_s16(ordered_col_0, 4, 4, reference_input_b);
    copy_row_offset_column_with_padding_s16(ordered_col_1, 4, 4, reference_input_b + 4);
#if defined(RISCV_MATH_DSP)
    copy_row_offset_column_unordered_s16(ordered_col_0, 4, 4, kernel_input_b);
    copy_row_offset_column_unordered_s16(ordered_col_1, 4, 4, kernel_input_b + 4);
#else
    copy_row_offset_column_with_padding_s16(ordered_col_0, 4, 4, kernel_input_b);
    copy_row_offset_column_with_padding_s16(ordered_col_1, 4, 4, kernel_input_b + 4);
#endif

    reference_mat_mult_kernel_row_offset_s8_s16(
        input_a, reference_input_b, 2, out_shift, out_mult, 0, -128, 127, 4, 4, NULL, 4, expected);

    int8_t *out = riscv_nn_mat_mult_kernel_row_offset_s8_s16(
        input_a, kernel_input_b, 2, out_shift, out_mult, 0, -128, 127, 4, 4, NULL, 4, output);

    TEST_ASSERT_EQUAL_PTR(output + 8, out);
    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, output, 8);
}
