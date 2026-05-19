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

#include "riscv_nnfunctions.h"
#include "unity.h"

void concatenation_s8_w_basic_riscv_concatenation_s8_w(void)
{
    const int8_t input[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    int8_t output[] = {
        -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1};
    const int8_t expected[] = {
        -1, -1, -1, -1, -1, -1,
        0, 1, 2, 3, 4, 5,
        6, 7, 8, 9, 10, 11,
        -1, -1, -1, -1, -1, -1};

    riscv_concatenation_s8_w(input, 3, 2, 1, 2, output, 1);

    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, output, sizeof(output) / sizeof(output[0]));
}

void concatenation_s8_w_tail_riscv_concatenation_s8_w(void)
{
    const int8_t input[] = {7, -3, 1, 5, -8};
    int8_t output[] = {9, 9, 9, 9, 9, 9, 9, 9, 9, 9};
    const int8_t expected[] = {9, 9, 9, 9, 9, 7, -3, 1, 5, -8};

    riscv_concatenation_s8_w(input, 5, 1, 1, 1, output, 1);

    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, output, sizeof(output) / sizeof(output[0]));
}

void concatenation_s8_w_zero_length_riscv_concatenation_s8_w(void)
{
    const int8_t input[] = {1, 2, 3};
    int8_t output[] = {4, 4, 4, 4, 4, 4};
    const int8_t expected[] = {4, 4, 4, 4, 4, 4};

    riscv_concatenation_s8_w(input, 3, 1, 1, 0, output, 1);

    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, output, sizeof(output) / sizeof(output[0]));
}
