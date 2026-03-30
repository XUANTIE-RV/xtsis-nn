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

void concatenation_s8_x_basic_riscv_concatenation_s8_x(void)
{
    const int8_t input[] = {1, 2, 3, 4, 5, 6, 7, 8};
    int8_t output[] = {
        -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1};
    const int8_t expected[] = {
        -1, 1, 2, -1, -1,
        -1, 3, 4, -1, -1,
        -1, 5, 6, -1, -1,
        -1, 7, 8, -1, -1};

    riscv_concatenation_s8_x(input, 2, 2, 1, 2, output, 5, 1);

    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, output, sizeof(output) / sizeof(output[0]));
}

void concatenation_s8_x_zero_iterations_riscv_concatenation_s8_x(void)
{
    const int8_t input[] = {9, 8};
    int8_t output[] = {4, 4, 4, 4, 4, 4, 4, 4};
    const int8_t expected[] = {4, 4, 4, 4, 4, 4, 4, 4};

    riscv_concatenation_s8_x(input, 2, 0, 1, 3, output, 4, 2);

    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, output, sizeof(output) / sizeof(output[0]));
}
