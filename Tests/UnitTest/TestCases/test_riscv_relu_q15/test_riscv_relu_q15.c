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

void relu_q15_basic_riscv_relu_q15(void)
{
    int16_t data[] = {-32768, -1234, -1, 0, 1, 1234, 16384, 32767};
    const int16_t expected[] = {0, 0, 0, 0, 1, 1234, 16384, 32767};

    riscv_relu_q15(data, (uint16_t)(sizeof(data) / sizeof(data[0])));

    TEST_ASSERT_EQUAL_INT16_ARRAY(expected, data, sizeof(data) / sizeof(data[0]));
}

void relu_q15_tail_riscv_relu_q15(void)
{
    int16_t data[] = {300, -300, -1};
    const int16_t expected[] = {300, 0, 0};

    riscv_relu_q15(data, (uint16_t)(sizeof(data) / sizeof(data[0])));

    TEST_ASSERT_EQUAL_INT16_ARRAY(expected, data, sizeof(data) / sizeof(data[0]));
}

void relu_q15_zero_length_riscv_relu_q15(void)
{
    int16_t data[] = {-17};
    const int16_t expected[] = {-17};

    riscv_relu_q15(data, 0);

    TEST_ASSERT_EQUAL_INT16_ARRAY(expected, data, sizeof(data) / sizeof(data[0]));
}
