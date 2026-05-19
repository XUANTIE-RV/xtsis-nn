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

void relu_q7_basic_riscv_relu_q7(void)
{
    int8_t data[] = {-128, -7, -1, 0, 1, 17, 64, 127};
    const int8_t expected[] = {0, 0, 0, 0, 1, 17, 64, 127};

    riscv_relu_q7(data, (uint16_t)(sizeof(data) / sizeof(data[0])));

    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, data, sizeof(data) / sizeof(data[0]));
}

void relu_q7_tail_riscv_relu_q7(void)
{
    int8_t data[] = {3, -3, 4, -4, 5};
    const int8_t expected[] = {3, 0, 4, 0, 5};

    riscv_relu_q7(data, (uint16_t)(sizeof(data) / sizeof(data[0])));

    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, data, sizeof(data) / sizeof(data[0]));
}
