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

#include "riscv_nnsupportfunctions.h"
#include "unity.h"

void s8_to_s16_unordered_blocks_riscv(void)
{
#if !defined(RISCV_MATH_DSP)
    TEST_IGNORE_MESSAGE("RISCV_MATH_DSP is required for riscv_s8_to_s16_unordered_with_offset");
    return;
#else
    const int8_t src[] = {1, 2, 3, 4, -5, -6, -7, -8};
    const int16_t expected[] = {11, 13, 12, 14, 5, 3, 4, 2};
    int16_t dst[8] = {0};

    riscv_s8_to_s16_unordered_with_offset(src, dst, 8, 10);

    TEST_ASSERT_EQUAL_INT16_ARRAY(expected, dst, 8);
#endif
}

void s8_to_s16_unordered_tail_riscv(void)
{
#if !defined(RISCV_MATH_DSP)
    TEST_IGNORE_MESSAGE("RISCV_MATH_DSP is required for riscv_s8_to_s16_unordered_with_offset");
    return;
#else
    const int8_t src[] = {9, -9, 4, -4, 1, -1};
    const int16_t expected[] = {7, 2, -11, -6, -1, -3};
    int16_t dst[6] = {0};

    riscv_s8_to_s16_unordered_with_offset(src, dst, 6, -2);

    TEST_ASSERT_EQUAL_INT16_ARRAY(expected, dst, 6);
#endif
}
