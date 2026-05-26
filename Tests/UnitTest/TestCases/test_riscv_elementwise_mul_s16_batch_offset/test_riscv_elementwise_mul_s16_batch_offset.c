/*
 * Copyright (C) 2022 Arm Limited or its affiliates.
 * Copyright 2024-2026 C-SKY Microsystems Co., Ltd. All rights reserved.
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

#include "../Utils/validate.h"

static const int16_t mul_s16_batch_offset_input1[] = {1, -2, 100, -200, 300};
static const int16_t mul_s16_batch_offset_input2[] = {3, 4, -5, 200, 200};
static const int16_t mul_s16_batch_offset_output_ref[] = {3, -8, -500, -32768, 32767};

static const int16_t mul_s16_batch_offset_strided_input1[] = {1, 3, -2, 5, 2, -3, 4, -3};
static const int16_t mul_s16_batch_offset_strided_input2[] = {2, -1, -2, -1, 3, 2, -2, 3};
static const int16_t mul_s16_batch_offset_strided_output_ref[] = {2,   -3,  4,   -5, 1234, 1234, 1234, 1234,
                                                                  6,   -6,  -8,  -9, 1234, 1234, 1234, 1234};

void basic_riscv_elementwise_mul_s16_batch_offset(void)
{
    const riscv_xtsis_nn_status expected = RISCV_XTSIS_NN_SUCCESS;
    int16_t output[sizeof(mul_s16_batch_offset_output_ref) / sizeof(mul_s16_batch_offset_output_ref[0])] = {0};

    const riscv_xtsis_nn_status result = riscv_elementwise_mul_s16_batch_offset(mul_s16_batch_offset_input1,
                                                                                 mul_s16_batch_offset_input2,
                                                                                 output,
                                                                                 0,
                                                                                 0x7fffffff,
                                                                                 0,
                                                                                 5,
                                                                                 1,
                                                                                 1);

    TEST_ASSERT_EQUAL(expected, result);
    TEST_ASSERT_TRUE(validate_s16(output,
                                  mul_s16_batch_offset_output_ref,
                                  sizeof(output) / sizeof(output[0])));
}

void strided_riscv_elementwise_mul_s16_batch_offset(void)
{
    const riscv_xtsis_nn_status expected = RISCV_XTSIS_NN_SUCCESS;
    int16_t output[sizeof(mul_s16_batch_offset_strided_output_ref) /
                   sizeof(mul_s16_batch_offset_strided_output_ref[0])] = {0};

    for (int i = 0; i < (int)(sizeof(output) / sizeof(output[0])); i++)
    {
        output[i] = 1234;
    }

    const riscv_xtsis_nn_status result =
        riscv_elementwise_mul_s16_batch_offset(mul_s16_batch_offset_strided_input1,
                                               mul_s16_batch_offset_strided_input2,
                                               output,
                                               0,
                                               0x7fffffff,
                                               0,
                                               4,
                                               2,
                                               2);

    TEST_ASSERT_EQUAL(expected, result);
    TEST_ASSERT_TRUE(validate_s16(output,
                                  mul_s16_batch_offset_strided_output_ref,
                                  sizeof(output) / sizeof(output[0])));
}
