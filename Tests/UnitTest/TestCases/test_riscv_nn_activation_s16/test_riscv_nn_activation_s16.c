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

#include "../Utils/validate.h"
#include "riscv_nnfunctions.h"
#include "unity.h"

void sigmoid_l0_riscv_nn_activation_s16(void)
{
    const int16_t input[] = {-32768, -12345, -1024, -1, 0, 1, 1024, 12345, 32767};
    const int16_t expected[] = {11, 1534, 14346, 16382, 16384, 16386, 18422, 31234, 32757};
    int16_t output[sizeof(input) / sizeof(input[0])] = {0};

    const riscv_xtsis_nn_status result = riscv_nn_activation_s16(
        input, output, (int32_t)(sizeof(input) / sizeof(input[0])), 0, RISCV_SIGMOID);

    TEST_ASSERT_EQUAL(RISCV_XTSIS_NN_SUCCESS, result);
    TEST_ASSERT_TRUE(validate_s16(output, expected, (int32_t)(sizeof(expected) / sizeof(expected[0]))));
}

void sigmoid_l1_riscv_nn_activation_s16(void)
{
    const int16_t input[] = {-30000, -4096, -256, 0, 256, 4096, 30000};
    const int16_t expected[] = {1, 3906, 15361, 16384, 17407, 28862, 32767};
    int16_t output[sizeof(input) / sizeof(input[0])] = {0};

    const riscv_xtsis_nn_status result = riscv_nn_activation_s16(
        input, output, (int32_t)(sizeof(input) / sizeof(input[0])), 1, RISCV_SIGMOID);

    TEST_ASSERT_EQUAL(RISCV_XTSIS_NN_SUCCESS, result);
    TEST_ASSERT_TRUE(validate_s16(output, expected, (int32_t)(sizeof(expected) / sizeof(expected[0]))));
}

void tanh_l0_riscv_nn_activation_s16(void)
{
    const int16_t input[] = {-20000, -8192, -512, -7, 0, 7, 512, 8192, 20000};
    const int16_t expected[] = {-32764, -31589, -4075, -56, 0, 56, 4075, 31589, 32764};
    int16_t output[sizeof(input) / sizeof(input[0])] = {0};

    const riscv_xtsis_nn_status result =
        riscv_nn_activation_s16(input, output, (int32_t)(sizeof(input) / sizeof(input[0])), 0, RISCV_TANH);

    TEST_ASSERT_EQUAL(RISCV_XTSIS_NN_SUCCESS, result);
    TEST_ASSERT_TRUE(validate_s16(output, expected, (int32_t)(sizeof(expected) / sizeof(expected[0]))));
}

void tanh_lm1_riscv_nn_activation_s16(void)
{
    const int16_t input[] = {-16384, -2048, -128, 0, 128, 2048, 16384};
    const int16_t expected[] = {-31589, -8026, -512, 0, 512, 8026, 31589};
    int16_t output[sizeof(input) / sizeof(input[0])] = {0};

    const riscv_xtsis_nn_status result =
        riscv_nn_activation_s16(input, output, (int32_t)(sizeof(input) / sizeof(input[0])), -1, RISCV_TANH);

    TEST_ASSERT_EQUAL(RISCV_XTSIS_NN_SUCCESS, result);
    TEST_ASSERT_TRUE(validate_s16(output, expected, (int32_t)(sizeof(expected) / sizeof(expected[0]))));
}

void zero_length_riscv_nn_activation_s16(void)
{
    const int16_t input[] = {1234};
    int16_t output[] = {5678};

    const riscv_xtsis_nn_status result = riscv_nn_activation_s16(input, output, 0, 0, RISCV_SIGMOID);

    TEST_ASSERT_EQUAL(RISCV_XTSIS_NN_SUCCESS, result);
    TEST_ASSERT_EQUAL_INT16(5678, output[0]);
}
