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

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"
#include "unity.h"

#include "../TestData/mul_acc_s16/test_data.h"
#include "../TestData/mul_acc_s16_spill/test_data.h"
#include "../Utils/validate.h"

void riscv_elementwise_mul_acc_s16_test(void)
{
    const riscv_cmsis_nn_status expected = RISCV_CMSIS_NN_SUCCESS;
    // 添加大小检查以防止栈溢出
    #define MAX_STACK_BUFFER_SIZE 4096
    #if MUL_ACC_S16_DST_SIZE > MAX_STACK_BUFFER_SIZE
    #error "MUL_ACC_S16_DST_SIZE is too large for stack allocation"
    #endif
    int16_t output[MUL_ACC_S16_DST_SIZE];

    for (int i = 0; i < MUL_ACC_S16_DST_SIZE; i++)
    {
        output[i] = mul_acc_s16_output_init[i];
    }

    riscv_cmsis_nn_status result = riscv_elementwise_mul_acc_s16(mul_acc_s16_input1,
                                                                 mul_acc_s16_input2,
                                                                 MUL_ACC_S16_INPUT1_OFFSET,
                                                                 MUL_ACC_S16_INPUT2_OFFSET,
                                                                 output,
                                                                 MUL_ACC_S16_OUTPUT_OFFSET,
                                                                 MUL_ACC_S16_OUTPUT_MULT,
                                                                 MUL_ACC_S16_OUTPUT_SHIFT,
                                                                 MUL_ACC_S16_OUT_ACTIVATION_MIN,
                                                                 MUL_ACC_S16_OUT_ACTIVATION_MAX,
                                                                 MUL_ACC_S16_DST_SIZE);

    TEST_ASSERT_EQUAL(expected, result);
    TEST_ASSERT_TRUE(validate_s16(output, mul_acc_s16_output_ref, MUL_ACC_S16_DST_SIZE));
}

void riscv_elementwise_mul_acc_s16_spill_test(void)
{
    const riscv_cmsis_nn_status expected = RISCV_CMSIS_NN_SUCCESS;
    int16_t output[MUL_ACC_S16_SPILL_DST_SIZE];

    for (int i = 0; i < MUL_ACC_S16_SPILL_DST_SIZE; i++)
    {
        output[i] = mul_acc_s16_spill_output_init[i];
    }

    riscv_cmsis_nn_status result = riscv_elementwise_mul_acc_s16(mul_acc_s16_spill_input1,
                                                                 mul_acc_s16_spill_input2,
                                                                 MUL_ACC_S16_SPILL_INPUT1_OFFSET,
                                                                 MUL_ACC_S16_SPILL_INPUT2_OFFSET,
                                                                 output,
                                                                 MUL_ACC_S16_SPILL_OUTPUT_OFFSET,
                                                                 MUL_ACC_S16_SPILL_OUTPUT_MULT,
                                                                 MUL_ACC_S16_SPILL_OUTPUT_SHIFT,
                                                                 MUL_ACC_S16_SPILL_OUT_ACTIVATION_MIN,
                                                                 MUL_ACC_S16_SPILL_OUT_ACTIVATION_MAX,
                                                                 MUL_ACC_S16_SPILL_DST_SIZE);

    TEST_ASSERT_EQUAL(expected, result);
    TEST_ASSERT_TRUE(validate_s16(output, mul_acc_s16_spill_output_ref, MUL_ACC_S16_SPILL_DST_SIZE));
}
