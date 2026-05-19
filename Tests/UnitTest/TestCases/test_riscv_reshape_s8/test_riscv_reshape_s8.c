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

#include "../TestData/reshape_int8_1/test_data.h"
#include "../TestData/reshape_int8_2/test_data.h"
#include "../Utils/validate.h"
#include "riscv_nnfunctions.h"
#include "unity.h"

void reshape_int8_1_riscv_reshape_s8(void)
{
    int8_t output[RESHAPE_INT8_1_TOTAL_SIZE] = {0};

    riscv_reshape_s8(reshape_int8_1_input_tensor, output, RESHAPE_INT8_1_TOTAL_SIZE);

    TEST_ASSERT_TRUE(validate(output, reshape_int8_1_output, RESHAPE_INT8_1_TOTAL_SIZE));
}

void reshape_int8_2_riscv_reshape_s8(void)
{
    int8_t output[RESHAPE_INT8_2_TOTAL_SIZE] = {0};

    riscv_reshape_s8(reshape_int8_2_input_tensor, output, RESHAPE_INT8_2_TOTAL_SIZE);

    TEST_ASSERT_TRUE(validate(output, reshape_int8_2_output, RESHAPE_INT8_2_TOTAL_SIZE));
}
