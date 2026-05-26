/*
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

#include <stdlib.h>
#include <string.h>

#include <riscv_nnfunctions.h>

#include "bench_framework.h"

#include "TestData/reshape_int8_1/test_data.h"
#include "TestData/reshape_int8_2/test_data.h"

static void bench_reshape_s8_1(void)
{
    int8_t output[RESHAPE_INT8_1_TOTAL_SIZE];

    BENCH_RUN_SHAPE("reshape_s8_1",
                    "size=" STR(RESHAPE_INT8_1_TOTAL_SIZE),
                    { (void)0; },
                    {
                        riscv_reshape_s8(reshape_int8_1_input_tensor, output,
                                         RESHAPE_INT8_1_TOTAL_SIZE);
                    },
                    { (void)0; });
}

static void bench_reshape_s8_2(void)
{
    int8_t output[RESHAPE_INT8_2_TOTAL_SIZE];

    BENCH_RUN_SHAPE("reshape_s8_2",
                    "size=" STR(RESHAPE_INT8_2_TOTAL_SIZE),
                    { (void)0; },
                    {
                        riscv_reshape_s8(reshape_int8_2_input_tensor, output,
                                         RESHAPE_INT8_2_TOTAL_SIZE);
                    },
                    { (void)0; });
}

#define TYPICAL_RESHAPE_SIZE 8000

static int8_t typical_reshape_input[TYPICAL_RESHAPE_SIZE];
static int8_t typical_reshape_output[TYPICAL_RESHAPE_SIZE];

static void bench_reshape_s8_typical(void)
{
    for (int i = 0; i < TYPICAL_RESHAPE_SIZE; i++)
        typical_reshape_input[i] = (int8_t)(i & 0x7F);

    BENCH_RUN_SHAPE("reshape_s8_typical",
                    "size=" STR(TYPICAL_RESHAPE_SIZE),
                    { (void)0; },
                    {
                        riscv_reshape_s8(typical_reshape_input, typical_reshape_output,
                                         TYPICAL_RESHAPE_SIZE);
                    },
                    { (void)0; });
}

int main(void)
{
    printf("xtsis-nn Benchmark: reshape_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_reshape_s8_1();
    bench_reshape_s8_2();
    bench_reshape_s8_typical();
    return 0;
}
