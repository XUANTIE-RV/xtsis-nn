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

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <riscv_nnfunctions.h>

#include "bench_framework.h"

#include "TestData/add/test_data.h"

/* riscv_elementwise_add_s8: per-element saturating add of two int8 tensors
 * with separate quantization for each input and the output. */
static void bench_elementwise_add_s8_add(void)
{
    int8_t output[ADD_DST_SIZE];

    BENCH_RUN_SHAPE("elementwise_add_s8_add",
              "size=" STR(ADD_DST_SIZE),
              { (void)0; },
              {
                  riscv_elementwise_add_s8(add_input1,
                                           add_input2,
                                           ADD_INPUT1_OFFSET,
                                           ADD_INPUT1_MULT,
                                           ADD_INPUT1_SHIFT,
                                           ADD_INPUT2_OFFSET,
                                           ADD_INPUT2_MULT,
                                           ADD_INPUT2_SHIFT,
                                           ADD_LEFT_SHIFT,
                                           output,
                                           ADD_OUTPUT_OFFSET,
                                           ADD_OUTPUT_MULT,
                                           ADD_OUTPUT_SHIFT,
                                           ADD_OUT_ACTIVATION_MIN,
                                           ADD_OUT_ACTIVATION_MAX,
                                           ADD_DST_SIZE);
              },
              { (void)0; });
}

#define TYPICAL_ADD_S8_SIZE 8000

static int8_t typical_add_s8_in1[TYPICAL_ADD_S8_SIZE];
static int8_t typical_add_s8_in2[TYPICAL_ADD_S8_SIZE];
static int8_t typical_add_s8_out[TYPICAL_ADD_S8_SIZE];

static void bench_elementwise_add_s8_typical(void)
{
    for (int i = 0; i < TYPICAL_ADD_S8_SIZE; i++)
    {
        typical_add_s8_in1[i] = (int8_t)(i % 9 - 4);
        typical_add_s8_in2[i] = (int8_t)(i % 7 - 3);
    }

    BENCH_RUN_SHAPE("elementwise_add_s8_typical",
                    "size=" STR(TYPICAL_ADD_S8_SIZE),
                    { (void)0; },
                    {
                        riscv_elementwise_add_s8(typical_add_s8_in1,
                                                 typical_add_s8_in2,
                                                 128, 1073741824, -8,
                                                 128, 1073741824, -8,
                                                 15,
                                                 typical_add_s8_out,
                                                 -128, 1073741824, -8,
                                                 -128, 127,
                                                 TYPICAL_ADD_S8_SIZE);
                    },
                    { (void)0; });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: elementwise_add_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_elementwise_add_s8_add();
    bench_elementwise_add_s8_typical();
    return 0;
}
