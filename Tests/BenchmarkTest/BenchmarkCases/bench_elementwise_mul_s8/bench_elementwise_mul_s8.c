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

#include "TestData/mul/test_data.h"

/* riscv_elementwise_mul_s8: per-element multiply of two int8 tensors with
 * separate input offsets and a single output requantization. */
static void bench_elementwise_mul_s8_mul(void)
{
    int8_t output[MUL_DST_SIZE];

    BENCH_RUN_SHAPE("elementwise_mul_s8_mul",
              "size=" STR(MUL_DST_SIZE),
              { (void)0; },
              {
                  riscv_elementwise_mul_s8(mul_input1,
                                           mul_input2,
                                           MUL_INPUT1_OFFSET,
                                           MUL_INPUT2_OFFSET,
                                           output,
                                           MUL_OUTPUT_OFFSET,
                                           MUL_OUTPUT_MULT,
                                           MUL_OUTPUT_SHIFT,
                                           MUL_OUT_ACTIVATION_MIN,
                                           MUL_OUT_ACTIVATION_MAX,
                                           MUL_DST_SIZE);
              },
              { (void)0; });
}

#define TYPICAL_MUL_S8_SIZE 8000

static int8_t typical_mul_s8_in1[TYPICAL_MUL_S8_SIZE];
static int8_t typical_mul_s8_in2[TYPICAL_MUL_S8_SIZE];
static int8_t typical_mul_s8_out[TYPICAL_MUL_S8_SIZE];

static void bench_elementwise_mul_s8_typical(void)
{
    for (int i = 0; i < TYPICAL_MUL_S8_SIZE; i++)
    {
        typical_mul_s8_in1[i] = (int8_t)(i % 9 - 4);
        typical_mul_s8_in2[i] = (int8_t)(i % 7 - 3);
    }

    BENCH_RUN_SHAPE("elementwise_mul_s8_typical",
                    "size=" STR(TYPICAL_MUL_S8_SIZE),
                    { (void)0; },
                    {
                        riscv_elementwise_mul_s8(typical_mul_s8_in1,
                                                 typical_mul_s8_in2,
                                                 128, 128,
                                                 typical_mul_s8_out,
                                                 -128, 1073741824, -8,
                                                 -128, 127,
                                                 TYPICAL_MUL_S8_SIZE);
                    },
                    { (void)0; });
}

int main(void)
{
    printf("xtsis-nn Benchmark: elementwise_mul_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_elementwise_mul_s8_mul();
    bench_elementwise_mul_s8_typical();
    return 0;
}
