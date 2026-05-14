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

/* riscv_relu_q7: SIMD vmax is unconditional; timing is independent of data values across iterations */

static void bench_relu_q7_basic(void)
{
    int8_t data[] = {-128, -7, -1, 0, 1, 17, 64, 127};

    BENCH_RUN_SHAPE("relu_q7_basic",
              "size=8",
              { (void)0; },
              { riscv_relu_q7(data, 8); },
              { (void)0; });
}

static void bench_relu_q7_tail(void)
{
    int8_t data[] = {3, -3, 4, -4, 5};

    BENCH_RUN_SHAPE("relu_q7_tail",
              "size=5",
              { (void)0; },
              { riscv_relu_q7(data, 5); },
              { (void)0; });
}

static void bench_relu_q15_basic(void)
{
    int16_t data[] = {-32768, -1234, -1, 0, 1, 1234, 16384, 32767};

    BENCH_RUN_SHAPE("relu_q15_basic",
              "size=8",
              { (void)0; },
              { riscv_relu_q15(data, 8); },
              { (void)0; });
}

static void bench_relu_q15_tail(void)
{
    int16_t data[] = {300, -300, -1};

    BENCH_RUN_SHAPE("relu_q15_tail",
              "size=3",
              { (void)0; },
              { riscv_relu_q15(data, 3); },
              { (void)0; });
}

static void bench_relu6_s8_basic(void)
{
    int8_t data[] = {-128, -7, -1, 0, 1, 5, 6, 7, 64, 127};

    BENCH_RUN_SHAPE("relu6_s8_basic",
              "size=10",
              { (void)0; },
              { riscv_relu6_s8(data, 10); },
              { (void)0; });
}

static void bench_relu6_s8_tail(void)
{
    int8_t data[] = {6, 7, -3, 4, 9};

    BENCH_RUN_SHAPE("relu6_s8_tail",
              "size=5",
              { (void)0; },
              { riscv_relu6_s8(data, 5); },
              { (void)0; });
}

#define TYPICAL_RELU_SIZE 8000

static int8_t  typical_relu_q7_data[TYPICAL_RELU_SIZE];
static int16_t typical_relu_q15_data[TYPICAL_RELU_SIZE];

static void bench_relu_q7_typical(void)
{
    for (int i = 0; i < TYPICAL_RELU_SIZE; i++)
        typical_relu_q7_data[i] = (int8_t)(i % 256 - 128);

    BENCH_RUN_SHAPE("relu_q7_typical",
                    "size=" STR(TYPICAL_RELU_SIZE),
                    { (void)0; },
                    { riscv_relu_q7(typical_relu_q7_data, TYPICAL_RELU_SIZE); },
                    { (void)0; });
}

static void bench_relu_q15_typical(void)
{
    for (int i = 0; i < TYPICAL_RELU_SIZE; i++)
        typical_relu_q15_data[i] = (int16_t)((i * 1031) % 65536 - 32768);

    BENCH_RUN_SHAPE("relu_q15_typical",
                    "size=" STR(TYPICAL_RELU_SIZE),
                    { (void)0; },
                    { riscv_relu_q15(typical_relu_q15_data, TYPICAL_RELU_SIZE); },
                    { (void)0; });
}

static void bench_relu6_s8_typical(void)
{
    for (int i = 0; i < TYPICAL_RELU_SIZE; i++)
        typical_relu_q7_data[i] = (int8_t)(i % 256 - 128);

    BENCH_RUN_SHAPE("relu6_s8_typical",
                    "size=" STR(TYPICAL_RELU_SIZE),
                    { (void)0; },
                    { riscv_relu6_s8(typical_relu_q7_data, TYPICAL_RELU_SIZE); },
                    { (void)0; });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: relu_q7, relu_q15, relu6_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_relu_q7_basic();
    bench_relu_q7_tail();
    bench_relu_q15_basic();
    bench_relu_q15_tail();
    bench_relu6_s8_basic();
    bench_relu6_s8_tail();
    bench_relu_q7_typical();
    bench_relu_q15_typical();
    bench_relu6_s8_typical();
    return 0;
}
