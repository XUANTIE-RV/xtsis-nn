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

static void bench_concatenation_s8_w_basic(void)
{
    const int8_t input[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    int8_t output[24];

    BENCH_RUN_SHAPE("concatenation_s8_w_basic",
              "in=3x2x1x2",
              { (void)0; },
              { riscv_concatenation_s8_w(input, 3, 2, 1, 2, output, 1); },
              { (void)0; });
}

static void bench_concatenation_s8_w_tail(void)
{
    const int8_t input[] = {7, -3, 1, 5, -8};
    int8_t output[10];

    BENCH_RUN_SHAPE("concatenation_s8_w_tail",
              "in=5x1x1x1",
              { (void)0; },
              { riscv_concatenation_s8_w(input, 5, 1, 1, 1, output, 1); },
              { (void)0; });
}

static void bench_concatenation_s8_x_basic(void)
{
    const int8_t input[] = {1, 2, 3, 4, 5, 6, 7, 8};
    int8_t output[20];

    BENCH_RUN_SHAPE("concatenation_s8_x_basic",
              "in=2x2x1x2",
              { (void)0; },
              { riscv_concatenation_s8_x(input, 2, 2, 1, 2, output, 5, 1); },
              { (void)0; });
}

static void bench_concatenation_s8_y_basic(void)
{
    const int8_t input[] = {1, 2, 3, 4, 5, 6, 7, 8};
    int8_t output[16];

    BENCH_RUN_SHAPE("concatenation_s8_y_basic",
              "in=2x2x2x1",
              { (void)0; },
              { riscv_concatenation_s8_y(input, 2, 2, 2, 1, output, 4, 1); },
              { (void)0; });
}

static void bench_concatenation_s8_z_basic(void)
{
    const int8_t input[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    int8_t output[32];

    BENCH_RUN_SHAPE("concatenation_s8_z_basic",
              "in=2x2x2x2",
              { (void)0; },
              { riscv_concatenation_s8_z(input, 2, 2, 2, 2, output, 4, 1); },
              { (void)0; });
}

/* Typical: concat two 25x5x32 feature maps along Z (channel) -> 25x5x64 */
#define TYPICAL_CONCAT_X  25
#define TYPICAL_CONCAT_Y   5
#define TYPICAL_CONCAT_Z  32
#define TYPICAL_CONCAT_IN_SIZE  (TYPICAL_CONCAT_X * TYPICAL_CONCAT_Y * TYPICAL_CONCAT_Z)
#define TYPICAL_CONCAT_OUT_SIZE (TYPICAL_CONCAT_X * TYPICAL_CONCAT_Y * TYPICAL_CONCAT_Z * 2)

static int8_t typical_concat_input[TYPICAL_CONCAT_IN_SIZE];
static int8_t typical_concat_output[TYPICAL_CONCAT_OUT_SIZE];

static void bench_concatenation_s8_z_typical(void)
{
    for (int i = 0; i < TYPICAL_CONCAT_IN_SIZE; i++)
        typical_concat_input[i] = (int8_t)(i % 9 - 4);

    BENCH_RUN_SHAPE("concatenation_s8_z_typical",
                    "in=" STR(TYPICAL_CONCAT_X) "x" STR(TYPICAL_CONCAT_Y) "x" STR(TYPICAL_CONCAT_Z)
                    " out_z=" STR(TYPICAL_CONCAT_Z) "*2",
                    { (void)0; },
                    {
                        riscv_concatenation_s8_z(typical_concat_input,
                                                 TYPICAL_CONCAT_X, TYPICAL_CONCAT_Y,
                                                 TYPICAL_CONCAT_Z, 1,
                                                 typical_concat_output,
                                                 TYPICAL_CONCAT_Z * 2, 0);
                        riscv_concatenation_s8_z(typical_concat_input,
                                                 TYPICAL_CONCAT_X, TYPICAL_CONCAT_Y,
                                                 TYPICAL_CONCAT_Z, 1,
                                                 typical_concat_output,
                                                 TYPICAL_CONCAT_Z * 2, TYPICAL_CONCAT_Z);
                    },
                    { (void)0; });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: concatenation_s8 (w/x/y/z)\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_concatenation_s8_w_basic();
    bench_concatenation_s8_w_tail();
    bench_concatenation_s8_x_basic();
    bench_concatenation_s8_y_basic();
    bench_concatenation_s8_z_basic();
    bench_concatenation_s8_z_typical();
    return 0;
}
