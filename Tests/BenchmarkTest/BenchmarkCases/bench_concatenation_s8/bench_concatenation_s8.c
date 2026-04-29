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
    return 0;
}
