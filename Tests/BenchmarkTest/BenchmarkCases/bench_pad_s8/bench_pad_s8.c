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

#include "TestData/pad_int8_1/test_data.h"
#include "TestData/pad_int8_2/test_data.h"

static void bench_pad_s8_1(void)
{
    int8_t output[PAD_INT8_1_OUTPUT_SIZE];

    const xtsis_nn_dims input_size = {PAD_INT8_1_INPUT_N, PAD_INT8_1_INPUT_H, PAD_INT8_1_INPUT_W, PAD_INT8_1_INPUT_C};
    const xtsis_nn_dims pre_pad = {PAD_INT8_1_PRE_PAD_N, PAD_INT8_1_PRE_PAD_H,
                                   PAD_INT8_1_PRE_PAD_W, PAD_INT8_1_PRE_PAD_C};
    const xtsis_nn_dims post_pad = {PAD_INT8_1_POST_PAD_N, PAD_INT8_1_POST_PAD_H,
                                    PAD_INT8_1_POST_PAD_W, PAD_INT8_1_POST_PAD_C};

    BENCH_RUN_SHAPE("pad_s8_1",
              "in=" STR(PAD_INT8_1_INPUT_W) "x" STR(PAD_INT8_1_INPUT_H) "x" STR(PAD_INT8_1_INPUT_C),
              { (void)0; },
              {
                  riscv_pad_s8(pad_int8_1_input_tensor, output, PAD_INT8_1_PAD_VALUE,
                               &input_size, &pre_pad, &post_pad);
              },
              { (void)0; });
}

static void bench_pad_s8_2(void)
{
    int8_t output[PAD_INT8_2_OUTPUT_SIZE];

    const xtsis_nn_dims input_size = {PAD_INT8_2_INPUT_N, PAD_INT8_2_INPUT_H, PAD_INT8_2_INPUT_W, PAD_INT8_2_INPUT_C};
    const xtsis_nn_dims pre_pad = {PAD_INT8_2_PRE_PAD_N, PAD_INT8_2_PRE_PAD_H,
                                   PAD_INT8_2_PRE_PAD_W, PAD_INT8_2_PRE_PAD_C};
    const xtsis_nn_dims post_pad = {PAD_INT8_2_POST_PAD_N, PAD_INT8_2_POST_PAD_H,
                                    PAD_INT8_2_POST_PAD_W, PAD_INT8_2_POST_PAD_C};

    BENCH_RUN_SHAPE("pad_s8_2",
              "in=" STR(PAD_INT8_2_INPUT_W) "x" STR(PAD_INT8_2_INPUT_H) "x" STR(PAD_INT8_2_INPUT_C),
              { (void)0; },
              {
                  riscv_pad_s8(pad_int8_2_input_tensor, output, PAD_INT8_2_PAD_VALUE,
                               &input_size, &pre_pad, &post_pad);
              },
              { (void)0; });
}

/* Typical pad: in=25x5x64, pad 1 on H/W -> out=27x7x64 */
#define TYPICAL_PAD_INPUT_W  25
#define TYPICAL_PAD_INPUT_H   5
#define TYPICAL_PAD_INPUT_C  64
#define TYPICAL_PAD_OUTPUT_W 27
#define TYPICAL_PAD_OUTPUT_H  7

static int8_t typical_pad_input[TYPICAL_PAD_INPUT_W * TYPICAL_PAD_INPUT_H * TYPICAL_PAD_INPUT_C];
static int8_t typical_pad_output[TYPICAL_PAD_OUTPUT_W * TYPICAL_PAD_OUTPUT_H * TYPICAL_PAD_INPUT_C];

static void bench_pad_s8_typical(void)
{
    const int in_size = TYPICAL_PAD_INPUT_W * TYPICAL_PAD_INPUT_H * TYPICAL_PAD_INPUT_C;
    for (int i = 0; i < in_size; i++)
        typical_pad_input[i] = (int8_t)(i % 9 - 4);

    const xtsis_nn_dims input_size = {1, TYPICAL_PAD_INPUT_H, TYPICAL_PAD_INPUT_W, TYPICAL_PAD_INPUT_C};
    const xtsis_nn_dims pre_pad  = {0, 1, 1, 0};
    const xtsis_nn_dims post_pad = {0, 1, 1, 0};

    BENCH_RUN_SHAPE("pad_s8_typical",
                    "in=" STR(TYPICAL_PAD_INPUT_W) "x" STR(TYPICAL_PAD_INPUT_H) "x" STR(TYPICAL_PAD_INPUT_C)
                    " out=" STR(TYPICAL_PAD_OUTPUT_W) "x" STR(TYPICAL_PAD_OUTPUT_H) "x" STR(TYPICAL_PAD_INPUT_C),
                    { (void)0; },
                    {
                        riscv_pad_s8(typical_pad_input, typical_pad_output, 0,
                                     &input_size, &pre_pad, &post_pad);
                    },
                    { (void)0; });
}

int main(void)
{
    printf("xtsis-nn Benchmark: pad_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_pad_s8_1();
    bench_pad_s8_2();
    bench_pad_s8_typical();
    return 0;
}
