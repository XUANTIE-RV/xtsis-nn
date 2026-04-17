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

    const cmsis_nn_dims input_size = {PAD_INT8_1_INPUT_N, PAD_INT8_1_INPUT_H, PAD_INT8_1_INPUT_W, PAD_INT8_1_INPUT_C};
    const cmsis_nn_dims pre_pad = {PAD_INT8_1_PRE_PAD_N, PAD_INT8_1_PRE_PAD_H,
                                   PAD_INT8_1_PRE_PAD_W, PAD_INT8_1_PRE_PAD_C};
    const cmsis_nn_dims post_pad = {PAD_INT8_1_POST_PAD_N, PAD_INT8_1_POST_PAD_H,
                                    PAD_INT8_1_POST_PAD_W, PAD_INT8_1_POST_PAD_C};

    BENCH_RUN("pad_s8_1",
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

    const cmsis_nn_dims input_size = {PAD_INT8_2_INPUT_N, PAD_INT8_2_INPUT_H, PAD_INT8_2_INPUT_W, PAD_INT8_2_INPUT_C};
    const cmsis_nn_dims pre_pad = {PAD_INT8_2_PRE_PAD_N, PAD_INT8_2_PRE_PAD_H,
                                   PAD_INT8_2_PRE_PAD_W, PAD_INT8_2_PRE_PAD_C};
    const cmsis_nn_dims post_pad = {PAD_INT8_2_POST_PAD_N, PAD_INT8_2_POST_PAD_H,
                                    PAD_INT8_2_POST_PAD_W, PAD_INT8_2_POST_PAD_C};

    BENCH_RUN("pad_s8_2",
              { (void)0; },
              {
                  riscv_pad_s8(pad_int8_2_input_tensor, output, PAD_INT8_2_PAD_VALUE,
                               &input_size, &pre_pad, &post_pad);
              },
              { (void)0; });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: pad_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_pad_s8_1();
    bench_pad_s8_2();
    return 0;
}
