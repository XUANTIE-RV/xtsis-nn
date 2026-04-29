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

/* Inline input data matching the unit test cases. */
static const int16_t sigmoid_l0_input[] = {-32768, -12345, -1024, -1, 0, 1, 1024, 12345, 32767};
static const int16_t sigmoid_l1_input[] = {-30000, -4096, -256, 0, 256, 4096, 30000};
static const int16_t tanh_l0_input[]    = {-20000, -8192, -512, -7, 0, 7, 512, 8192, 20000};
static const int16_t tanh_lm1_input[]   = {-16384, -2048, -128, 0, 128, 2048, 16384};

#define NELEMS(arr) (int32_t)(sizeof(arr) / sizeof((arr)[0]))

static void bench_nn_activation_s16_sigmoid_l0(void)
{
    int16_t output[NELEMS(sigmoid_l0_input)];

    BENCH_RUN_SHAPE("nn_activation_s16_sigmoid_l0",
              "size=9",
              { (void)0; },
              {
                  riscv_nn_activation_s16(sigmoid_l0_input, output, NELEMS(sigmoid_l0_input), 0, RISCV_SIGMOID);
              },
              { (void)0; });
}

static void bench_nn_activation_s16_sigmoid_l1(void)
{
    int16_t output[NELEMS(sigmoid_l1_input)];

    BENCH_RUN_SHAPE("nn_activation_s16_sigmoid_l1",
              "size=7",
              { (void)0; },
              {
                  riscv_nn_activation_s16(sigmoid_l1_input, output, NELEMS(sigmoid_l1_input), 1, RISCV_SIGMOID);
              },
              { (void)0; });
}

static void bench_nn_activation_s16_tanh_l0(void)
{
    int16_t output[NELEMS(tanh_l0_input)];

    BENCH_RUN_SHAPE("nn_activation_s16_tanh_l0",
              "size=9",
              { (void)0; },
              {
                  riscv_nn_activation_s16(tanh_l0_input, output, NELEMS(tanh_l0_input), 0, RISCV_TANH);
              },
              { (void)0; });
}

static void bench_nn_activation_s16_tanh_lm1(void)
{
    int16_t output[NELEMS(tanh_lm1_input)];

    BENCH_RUN_SHAPE("nn_activation_s16_tanh_lm1",
              "size=7",
              { (void)0; },
              {
                  riscv_nn_activation_s16(tanh_lm1_input, output, NELEMS(tanh_lm1_input), -1, RISCV_TANH);
              },
              { (void)0; });
}

#define TYPICAL_ACT_S16_SIZE 8000

static int16_t typical_act_s16_input[TYPICAL_ACT_S16_SIZE];
static int16_t typical_act_s16_output[TYPICAL_ACT_S16_SIZE];

static void bench_nn_activation_s16_sigmoid_typical(void)
{
    for (int i = 0; i < TYPICAL_ACT_S16_SIZE; i++)
        typical_act_s16_input[i] = (int16_t)(i % 65536 - 32768);

    BENCH_RUN_SHAPE("nn_activation_s16_sigmoid_typical",
                    "size=" STR(TYPICAL_ACT_S16_SIZE),
                    { (void)0; },
                    {
                        riscv_nn_activation_s16(typical_act_s16_input, typical_act_s16_output,
                                                TYPICAL_ACT_S16_SIZE, 0, RISCV_SIGMOID);
                    },
                    { (void)0; });
}

static void bench_nn_activation_s16_tanh_typical(void)
{
    for (int i = 0; i < TYPICAL_ACT_S16_SIZE; i++)
        typical_act_s16_input[i] = (int16_t)(i % 65536 - 32768);

    BENCH_RUN_SHAPE("nn_activation_s16_tanh_typical",
                    "size=" STR(TYPICAL_ACT_S16_SIZE),
                    { (void)0; },
                    {
                        riscv_nn_activation_s16(typical_act_s16_input, typical_act_s16_output,
                                                TYPICAL_ACT_S16_SIZE, 0, RISCV_TANH);
                    },
                    { (void)0; });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: nn_activation_s16\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_nn_activation_s16_sigmoid_l0();
    bench_nn_activation_s16_sigmoid_l1();
    bench_nn_activation_s16_tanh_l0();
    bench_nn_activation_s16_tanh_lm1();
    bench_nn_activation_s16_sigmoid_typical();
    bench_nn_activation_s16_tanh_typical();
    return 0;
}
