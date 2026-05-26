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

#include "Common/Softmax/exp_lut_data.h"
#include "Common/Softmax/one_by_one_lut_data.h"
#include "TestData/softmax_s16/test_data.h"
#include "TestData/softmax_s8_s16/test_data.h"

/* riscv_softmax_s16: int16 input/output softmax using exp/one-by-one LUTs. */
static void bench_softmax_s16_softmax_s16(void)
{
    int16_t output[SOFTMAX_S16_DST_SIZE];
    const xtsis_nn_softmax_lut_s16 lut = {.exp_lut = softmax_s16_exp_lut,
                                          .one_by_one_lut = softmax_s16_one_by_one_lut};

    BENCH_RUN_SHAPE("softmax_s16",
              "rows=" STR(SOFTMAX_S16_NUM_ROWS) " cols=" STR(SOFTMAX_S16_ROW_SIZE),
              { (void)0; },
              {
                  riscv_softmax_s16(softmax_s16_input,
                                    SOFTMAX_S16_NUM_ROWS,
                                    SOFTMAX_S16_ROW_SIZE,
                                    SOFTMAX_S16_INPUT_MULT,
                                    SOFTMAX_S16_INPUT_LEFT_SHIFT,
                                    &lut,
                                    output);
              },
              { (void)0; });
}

/* riscv_softmax_s8_s16: int8 input -> int16 output softmax (no LUT). */
static void bench_softmax_s8_s16_softmax_s8_s16(void)
{
    int16_t output[SOFTMAX_S8_S16_DST_SIZE];

    BENCH_RUN_SHAPE("softmax_s8_s16",
              "rows=" STR(SOFTMAX_S8_S16_NUM_ROWS) " cols=" STR(SOFTMAX_S8_S16_ROW_SIZE),
              { (void)0; },
              {
                  riscv_softmax_s8_s16(softmax_s8_s16_input,
                                       SOFTMAX_S8_S16_NUM_ROWS,
                                       SOFTMAX_S8_S16_ROW_SIZE,
                                       SOFTMAX_S8_S16_INPUT_MULT,
                                       SOFTMAX_S8_S16_INPUT_LEFT_SHIFT,
                                       SOFTMAX_S8_S16_DIFF_MIN,
                                       output);
              },
              { (void)0; });
}

/* Typical softmax s16: 1 row x 1000 classes (classifier output) */
#define TYPICAL_SOFTMAX_S16_ROWS 1
#define TYPICAL_SOFTMAX_S16_COLS 1000

static int16_t typical_softmax_s16_input[TYPICAL_SOFTMAX_S16_ROWS * TYPICAL_SOFTMAX_S16_COLS];
static int16_t typical_softmax_s16_output[TYPICAL_SOFTMAX_S16_ROWS * TYPICAL_SOFTMAX_S16_COLS];

static void bench_softmax_s16_typical(void)
{
    for (int i = 0; i < TYPICAL_SOFTMAX_S16_ROWS * TYPICAL_SOFTMAX_S16_COLS; i++)
        typical_softmax_s16_input[i] = (int16_t)(i % 65536 - 32768);

    const xtsis_nn_softmax_lut_s16 lut = {.exp_lut = softmax_s16_exp_lut,
                                          .one_by_one_lut = softmax_s16_one_by_one_lut};

    BENCH_RUN_SHAPE("softmax_s16_typical",
                    "rows=" STR(TYPICAL_SOFTMAX_S16_ROWS) " cols=" STR(TYPICAL_SOFTMAX_S16_COLS),
                    { (void)0; },
                    {
                        riscv_softmax_s16(typical_softmax_s16_input,
                                          TYPICAL_SOFTMAX_S16_ROWS,
                                          TYPICAL_SOFTMAX_S16_COLS,
                                          1718013132, -2,
                                          &lut,
                                          typical_softmax_s16_output);
                    },
                    { (void)0; });
}

/* Typical softmax s8->s16: 1 row x 1000 classes */
static int8_t typical_softmax_s8_s16_input[TYPICAL_SOFTMAX_S16_ROWS * TYPICAL_SOFTMAX_S16_COLS];

static void bench_softmax_s8_s16_typical(void)
{
    for (int i = 0; i < TYPICAL_SOFTMAX_S16_ROWS * TYPICAL_SOFTMAX_S16_COLS; i++)
        typical_softmax_s8_s16_input[i] = (int8_t)(i % 9 - 4);

    BENCH_RUN_SHAPE("softmax_s8_s16_typical",
                    "rows=" STR(TYPICAL_SOFTMAX_S16_ROWS) " cols=" STR(TYPICAL_SOFTMAX_S16_COLS),
                    { (void)0; },
                    {
                        riscv_softmax_s8_s16(typical_softmax_s8_s16_input,
                                              TYPICAL_SOFTMAX_S16_ROWS,
                                              TYPICAL_SOFTMAX_S16_COLS,
                                              1078071151, 19, -3968,
                                              typical_softmax_s16_output);
                    },
                    { (void)0; });
}

int main(void)
{
    printf("xtsis-nn Benchmark: softmax_s16\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_softmax_s16_softmax_s16();
    bench_softmax_s8_s16_softmax_s8_s16();
    bench_softmax_s16_typical();
    bench_softmax_s8_s16_typical();
    return 0;
}
