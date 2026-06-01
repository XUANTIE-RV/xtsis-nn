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

#include "TestData/maximum_scalar_1_int8/test_data.h"
#include "TestData/maximum_scalar_2_int8/test_data.h"
#include "TestData/maximum_no_broadcast_int8/test_data.h"
#include "TestData/maximum_broadcast_batch_int8/test_data.h"
#include "TestData/maximum_broadcast_height_int8/test_data.h"
#include "TestData/maximum_broadcast_width_int8/test_data.h"
#include "TestData/maximum_broadcast_ch_int8/test_data.h"
#include "TestData/minimum_scalar_1_int8/test_data.h"
#include "TestData/minimum_scalar_2_int8/test_data.h"
#include "TestData/minimum_no_broadcast_int8/test_data.h"
#include "TestData/minimum_broadcast_batch_int8/test_data.h"
#include "TestData/minimum_broadcast_height_int8/test_data.h"
#include "TestData/minimum_broadcast_width_int8/test_data.h"
#include "TestData/minimum_broadcast_ch_int8/test_data.h"

/* UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 */
#define BENCH_MAXMIN(label, UP, LO, FN)                                                              \
    static void bench_##label(void)                                                                  \
    {                                                                                                \
        int8_t output[UP##_DST_SIZE];                                                                \
        xtsis_nn_context ctx = {.buf = NULL, .size = 0};                                             \
        const xtsis_nn_dims in1 = {UP##_BATCH_1, UP##_HEIGHT_1, UP##_WIDTH_1, UP##_CHANNEL_1};      \
        const xtsis_nn_dims in2 = {UP##_BATCH_2, UP##_HEIGHT_2, UP##_WIDTH_2, UP##_CHANNEL_2};      \
        const xtsis_nn_dims out = {UP##_OUTPUT_BATCH, UP##_OUTPUT_HEIGHT,                            \
                                   UP##_OUTPUT_WIDTH,  UP##_OUTPUT_CHANNEL};                         \
        BENCH_RUN_SHAPE(#label,                                                                          \
                  "out=" STR(UP##_DST_SIZE),                                                             \
                  { (void)0; },                                                                      \
                  { FN(&ctx, LO##_input_tensor_1, &in1, LO##_input_tensor_2, &in2,                  \
                       output, &out); },                                                             \
                  { (void)0; });                                                                     \
    }

BENCH_MAXMIN(maximum_scalar_1,         MAXIMUM_SCALAR_1_INT8,         maximum_scalar_1_int8,         riscv_maximum_s8)
BENCH_MAXMIN(maximum_scalar_2,         MAXIMUM_SCALAR_2_INT8,         maximum_scalar_2_int8,         riscv_maximum_s8)
BENCH_MAXMIN(maximum_no_broadcast,     MAXIMUM_NO_BROADCAST_INT8,     maximum_no_broadcast_int8,     riscv_maximum_s8)
BENCH_MAXMIN(maximum_broadcast_batch,  MAXIMUM_BROADCAST_BATCH_INT8,  maximum_broadcast_batch_int8,  riscv_maximum_s8)
BENCH_MAXMIN(maximum_broadcast_height, MAXIMUM_BROADCAST_HEIGHT_INT8, maximum_broadcast_height_int8, riscv_maximum_s8)
BENCH_MAXMIN(maximum_broadcast_width,  MAXIMUM_BROADCAST_WIDTH_INT8,  maximum_broadcast_width_int8,  riscv_maximum_s8)
BENCH_MAXMIN(maximum_broadcast_ch,     MAXIMUM_BROADCAST_CH_INT8,     maximum_broadcast_ch_int8,     riscv_maximum_s8)
BENCH_MAXMIN(minimum_scalar_1,         MINIMUM_SCALAR_1_INT8,         minimum_scalar_1_int8,         riscv_minimum_s8)
BENCH_MAXMIN(minimum_scalar_2,         MINIMUM_SCALAR_2_INT8,         minimum_scalar_2_int8,         riscv_minimum_s8)
BENCH_MAXMIN(minimum_no_broadcast,     MINIMUM_NO_BROADCAST_INT8,     minimum_no_broadcast_int8,     riscv_minimum_s8)
BENCH_MAXMIN(minimum_broadcast_batch,  MINIMUM_BROADCAST_BATCH_INT8,  minimum_broadcast_batch_int8,  riscv_minimum_s8)
BENCH_MAXMIN(minimum_broadcast_height, MINIMUM_BROADCAST_HEIGHT_INT8, minimum_broadcast_height_int8, riscv_minimum_s8)
BENCH_MAXMIN(minimum_broadcast_width,  MINIMUM_BROADCAST_WIDTH_INT8,  minimum_broadcast_width_int8,  riscv_minimum_s8)
BENCH_MAXMIN(minimum_broadcast_ch,     MINIMUM_BROADCAST_CH_INT8,     minimum_broadcast_ch_int8,     riscv_minimum_s8)

/* Typical: element-wise max/min on 1x5x25x64 feature map (8000 elements), no broadcast */
#define TYPICAL_MAXMIN_SIZE 8000

static int8_t typical_maxmin_input1[TYPICAL_MAXMIN_SIZE];
static int8_t typical_maxmin_input2[TYPICAL_MAXMIN_SIZE];
static int8_t typical_maxmin_output[TYPICAL_MAXMIN_SIZE];

static void bench_maximum_typical(void)
{
    for (int i = 0; i < TYPICAL_MAXMIN_SIZE; i++) {
        typical_maxmin_input1[i] = (int8_t)(i % 9 - 4);
        typical_maxmin_input2[i] = (int8_t)((i + 3) % 9 - 4);
    }

    xtsis_nn_context ctx = {.buf = NULL, .size = 0};
    const xtsis_nn_dims dims = {1, 5, 25, 64};

    BENCH_RUN_SHAPE("maximum_typical",
                    "out=" STR(TYPICAL_MAXMIN_SIZE),
                    { (void)0; },
                    { riscv_maximum_s8(&ctx, typical_maxmin_input1, &dims,
                                       typical_maxmin_input2, &dims,
                                       typical_maxmin_output, &dims); },
                    { (void)0; });
}

static void bench_minimum_typical(void)
{
    for (int i = 0; i < TYPICAL_MAXMIN_SIZE; i++) {
        typical_maxmin_input1[i] = (int8_t)(i % 9 - 4);
        typical_maxmin_input2[i] = (int8_t)((i + 3) % 9 - 4);
    }

    xtsis_nn_context ctx = {.buf = NULL, .size = 0};
    const xtsis_nn_dims dims = {1, 5, 25, 64};

    BENCH_RUN_SHAPE("minimum_typical",
                    "out=" STR(TYPICAL_MAXMIN_SIZE),
                    { (void)0; },
                    { riscv_minimum_s8(&ctx, typical_maxmin_input1, &dims,
                                       typical_maxmin_input2, &dims,
                                       typical_maxmin_output, &dims); },
                    { (void)0; });
}

int main(void)
{
    printf("xtsis-nn Benchmark: maximum_s8 and minimum_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_maximum_scalar_1();
    bench_maximum_scalar_2();
    bench_maximum_no_broadcast();
    bench_maximum_broadcast_batch();
    bench_maximum_broadcast_height();
    bench_maximum_broadcast_width();
    bench_maximum_broadcast_ch();
    bench_minimum_scalar_1();
    bench_minimum_scalar_2();
    bench_minimum_no_broadcast();
    bench_minimum_broadcast_batch();
    bench_minimum_broadcast_height();
    bench_minimum_broadcast_width();
    bench_minimum_broadcast_ch();
    bench_maximum_typical();
    bench_minimum_typical();
    return 0;
}
