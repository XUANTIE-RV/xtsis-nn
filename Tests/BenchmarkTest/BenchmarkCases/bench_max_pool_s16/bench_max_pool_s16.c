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

#include "TestData/maxpool_int16/test_data.h"
#include "TestData/maxpool_int16_1/test_data.h"
#include "TestData/maxpool_int16_2/test_data.h"

/* riscv_max_pool_s16: int16 max pooling. No scratch buffer required;
 * output channel count equals input channel count. */
#define DEFINE_MAXPOOL_S16_BENCH(suffix, prefix)                                                                       \
    static void bench_max_pool_s16_##suffix(void)                                                                      \
    {                                                                                                                  \
        int16_t output[prefix##_OUTPUT_W * prefix##_OUTPUT_H * prefix##_INPUT_C * prefix##_BATCH_SIZE];                \
                                                                                                                       \
        cmsis_nn_context ctx;                                                                                          \
        cmsis_nn_pool_params pool_params;                                                                              \
        cmsis_nn_dims input_dims, filter_dims, output_dims;                                                            \
                                                                                                                       \
        input_dims.n = prefix##_BATCH_SIZE;                                                                            \
        input_dims.w = prefix##_INPUT_W;                                                                               \
        input_dims.h = prefix##_INPUT_H;                                                                               \
        input_dims.c = prefix##_INPUT_C;                                                                               \
        filter_dims.w = prefix##_FILTER_W;                                                                             \
        filter_dims.h = prefix##_FILTER_H;                                                                             \
        output_dims.w = prefix##_OUTPUT_W;                                                                             \
        output_dims.h = prefix##_OUTPUT_H;                                                                             \
        output_dims.c = prefix##_INPUT_C;                                                                              \
                                                                                                                       \
        pool_params.padding.w = prefix##_PADDING_W;                                                                    \
        pool_params.padding.h = prefix##_PADDING_H;                                                                    \
        pool_params.stride.w = prefix##_STRIDE_W;                                                                      \
        pool_params.stride.h = prefix##_STRIDE_H;                                                                      \
        pool_params.activation.min = prefix##_ACTIVATION_MIN;                                                          \
        pool_params.activation.max = prefix##_ACTIVATION_MAX;                                                          \
                                                                                                                       \
        ctx.buf = NULL;                                                                                                \
        ctx.size = 0;                                                                                                  \
                                                                                                                       \
        BENCH_RUN_SHAPE("max_pool_s16_" #suffix,                                                                         \
                  "in=" STR(prefix##_INPUT_W) "x" STR(prefix##_INPUT_H) "x" STR(prefix##_INPUT_C)                      \
                  " filt=" STR(prefix##_FILTER_W) "x" STR(prefix##_FILTER_H)                                           \
                  " stride=" STR(prefix##_STRIDE_W) "x" STR(prefix##_STRIDE_H)                                         \
                  " out=" STR(prefix##_OUTPUT_W) "x" STR(prefix##_OUTPUT_H) "x" STR(prefix##_INPUT_C),                 \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_max_pool_s16(&ctx,                                                                         \
                                         &pool_params,                                                                 \
                                         &input_dims,                                                                  \
                                         suffix##_input_tensor,                                                        \
                                         &filter_dims,                                                                 \
                                         &output_dims,                                                                 \
                                         output);                                                                      \
                  },                                                                                                   \
                  { (void)0; });                                                                                       \
    }

DEFINE_MAXPOOL_S16_BENCH(maxpool_int16, MAXPOOL_INT16)
DEFINE_MAXPOOL_S16_BENCH(maxpool_int16_1, MAXPOOL_INT16_1)
DEFINE_MAXPOOL_S16_BENCH(maxpool_int16_2, MAXPOOL_INT16_2)

/* Typical 2x2/stride-2 maxpool s16: in=28x28x32, filt=2x2, stride=2x2, out=14x14x32 */
#define TYPICAL_MAXPOOL_S16_INPUT_W  28
#define TYPICAL_MAXPOOL_S16_INPUT_H  28
#define TYPICAL_MAXPOOL_S16_INPUT_C  32
#define TYPICAL_MAXPOOL_S16_FILTER_W  2
#define TYPICAL_MAXPOOL_S16_FILTER_H  2
#define TYPICAL_MAXPOOL_S16_STRIDE_W  2
#define TYPICAL_MAXPOOL_S16_STRIDE_H  2
#define TYPICAL_MAXPOOL_S16_OUTPUT_W 14
#define TYPICAL_MAXPOOL_S16_OUTPUT_H 14

static int16_t typical_maxpool_s16_input[TYPICAL_MAXPOOL_S16_INPUT_W * TYPICAL_MAXPOOL_S16_INPUT_H * TYPICAL_MAXPOOL_S16_INPUT_C];
static int16_t typical_maxpool_s16_output[TYPICAL_MAXPOOL_S16_OUTPUT_W * TYPICAL_MAXPOOL_S16_OUTPUT_H * TYPICAL_MAXPOOL_S16_INPUT_C];

static void bench_max_pool_s16_typical(void)
{
    const int in_size = TYPICAL_MAXPOOL_S16_INPUT_W * TYPICAL_MAXPOOL_S16_INPUT_H * TYPICAL_MAXPOOL_S16_INPUT_C;
    for (int i = 0; i < in_size; i++)
        typical_maxpool_s16_input[i] = (int16_t)(i % 9 - 4);

    cmsis_nn_context ctx;
    cmsis_nn_pool_params pool_params;
    cmsis_nn_dims input_dims, filter_dims, output_dims;

    input_dims.n  = 1;
    input_dims.w  = TYPICAL_MAXPOOL_S16_INPUT_W;
    input_dims.h  = TYPICAL_MAXPOOL_S16_INPUT_H;
    input_dims.c  = TYPICAL_MAXPOOL_S16_INPUT_C;
    filter_dims.w = TYPICAL_MAXPOOL_S16_FILTER_W;
    filter_dims.h = TYPICAL_MAXPOOL_S16_FILTER_H;
    output_dims.w = TYPICAL_MAXPOOL_S16_OUTPUT_W;
    output_dims.h = TYPICAL_MAXPOOL_S16_OUTPUT_H;
    output_dims.c = TYPICAL_MAXPOOL_S16_INPUT_C;

    pool_params.padding.w    = 0;
    pool_params.padding.h    = 0;
    pool_params.stride.w     = TYPICAL_MAXPOOL_S16_STRIDE_W;
    pool_params.stride.h     = TYPICAL_MAXPOOL_S16_STRIDE_H;
    pool_params.activation.min = -32768;
    pool_params.activation.max =  32767;

    ctx.buf  = NULL;
    ctx.size = 0;

    BENCH_RUN_SHAPE("max_pool_s16_typical",
                    "in=" STR(TYPICAL_MAXPOOL_S16_INPUT_W) "x" STR(TYPICAL_MAXPOOL_S16_INPUT_H) "x" STR(TYPICAL_MAXPOOL_S16_INPUT_C)
                    " filt=" STR(TYPICAL_MAXPOOL_S16_FILTER_W) "x" STR(TYPICAL_MAXPOOL_S16_FILTER_H)
                    " stride=" STR(TYPICAL_MAXPOOL_S16_STRIDE_W) "x" STR(TYPICAL_MAXPOOL_S16_STRIDE_H)
                    " out=" STR(TYPICAL_MAXPOOL_S16_OUTPUT_W) "x" STR(TYPICAL_MAXPOOL_S16_OUTPUT_H) "x" STR(TYPICAL_MAXPOOL_S16_INPUT_C),
                    { (void)0; },
                    {
                        riscv_max_pool_s16(&ctx, &pool_params, &input_dims, typical_maxpool_s16_input,
                                           &filter_dims, &output_dims, typical_maxpool_s16_output);
                    },
                    { (void)0; });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: max_pool_s16\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_max_pool_s16_maxpool_int16();
    bench_max_pool_s16_maxpool_int16_1();
    bench_max_pool_s16_maxpool_int16_2();
    bench_max_pool_s16_typical();
    return 0;
}
