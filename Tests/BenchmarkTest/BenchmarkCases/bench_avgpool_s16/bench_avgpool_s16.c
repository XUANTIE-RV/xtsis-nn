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

#include "TestData/avgpooling_int16/test_data.h"
#include "TestData/avgpooling_int16_1/test_data.h"
#include "TestData/avgpooling_int16_2/test_data.h"
#include "TestData/avgpooling_int16_3/test_data.h"

/* riscv_avgpool_s16: int16 average pooling.
 * Output channel count equals input channel count. */
#define DEFINE_AVGPOOL_S16_BENCH(suffix, prefix)                                                                       \
    static void bench_avgpool_s16_##suffix(void)                                                                       \
    {                                                                                                                  \
        int16_t output[prefix##_OUTPUT_C * prefix##_OUTPUT_W * prefix##_OUTPUT_H * prefix##_BATCH_SIZE];               \
                                                                                                                       \
        xtsis_nn_context ctx;                                                                                          \
        xtsis_nn_pool_params pool_params;                                                                              \
        xtsis_nn_dims input_dims, filter_dims, output_dims;                                                            \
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
        ctx.size = riscv_avgpool_s16_get_buffer_size(prefix##_OUTPUT_W, prefix##_INPUT_C);                             \
        ctx.buf = malloc(ctx.size);                                                                                    \
                                                                                                                       \
        BENCH_RUN_SHAPE("avgpool_s16_" #suffix,                                                                          \
                  "in=" STR(prefix##_INPUT_W) "x" STR(prefix##_INPUT_H) "x" STR(prefix##_INPUT_C)                      \
                  " filt=" STR(prefix##_FILTER_W) "x" STR(prefix##_FILTER_H)                                           \
                  " stride=" STR(prefix##_STRIDE_W) "x" STR(prefix##_STRIDE_H)                                         \
                  " out=" STR(prefix##_OUTPUT_W) "x" STR(prefix##_OUTPUT_H) "x" STR(prefix##_INPUT_C),                 \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_avgpool_s16(&ctx,                                                                          \
                                        &pool_params,                                                                  \
                                        &input_dims,                                                                   \
                                        suffix##_input_tensor,                                                         \
                                        &filter_dims,                                                                  \
                                        &output_dims,                                                                  \
                                        output);                                                                       \
                  },                                                                                                   \
                  {                                                                                                    \
                      if (ctx.buf)                                                                                     \
                      {                                                                                                \
                          memset(ctx.buf, 0, ctx.size);                                                                \
                          free(ctx.buf);                                                                               \
                      }                                                                                                \
                  });                                                                                                  \
    }

DEFINE_AVGPOOL_S16_BENCH(avgpooling_int16, AVGPOOLING_INT16)
DEFINE_AVGPOOL_S16_BENCH(avgpooling_int16_1, AVGPOOLING_INT16_1)
DEFINE_AVGPOOL_S16_BENCH(avgpooling_int16_2, AVGPOOLING_INT16_2)
DEFINE_AVGPOOL_S16_BENCH(avgpooling_int16_3, AVGPOOLING_INT16_3)

/* Typical global avgpool s16: in=25x5x64, filt=25x5, stride=1x1, out=1x1x64 */
#define TYPICAL_AVGPOOL_S16_INPUT_W  25
#define TYPICAL_AVGPOOL_S16_INPUT_H   5
#define TYPICAL_AVGPOOL_S16_INPUT_C  64
#define TYPICAL_AVGPOOL_S16_FILTER_W 25
#define TYPICAL_AVGPOOL_S16_FILTER_H  5
#define TYPICAL_AVGPOOL_S16_STRIDE_W  1
#define TYPICAL_AVGPOOL_S16_STRIDE_H  1
#define TYPICAL_AVGPOOL_S16_OUTPUT_W  1
#define TYPICAL_AVGPOOL_S16_OUTPUT_H  1

static int16_t typical_avgpool_s16_input[TYPICAL_AVGPOOL_S16_INPUT_W * TYPICAL_AVGPOOL_S16_INPUT_H * TYPICAL_AVGPOOL_S16_INPUT_C];
static int16_t typical_avgpool_s16_output[TYPICAL_AVGPOOL_S16_OUTPUT_W * TYPICAL_AVGPOOL_S16_OUTPUT_H * TYPICAL_AVGPOOL_S16_INPUT_C];

static void bench_avgpool_s16_typical(void)
{
    const int in_size = TYPICAL_AVGPOOL_S16_INPUT_W * TYPICAL_AVGPOOL_S16_INPUT_H * TYPICAL_AVGPOOL_S16_INPUT_C;
    for (int i = 0; i < in_size; i++)
        typical_avgpool_s16_input[i] = (int16_t)(i % 9 - 4);

    xtsis_nn_context ctx;
    xtsis_nn_pool_params pool_params;
    xtsis_nn_dims input_dims, filter_dims, output_dims;

    input_dims.n  = 1;
    input_dims.w  = TYPICAL_AVGPOOL_S16_INPUT_W;
    input_dims.h  = TYPICAL_AVGPOOL_S16_INPUT_H;
    input_dims.c  = TYPICAL_AVGPOOL_S16_INPUT_C;
    filter_dims.w = TYPICAL_AVGPOOL_S16_FILTER_W;
    filter_dims.h = TYPICAL_AVGPOOL_S16_FILTER_H;
    output_dims.w = TYPICAL_AVGPOOL_S16_OUTPUT_W;
    output_dims.h = TYPICAL_AVGPOOL_S16_OUTPUT_H;
    output_dims.c = TYPICAL_AVGPOOL_S16_INPUT_C;

    pool_params.padding.w    = 0;
    pool_params.padding.h    = 0;
    pool_params.stride.w     = TYPICAL_AVGPOOL_S16_STRIDE_W;
    pool_params.stride.h     = TYPICAL_AVGPOOL_S16_STRIDE_H;
    pool_params.activation.min = -32768;
    pool_params.activation.max =  32767;

    ctx.size = riscv_avgpool_s16_get_buffer_size(TYPICAL_AVGPOOL_S16_OUTPUT_W, TYPICAL_AVGPOOL_S16_INPUT_C);
    ctx.buf = malloc(ctx.size);

    BENCH_RUN_SHAPE("avgpool_s16_typical",
                    "in=" STR(TYPICAL_AVGPOOL_S16_INPUT_W) "x" STR(TYPICAL_AVGPOOL_S16_INPUT_H) "x" STR(TYPICAL_AVGPOOL_S16_INPUT_C)
                    " filt=" STR(TYPICAL_AVGPOOL_S16_FILTER_W) "x" STR(TYPICAL_AVGPOOL_S16_FILTER_H)
                    " stride=" STR(TYPICAL_AVGPOOL_S16_STRIDE_W) "x" STR(TYPICAL_AVGPOOL_S16_STRIDE_H)
                    " out=" STR(TYPICAL_AVGPOOL_S16_OUTPUT_W) "x" STR(TYPICAL_AVGPOOL_S16_OUTPUT_H) "x" STR(TYPICAL_AVGPOOL_S16_INPUT_C),
                    { (void)0; },
                    {
                        riscv_avgpool_s16(&ctx, &pool_params, &input_dims, typical_avgpool_s16_input,
                                          &filter_dims, &output_dims, typical_avgpool_s16_output);
                    },
                    {
                        if (ctx.buf)
                        {
                            free(ctx.buf);
                        }
                    });
}

int main(void)
{
    printf("xtsis-nn Benchmark: avgpool_s16\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_avgpool_s16_avgpooling_int16();
    bench_avgpool_s16_avgpooling_int16_1();
    bench_avgpool_s16_avgpooling_int16_2();
    bench_avgpool_s16_avgpooling_int16_3();
    bench_avgpool_s16_typical();
    return 0;
}
