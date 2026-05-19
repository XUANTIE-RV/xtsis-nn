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

#include "TestData/avgpooling/test_data.h"
#include "TestData/avgpooling_1/test_data.h"
#include "TestData/avgpooling_2/test_data.h"
#include "TestData/avgpooling_3/test_data.h"
#include "TestData/avgpooling_4/test_data.h"
#include "TestData/avgpooling_5/test_data.h"

static void bench_avgpool_s8_avgpooling(void)
{
    int8_t output[AVGPOOLING_OUTPUT_W * AVGPOOLING_OUTPUT_H * AVGPOOLING_BATCH_SIZE * AVGPOOLING_OUTPUT_C];

    cmsis_nn_context ctx;
    cmsis_nn_pool_params pool_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims output_dims;

    const int8_t *input_data = avgpooling_input_tensor;

    input_dims.n = AVGPOOLING_BATCH_SIZE;
    input_dims.w = AVGPOOLING_INPUT_W;
    input_dims.h = AVGPOOLING_INPUT_H;
    input_dims.c = AVGPOOLING_INPUT_C;
    filter_dims.w = AVGPOOLING_FILTER_W;
    filter_dims.h = AVGPOOLING_FILTER_H;
    output_dims.w = AVGPOOLING_OUTPUT_W;
    output_dims.h = AVGPOOLING_OUTPUT_H;
    output_dims.c = AVGPOOLING_OUTPUT_C;

    pool_params.padding.w = AVGPOOLING_PADDING_W;
    pool_params.padding.h = AVGPOOLING_PADDING_H;
    pool_params.stride.w = AVGPOOLING_STRIDE_W;
    pool_params.stride.h = AVGPOOLING_STRIDE_H;
    pool_params.activation.min = AVGPOOLING_ACTIVATION_MIN;
    pool_params.activation.max = AVGPOOLING_ACTIVATION_MAX;

    ctx.size = riscv_avgpool_s8_get_buffer_size(AVGPOOLING_OUTPUT_W, AVGPOOLING_INPUT_C);
    ctx.buf = malloc(ctx.size);

    BENCH_RUN_SHAPE("avgpool_s8_avgpooling",
                    "in=" STR(AVGPOOLING_INPUT_W) "x" STR(AVGPOOLING_INPUT_H) "x" STR(AVGPOOLING_INPUT_C)
                    " filt=" STR(AVGPOOLING_FILTER_W) "x" STR(AVGPOOLING_FILTER_H)
                    " stride=" STR(AVGPOOLING_STRIDE_W) "x" STR(AVGPOOLING_STRIDE_H)
                    " out=" STR(AVGPOOLING_OUTPUT_W) "x" STR(AVGPOOLING_OUTPUT_H) "x" STR(AVGPOOLING_OUTPUT_C),
                    { (void)0; },
                    { riscv_avgpool_s8(&ctx, &pool_params, &input_dims, input_data, &filter_dims, &output_dims, output); },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, ctx.size);
                            free(ctx.buf);
                        }
                    });
}

static void bench_avgpool_s8_avgpooling_1(void)
{
    int8_t output[AVGPOOLING_1_OUTPUT_W * AVGPOOLING_1_OUTPUT_H * AVGPOOLING_1_BATCH_SIZE * AVGPOOLING_1_OUTPUT_C];

    cmsis_nn_context ctx;
    cmsis_nn_pool_params pool_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims output_dims;

    const int8_t *input_data = avgpooling_1_input_tensor;

    input_dims.n = AVGPOOLING_1_BATCH_SIZE;
    input_dims.w = AVGPOOLING_1_INPUT_W;
    input_dims.h = AVGPOOLING_1_INPUT_H;
    input_dims.c = AVGPOOLING_1_INPUT_C;
    filter_dims.w = AVGPOOLING_1_FILTER_W;
    filter_dims.h = AVGPOOLING_1_FILTER_H;
    output_dims.w = AVGPOOLING_1_OUTPUT_W;
    output_dims.h = AVGPOOLING_1_OUTPUT_H;
    output_dims.c = AVGPOOLING_1_OUTPUT_C;

    pool_params.padding.w = AVGPOOLING_1_PADDING_W;
    pool_params.padding.h = AVGPOOLING_1_PADDING_H;
    pool_params.stride.w = AVGPOOLING_1_STRIDE_W;
    pool_params.stride.h = AVGPOOLING_1_STRIDE_H;
    pool_params.activation.min = AVGPOOLING_1_ACTIVATION_MIN;
    pool_params.activation.max = AVGPOOLING_1_ACTIVATION_MAX;

    ctx.size = riscv_avgpool_s8_get_buffer_size(AVGPOOLING_1_OUTPUT_W, AVGPOOLING_1_INPUT_C);
    ctx.buf = malloc(ctx.size);

    BENCH_RUN_SHAPE("avgpool_s8_avgpooling_1",
                    "in=" STR(AVGPOOLING_1_INPUT_W) "x" STR(AVGPOOLING_1_INPUT_H) "x" STR(AVGPOOLING_1_INPUT_C)
                    " filt=" STR(AVGPOOLING_1_FILTER_W) "x" STR(AVGPOOLING_1_FILTER_H)
                    " stride=" STR(AVGPOOLING_1_STRIDE_W) "x" STR(AVGPOOLING_1_STRIDE_H)
                    " out=" STR(AVGPOOLING_1_OUTPUT_W) "x" STR(AVGPOOLING_1_OUTPUT_H) "x" STR(AVGPOOLING_1_OUTPUT_C),
                    { (void)0; },
                    {
                        riscv_avgpool_s8(
                            &ctx, &pool_params, &input_dims, input_data, &filter_dims, &output_dims, output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, ctx.size);
                            free(ctx.buf);
                        }
                    });
}

static void bench_avgpool_s8_avgpooling_2(void)
{
    int8_t output[AVGPOOLING_2_OUTPUT_W * AVGPOOLING_2_OUTPUT_H * AVGPOOLING_2_BATCH_SIZE * AVGPOOLING_2_OUTPUT_C];

    cmsis_nn_context ctx;
    cmsis_nn_pool_params pool_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims output_dims;

    const int8_t *input_data = avgpooling_2_input_tensor;

    input_dims.n = AVGPOOLING_2_BATCH_SIZE;
    input_dims.w = AVGPOOLING_2_INPUT_W;
    input_dims.h = AVGPOOLING_2_INPUT_H;
    input_dims.c = AVGPOOLING_2_INPUT_C;
    filter_dims.w = AVGPOOLING_2_FILTER_W;
    filter_dims.h = AVGPOOLING_2_FILTER_H;
    output_dims.w = AVGPOOLING_2_OUTPUT_W;
    output_dims.h = AVGPOOLING_2_OUTPUT_H;
    output_dims.c = AVGPOOLING_2_OUTPUT_C;

    pool_params.padding.w = AVGPOOLING_2_PADDING_W;
    pool_params.padding.h = AVGPOOLING_2_PADDING_H;
    pool_params.stride.w = AVGPOOLING_2_STRIDE_W;
    pool_params.stride.h = AVGPOOLING_2_STRIDE_H;
    pool_params.activation.min = AVGPOOLING_2_ACTIVATION_MIN;
    pool_params.activation.max = AVGPOOLING_2_ACTIVATION_MAX;

    ctx.size = riscv_avgpool_s8_get_buffer_size(AVGPOOLING_2_OUTPUT_W, AVGPOOLING_2_INPUT_C);
    ctx.buf = malloc(ctx.size);

    BENCH_RUN_SHAPE("avgpool_s8_avgpooling_2",
                    "in=" STR(AVGPOOLING_2_INPUT_W) "x" STR(AVGPOOLING_2_INPUT_H) "x" STR(AVGPOOLING_2_INPUT_C)
                    " filt=" STR(AVGPOOLING_2_FILTER_W) "x" STR(AVGPOOLING_2_FILTER_H)
                    " stride=" STR(AVGPOOLING_2_STRIDE_W) "x" STR(AVGPOOLING_2_STRIDE_H)
                    " out=" STR(AVGPOOLING_2_OUTPUT_W) "x" STR(AVGPOOLING_2_OUTPUT_H) "x" STR(AVGPOOLING_2_OUTPUT_C),
                    { (void)0; },
                    {
                        riscv_avgpool_s8(
                            &ctx, &pool_params, &input_dims, input_data, &filter_dims, &output_dims, output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, ctx.size);
                            free(ctx.buf);
                        }
                    });
}

/* 1x1 filter degenerate case */
static void bench_avgpool_s8_avgpooling_3(void)
{
    int8_t output[AVGPOOLING_3_OUTPUT_W * AVGPOOLING_3_OUTPUT_H * AVGPOOLING_3_BATCH_SIZE * AVGPOOLING_3_OUTPUT_C];

    cmsis_nn_context ctx;
    cmsis_nn_pool_params pool_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims output_dims;

    const int8_t *input_data = avgpooling_3_input_tensor;

    input_dims.n = AVGPOOLING_3_BATCH_SIZE;
    input_dims.w = AVGPOOLING_3_INPUT_W;
    input_dims.h = AVGPOOLING_3_INPUT_H;
    input_dims.c = AVGPOOLING_3_INPUT_C;
    filter_dims.w = AVGPOOLING_3_FILTER_W;
    filter_dims.h = AVGPOOLING_3_FILTER_H;
    output_dims.w = AVGPOOLING_3_OUTPUT_W;
    output_dims.h = AVGPOOLING_3_OUTPUT_H;
    output_dims.c = AVGPOOLING_3_OUTPUT_C;

    pool_params.padding.w = AVGPOOLING_3_PADDING_W;
    pool_params.padding.h = AVGPOOLING_3_PADDING_H;
    pool_params.stride.w = AVGPOOLING_3_STRIDE_W;
    pool_params.stride.h = AVGPOOLING_3_STRIDE_H;
    pool_params.activation.min = AVGPOOLING_3_ACTIVATION_MIN;
    pool_params.activation.max = AVGPOOLING_3_ACTIVATION_MAX;

    ctx.size = riscv_avgpool_s8_get_buffer_size(AVGPOOLING_3_OUTPUT_W, AVGPOOLING_3_INPUT_C);
    ctx.buf = malloc(ctx.size);

    BENCH_RUN_SHAPE("avgpool_s8_avgpooling_3",
                    "in=" STR(AVGPOOLING_3_INPUT_W) "x" STR(AVGPOOLING_3_INPUT_H) "x" STR(AVGPOOLING_3_INPUT_C)
                    " filt=" STR(AVGPOOLING_3_FILTER_W) "x" STR(AVGPOOLING_3_FILTER_H)
                    " stride=" STR(AVGPOOLING_3_STRIDE_W) "x" STR(AVGPOOLING_3_STRIDE_H)
                    " out=" STR(AVGPOOLING_3_OUTPUT_W) "x" STR(AVGPOOLING_3_OUTPUT_H) "x" STR(AVGPOOLING_3_OUTPUT_C),
                    { (void)0; },
                    {
                        riscv_avgpool_s8(
                            &ctx, &pool_params, &input_dims, input_data, &filter_dims, &output_dims, output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, ctx.size);
                            free(ctx.buf);
                        }
                    });
}

/* Multi-batch case: exercises the outer batch loop */
static void bench_avgpool_s8_avgpooling_4(void)
{
    int8_t output[AVGPOOLING_4_OUTPUT_W * AVGPOOLING_4_OUTPUT_H * AVGPOOLING_4_BATCH_SIZE * AVGPOOLING_4_OUTPUT_C];

    cmsis_nn_context ctx;
    cmsis_nn_pool_params pool_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims output_dims;

    const int8_t *input_data = avgpooling_4_input_tensor;

    input_dims.n = AVGPOOLING_4_BATCH_SIZE;
    input_dims.w = AVGPOOLING_4_INPUT_W;
    input_dims.h = AVGPOOLING_4_INPUT_H;
    input_dims.c = AVGPOOLING_4_INPUT_C;
    filter_dims.w = AVGPOOLING_4_FILTER_W;
    filter_dims.h = AVGPOOLING_4_FILTER_H;
    output_dims.w = AVGPOOLING_4_OUTPUT_W;
    output_dims.h = AVGPOOLING_4_OUTPUT_H;
    output_dims.c = AVGPOOLING_4_OUTPUT_C;

    pool_params.padding.w = AVGPOOLING_4_PADDING_W;
    pool_params.padding.h = AVGPOOLING_4_PADDING_H;
    pool_params.stride.w = AVGPOOLING_4_STRIDE_W;
    pool_params.stride.h = AVGPOOLING_4_STRIDE_H;
    pool_params.activation.min = AVGPOOLING_4_ACTIVATION_MIN;
    pool_params.activation.max = AVGPOOLING_4_ACTIVATION_MAX;

    ctx.size = riscv_avgpool_s8_get_buffer_size(AVGPOOLING_4_OUTPUT_W, AVGPOOLING_4_INPUT_C);
    ctx.buf = malloc(ctx.size);

    BENCH_RUN_SHAPE("avgpool_s8_avgpooling_4",
                    "in=" STR(AVGPOOLING_4_INPUT_W) "x" STR(AVGPOOLING_4_INPUT_H) "x" STR(AVGPOOLING_4_INPUT_C)
                    " filt=" STR(AVGPOOLING_4_FILTER_W) "x" STR(AVGPOOLING_4_FILTER_H)
                    " stride=" STR(AVGPOOLING_4_STRIDE_W) "x" STR(AVGPOOLING_4_STRIDE_H)
                    " out=" STR(AVGPOOLING_4_OUTPUT_W) "x" STR(AVGPOOLING_4_OUTPUT_H) "x" STR(AVGPOOLING_4_OUTPUT_C),
                    { (void)0; },
                    {
                        riscv_avgpool_s8(
                            &ctx, &pool_params, &input_dims, input_data, &filter_dims, &output_dims, output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, ctx.size);
                            free(ctx.buf);
                        }
                    });
}

/* ReLU6 activation: exercises real MAX/MIN clamping (act=[0,6]) */
static void bench_avgpool_s8_avgpooling_5(void)
{
    int8_t output[AVGPOOLING_5_OUTPUT_W * AVGPOOLING_5_OUTPUT_H * AVGPOOLING_5_BATCH_SIZE * AVGPOOLING_5_OUTPUT_C];

    cmsis_nn_context ctx;
    cmsis_nn_pool_params pool_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims output_dims;

    const int8_t *input_data = avgpooling_5_input_tensor;

    input_dims.n = AVGPOOLING_5_BATCH_SIZE;
    input_dims.w = AVGPOOLING_5_INPUT_W;
    input_dims.h = AVGPOOLING_5_INPUT_H;
    input_dims.c = AVGPOOLING_5_INPUT_C;
    filter_dims.w = AVGPOOLING_5_FILTER_W;
    filter_dims.h = AVGPOOLING_5_FILTER_H;
    output_dims.w = AVGPOOLING_5_OUTPUT_W;
    output_dims.h = AVGPOOLING_5_OUTPUT_H;
    output_dims.c = AVGPOOLING_5_OUTPUT_C;

    pool_params.padding.w = AVGPOOLING_5_PADDING_W;
    pool_params.padding.h = AVGPOOLING_5_PADDING_H;
    pool_params.stride.w = AVGPOOLING_5_STRIDE_W;
    pool_params.stride.h = AVGPOOLING_5_STRIDE_H;
    pool_params.activation.min = AVGPOOLING_5_ACTIVATION_MIN;
    pool_params.activation.max = AVGPOOLING_5_ACTIVATION_MAX;

    ctx.size = riscv_avgpool_s8_get_buffer_size(AVGPOOLING_5_OUTPUT_W, AVGPOOLING_5_INPUT_C);
    ctx.buf = malloc(ctx.size);

    BENCH_RUN_SHAPE("avgpool_s8_avgpooling_5",
                    "in=" STR(AVGPOOLING_5_INPUT_W) "x" STR(AVGPOOLING_5_INPUT_H) "x" STR(AVGPOOLING_5_INPUT_C)
                    " filt=" STR(AVGPOOLING_5_FILTER_W) "x" STR(AVGPOOLING_5_FILTER_H)
                    " stride=" STR(AVGPOOLING_5_STRIDE_W) "x" STR(AVGPOOLING_5_STRIDE_H)
                    " out=" STR(AVGPOOLING_5_OUTPUT_W) "x" STR(AVGPOOLING_5_OUTPUT_H) "x" STR(AVGPOOLING_5_OUTPUT_C),
                    { (void)0; },
                    {
                        riscv_avgpool_s8(
                            &ctx, &pool_params, &input_dims, input_data, &filter_dims, &output_dims, output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, ctx.size);
                            free(ctx.buf);
                        }
                    });
}

/* DS-CNN-S global avgpool: in=25x5x64, filt=25x5, stride=1x1, out=1x1x64 */
#define TYPICAL_AVGPOOL_INPUT_W  25
#define TYPICAL_AVGPOOL_INPUT_H   5
#define TYPICAL_AVGPOOL_INPUT_C  64
#define TYPICAL_AVGPOOL_FILTER_W 25
#define TYPICAL_AVGPOOL_FILTER_H  5
#define TYPICAL_AVGPOOL_STRIDE_W  1
#define TYPICAL_AVGPOOL_STRIDE_H  1
#define TYPICAL_AVGPOOL_OUTPUT_W  1
#define TYPICAL_AVGPOOL_OUTPUT_H  1
#define TYPICAL_AVGPOOL_OUTPUT_C 64

static int8_t typical_avgpool_input[TYPICAL_AVGPOOL_INPUT_W * TYPICAL_AVGPOOL_INPUT_H * TYPICAL_AVGPOOL_INPUT_C];
static int8_t typical_avgpool_output[TYPICAL_AVGPOOL_OUTPUT_W * TYPICAL_AVGPOOL_OUTPUT_H * TYPICAL_AVGPOOL_OUTPUT_C];

static void bench_avgpool_s8_typical(void)
{
    const int in_size = TYPICAL_AVGPOOL_INPUT_W * TYPICAL_AVGPOOL_INPUT_H * TYPICAL_AVGPOOL_INPUT_C;
    for (int i = 0; i < in_size; i++)
        typical_avgpool_input[i] = (int8_t)(i % 9 - 4);

    cmsis_nn_context ctx;
    cmsis_nn_pool_params pool_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims output_dims;

    input_dims.n  = 1;
    input_dims.w  = TYPICAL_AVGPOOL_INPUT_W;
    input_dims.h  = TYPICAL_AVGPOOL_INPUT_H;
    input_dims.c  = TYPICAL_AVGPOOL_INPUT_C;
    filter_dims.w = TYPICAL_AVGPOOL_FILTER_W;
    filter_dims.h = TYPICAL_AVGPOOL_FILTER_H;
    output_dims.w = TYPICAL_AVGPOOL_OUTPUT_W;
    output_dims.h = TYPICAL_AVGPOOL_OUTPUT_H;
    output_dims.c = TYPICAL_AVGPOOL_OUTPUT_C;

    pool_params.padding.w    = 0;
    pool_params.padding.h    = 0;
    pool_params.stride.w     = TYPICAL_AVGPOOL_STRIDE_W;
    pool_params.stride.h     = TYPICAL_AVGPOOL_STRIDE_H;
    pool_params.activation.min = -128;
    pool_params.activation.max =  127;

    ctx.size = riscv_avgpool_s8_get_buffer_size(TYPICAL_AVGPOOL_OUTPUT_W, TYPICAL_AVGPOOL_INPUT_C);
    ctx.buf  = malloc(ctx.size);

    BENCH_RUN_SHAPE("avgpool_s8_typical",
                    "in=" STR(TYPICAL_AVGPOOL_INPUT_W) "x" STR(TYPICAL_AVGPOOL_INPUT_H) "x" STR(TYPICAL_AVGPOOL_INPUT_C)
                    " filt=" STR(TYPICAL_AVGPOOL_FILTER_W) "x" STR(TYPICAL_AVGPOOL_FILTER_H)
                    " stride=" STR(TYPICAL_AVGPOOL_STRIDE_W) "x" STR(TYPICAL_AVGPOOL_STRIDE_H)
                    " out=" STR(TYPICAL_AVGPOOL_OUTPUT_W) "x" STR(TYPICAL_AVGPOOL_OUTPUT_H) "x" STR(TYPICAL_AVGPOOL_OUTPUT_C),
                    { (void)0; },
                    {
                        riscv_avgpool_s8(&ctx, &pool_params, &input_dims, typical_avgpool_input,
                                         &filter_dims, &output_dims, typical_avgpool_output);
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
    printf("CMSIS-NN Benchmark: avgpool_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_avgpool_s8_avgpooling();
    bench_avgpool_s8_avgpooling_1();
    bench_avgpool_s8_avgpooling_2();
    bench_avgpool_s8_avgpooling_3();
    bench_avgpool_s8_avgpooling_4();
    bench_avgpool_s8_avgpooling_5();
    bench_avgpool_s8_typical();
    return 0;
}
