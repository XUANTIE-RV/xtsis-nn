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

#include "TestData/basic/test_data.h"
#include "TestData/conv_2/test_data.h"
#include "TestData/conv_3/test_data.h"
#include "TestData/stride2pad1/test_data.h"
#include "TestData/grouped_conv_1/test_data.h"
#include "TestData/grouped_conv_2/test_data.h"
#include "TestData/grouped_conv_3/test_data.h"
#include "TestData/grouped_conv_4/test_data.h"

static void bench_convolve_s8_basic(void)
{
    int8_t output[BASIC_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_conv_params conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = basic_biases;
    const int8_t *kernel_data = basic_weights;
    const int8_t *input_data = basic_input;

    input_dims.n = BASIC_INPUT_BATCHES;
    input_dims.w = BASIC_INPUT_W;
    input_dims.h = BASIC_INPUT_H;
    input_dims.c = BASIC_IN_CH;
    filter_dims.w = BASIC_FILTER_X;
    filter_dims.h = BASIC_FILTER_Y;
    filter_dims.c = BASIC_IN_CH;
    output_dims.w = BASIC_OUTPUT_W;
    output_dims.h = BASIC_OUTPUT_H;
    output_dims.c = BASIC_OUT_CH;

    conv_params.padding.w = BASIC_PAD_X;
    conv_params.padding.h = BASIC_PAD_Y;
    conv_params.stride.w = BASIC_STRIDE_X;
    conv_params.stride.h = BASIC_STRIDE_Y;
    conv_params.dilation.w = BASIC_DILATION_X;
    conv_params.dilation.h = BASIC_DILATION_Y;
    conv_params.input_offset = BASIC_INPUT_OFFSET;
    conv_params.output_offset = BASIC_OUTPUT_OFFSET;
    conv_params.activation.min = BASIC_OUT_ACTIVATION_MIN;
    conv_params.activation.max = BASIC_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)basic_output_mult;
    quant_params.shift = (int32_t *)basic_output_shift;

    int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_s8_basic",
                    "in=" STR(BASIC_INPUT_W) "x" STR(BASIC_INPUT_H) "x" STR(BASIC_IN_CH)
                    " filt=" STR(BASIC_FILTER_X) "x" STR(BASIC_FILTER_Y)
                    " stride=" STR(BASIC_STRIDE_X) "x" STR(BASIC_STRIDE_Y)
                    " out=" STR(BASIC_OUTPUT_W) "x" STR(BASIC_OUTPUT_H) "x" STR(BASIC_OUT_CH),
              { (void)0; },
              {
                  riscv_convolve_s8(&ctx,
                                    &conv_params,
                                    &quant_params,
                                    &input_dims,
                                    input_data,
                                    &filter_dims,
                                    kernel_data,
                                    &bias_dims,
                                    bias_data,
                                    NULL,
                                    &output_dims,
                                    output);
              },
              {
                  if (ctx.buf)
                  {
                      memset(ctx.buf, 0, buf_size);
                      free(ctx.buf);
                  }
              });
}

static void bench_convolve_s8_stride2pad1(void)
{
    int8_t output[STRIDE2PAD1_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_conv_params conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = stride2pad1_biases;
    const int8_t *kernel_data = stride2pad1_weights;
    const int8_t *input_data = stride2pad1_input;

    input_dims.n = STRIDE2PAD1_INPUT_BATCHES;
    input_dims.w = STRIDE2PAD1_INPUT_W;
    input_dims.h = STRIDE2PAD1_INPUT_H;
    input_dims.c = STRIDE2PAD1_IN_CH;
    filter_dims.w = STRIDE2PAD1_FILTER_X;
    filter_dims.h = STRIDE2PAD1_FILTER_Y;
    filter_dims.c = STRIDE2PAD1_IN_CH;
    output_dims.w = STRIDE2PAD1_OUTPUT_W;
    output_dims.h = STRIDE2PAD1_OUTPUT_H;
    output_dims.c = STRIDE2PAD1_OUT_CH;

    conv_params.padding.w = STRIDE2PAD1_PAD_X;
    conv_params.padding.h = STRIDE2PAD1_PAD_Y;
    conv_params.stride.w = STRIDE2PAD1_STRIDE_X;
    conv_params.stride.h = STRIDE2PAD1_STRIDE_Y;
    conv_params.dilation.w = STRIDE2PAD1_DILATION_X;
    conv_params.dilation.h = STRIDE2PAD1_DILATION_Y;
    conv_params.input_offset = STRIDE2PAD1_INPUT_OFFSET;
    conv_params.output_offset = STRIDE2PAD1_OUTPUT_OFFSET;
    conv_params.activation.min = STRIDE2PAD1_OUT_ACTIVATION_MIN;
    conv_params.activation.max = STRIDE2PAD1_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)stride2pad1_output_mult;
    quant_params.shift = (int32_t *)stride2pad1_output_shift;

    int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_s8_stride2pad1",
                    "in=" STR(STRIDE2PAD1_INPUT_W) "x" STR(STRIDE2PAD1_INPUT_H) "x" STR(STRIDE2PAD1_IN_CH)
                    " filt=" STR(STRIDE2PAD1_FILTER_X) "x" STR(STRIDE2PAD1_FILTER_Y)
                    " stride=" STR(STRIDE2PAD1_STRIDE_X) "x" STR(STRIDE2PAD1_STRIDE_Y)
                    " out=" STR(STRIDE2PAD1_OUTPUT_W) "x" STR(STRIDE2PAD1_OUTPUT_H) "x" STR(STRIDE2PAD1_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_s8(&ctx,
                                          &conv_params,
                                          &quant_params,
                                          &input_dims,
                                          input_data,
                                          &filter_dims,
                                          kernel_data,
                                          &bias_dims,
                                          bias_data,
                                          NULL,
                                          &output_dims,
                                          output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

static void bench_convolve_s8_conv_2(void)
{
    int8_t output[CONV_2_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_conv_params conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = conv_2_biases;
    const int8_t *kernel_data = conv_2_weights;
    const int8_t *input_data = conv_2_input;

    input_dims.n = CONV_2_INPUT_BATCHES;
    input_dims.w = CONV_2_INPUT_W;
    input_dims.h = CONV_2_INPUT_H;
    input_dims.c = CONV_2_IN_CH;
    filter_dims.w = CONV_2_FILTER_X;
    filter_dims.h = CONV_2_FILTER_Y;
    filter_dims.c = CONV_2_IN_CH;
    output_dims.w = CONV_2_OUTPUT_W;
    output_dims.h = CONV_2_OUTPUT_H;
    output_dims.c = CONV_2_OUT_CH;

    conv_params.padding.w = CONV_2_PAD_X;
    conv_params.padding.h = CONV_2_PAD_Y;
    conv_params.stride.w = CONV_2_STRIDE_X;
    conv_params.stride.h = CONV_2_STRIDE_Y;
    conv_params.dilation.w = CONV_2_DILATION_X;
    conv_params.dilation.h = CONV_2_DILATION_Y;
    conv_params.input_offset = CONV_2_INPUT_OFFSET;
    conv_params.output_offset = CONV_2_OUTPUT_OFFSET;
    conv_params.activation.min = CONV_2_OUT_ACTIVATION_MIN;
    conv_params.activation.max = CONV_2_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)conv_2_output_mult;
    quant_params.shift = (int32_t *)conv_2_output_shift;

    int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_s8_conv_2",
                    "in=" STR(CONV_2_INPUT_W) "x" STR(CONV_2_INPUT_H) "x" STR(CONV_2_IN_CH)
                    " filt=" STR(CONV_2_FILTER_X) "x" STR(CONV_2_FILTER_Y)
                    " stride=" STR(CONV_2_STRIDE_X) "x" STR(CONV_2_STRIDE_Y)
                    " out=" STR(CONV_2_OUTPUT_W) "x" STR(CONV_2_OUTPUT_H) "x" STR(CONV_2_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_s8(&ctx,
                                          &conv_params,
                                          &quant_params,
                                          &input_dims,
                                          input_data,
                                          &filter_dims,
                                          kernel_data,
                                          &bias_dims,
                                          bias_data,
                                          NULL,
                                          &output_dims,
                                          output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

static void bench_convolve_s8_conv_3(void)
{
    int8_t output[CONV_3_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_conv_params conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = conv_3_biases;
    const int8_t *kernel_data = conv_3_weights;
    const int8_t *input_data = conv_3_input;

    input_dims.n = CONV_3_INPUT_BATCHES;
    input_dims.w = CONV_3_INPUT_W;
    input_dims.h = CONV_3_INPUT_H;
    input_dims.c = CONV_3_IN_CH;
    filter_dims.w = CONV_3_FILTER_X;
    filter_dims.h = CONV_3_FILTER_Y;
    filter_dims.c = CONV_3_IN_CH;
    output_dims.w = CONV_3_OUTPUT_W;
    output_dims.h = CONV_3_OUTPUT_H;
    output_dims.c = CONV_3_OUT_CH;

    conv_params.padding.w = CONV_3_PAD_X;
    conv_params.padding.h = CONV_3_PAD_Y;
    conv_params.stride.w = CONV_3_STRIDE_X;
    conv_params.stride.h = CONV_3_STRIDE_Y;
    conv_params.dilation.w = CONV_3_DILATION_X;
    conv_params.dilation.h = CONV_3_DILATION_Y;
    conv_params.input_offset = CONV_3_INPUT_OFFSET;
    conv_params.output_offset = CONV_3_OUTPUT_OFFSET;
    conv_params.activation.min = CONV_3_OUT_ACTIVATION_MIN;
    conv_params.activation.max = CONV_3_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)conv_3_output_mult;
    quant_params.shift = (int32_t *)conv_3_output_shift;

    int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_s8_conv_3",
                    "in=" STR(CONV_3_INPUT_W) "x" STR(CONV_3_INPUT_H) "x" STR(CONV_3_IN_CH)
                    " filt=" STR(CONV_3_FILTER_X) "x" STR(CONV_3_FILTER_Y)
                    " stride=" STR(CONV_3_STRIDE_X) "x" STR(CONV_3_STRIDE_Y)
                    " out=" STR(CONV_3_OUTPUT_W) "x" STR(CONV_3_OUTPUT_H) "x" STR(CONV_3_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_s8(&ctx,
                                          &conv_params,
                                          &quant_params,
                                          &input_dims,
                                          input_data,
                                          &filter_dims,
                                          kernel_data,
                                          &bias_dims,
                                          bias_data,
                                          NULL,
                                          &output_dims,
                                          output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

static void bench_grouped_convolve_s8_1(void)
{
    int8_t output[GROUPED_CONV_1_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_conv_params conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = grouped_conv_1_biases;
    const int8_t *kernel_data = grouped_conv_1_weights;
    const int8_t *input_data = grouped_conv_1_input;

    input_dims.n = GROUPED_CONV_1_INPUT_BATCHES;
    input_dims.w = GROUPED_CONV_1_INPUT_W;
    input_dims.h = GROUPED_CONV_1_INPUT_H;
    input_dims.c = GROUPED_CONV_1_IN_CH;
    filter_dims.w = GROUPED_CONV_1_FILTER_X;
    filter_dims.h = GROUPED_CONV_1_FILTER_Y;
    filter_dims.c = GROUPED_CONV_1_FILTER_CH;
    output_dims.w = GROUPED_CONV_1_OUTPUT_W;
    output_dims.h = GROUPED_CONV_1_OUTPUT_H;
    output_dims.c = GROUPED_CONV_1_OUT_CH;

    conv_params.padding.w = GROUPED_CONV_1_PAD_X;
    conv_params.padding.h = GROUPED_CONV_1_PAD_Y;
    conv_params.stride.w = GROUPED_CONV_1_STRIDE_X;
    conv_params.stride.h = GROUPED_CONV_1_STRIDE_Y;
    conv_params.dilation.w = GROUPED_CONV_1_DILATION_X;
    conv_params.dilation.h = GROUPED_CONV_1_DILATION_Y;
    conv_params.input_offset = GROUPED_CONV_1_INPUT_OFFSET;
    conv_params.output_offset = GROUPED_CONV_1_OUTPUT_OFFSET;
    conv_params.activation.min = GROUPED_CONV_1_OUT_ACTIVATION_MIN;
    conv_params.activation.max = GROUPED_CONV_1_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)grouped_conv_1_output_mult;
    quant_params.shift = (int32_t *)grouped_conv_1_output_shift;

    int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("grouped_convolve_s8_1",
                    "in=" STR(GROUPED_CONV_1_INPUT_W) "x" STR(GROUPED_CONV_1_INPUT_H) "x" STR(GROUPED_CONV_1_IN_CH)
                    " filt=" STR(GROUPED_CONV_1_FILTER_X) "x" STR(GROUPED_CONV_1_FILTER_Y)
                    " stride=" STR(GROUPED_CONV_1_STRIDE_X) "x" STR(GROUPED_CONV_1_STRIDE_Y)
                    " out=" STR(GROUPED_CONV_1_OUTPUT_W) "x" STR(GROUPED_CONV_1_OUTPUT_H) "x" STR(GROUPED_CONV_1_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_s8(&ctx,
                                          &conv_params,
                                          &quant_params,
                                          &input_dims,
                                          input_data,
                                          &filter_dims,
                                          kernel_data,
                                          &bias_dims,
                                          bias_data,
                                          NULL,
                                          &output_dims,
                                          output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

static void bench_grouped_convolve_s8_2(void)
{
    int8_t output[GROUPED_CONV_2_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_conv_params conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = grouped_conv_2_biases;
    const int8_t *kernel_data = grouped_conv_2_weights;
    const int8_t *input_data = grouped_conv_2_input;

    input_dims.n = GROUPED_CONV_2_INPUT_BATCHES;
    input_dims.w = GROUPED_CONV_2_INPUT_W;
    input_dims.h = GROUPED_CONV_2_INPUT_H;
    input_dims.c = GROUPED_CONV_2_IN_CH;
    filter_dims.w = GROUPED_CONV_2_FILTER_X;
    filter_dims.h = GROUPED_CONV_2_FILTER_Y;
    filter_dims.c = GROUPED_CONV_2_FILTER_CH;
    output_dims.w = GROUPED_CONV_2_OUTPUT_W;
    output_dims.h = GROUPED_CONV_2_OUTPUT_H;
    output_dims.c = GROUPED_CONV_2_OUT_CH;

    conv_params.padding.w = GROUPED_CONV_2_PAD_X;
    conv_params.padding.h = GROUPED_CONV_2_PAD_Y;
    conv_params.stride.w = GROUPED_CONV_2_STRIDE_X;
    conv_params.stride.h = GROUPED_CONV_2_STRIDE_Y;
    conv_params.dilation.w = GROUPED_CONV_2_DILATION_X;
    conv_params.dilation.h = GROUPED_CONV_2_DILATION_Y;
    conv_params.input_offset = GROUPED_CONV_2_INPUT_OFFSET;
    conv_params.output_offset = GROUPED_CONV_2_OUTPUT_OFFSET;
    conv_params.activation.min = GROUPED_CONV_2_OUT_ACTIVATION_MIN;
    conv_params.activation.max = GROUPED_CONV_2_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)grouped_conv_2_output_mult;
    quant_params.shift = (int32_t *)grouped_conv_2_output_shift;

    int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("grouped_convolve_s8_2",
                    "in=" STR(GROUPED_CONV_2_INPUT_W) "x" STR(GROUPED_CONV_2_INPUT_H) "x" STR(GROUPED_CONV_2_IN_CH)
                    " filt=" STR(GROUPED_CONV_2_FILTER_X) "x" STR(GROUPED_CONV_2_FILTER_Y)
                    " stride=" STR(GROUPED_CONV_2_STRIDE_X) "x" STR(GROUPED_CONV_2_STRIDE_Y)
                    " out=" STR(GROUPED_CONV_2_OUTPUT_W) "x" STR(GROUPED_CONV_2_OUTPUT_H) "x" STR(GROUPED_CONV_2_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_s8(&ctx,
                                          &conv_params,
                                          &quant_params,
                                          &input_dims,
                                          input_data,
                                          &filter_dims,
                                          kernel_data,
                                          &bias_dims,
                                          bias_data,
                                          NULL,
                                          &output_dims,
                                          output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

static void bench_grouped_convolve_s8_3(void)
{
    int8_t output[GROUPED_CONV_3_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_conv_params conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = grouped_conv_3_biases;
    const int8_t *kernel_data = grouped_conv_3_weights;
    const int8_t *input_data = grouped_conv_3_input;

    input_dims.n = GROUPED_CONV_3_INPUT_BATCHES;
    input_dims.w = GROUPED_CONV_3_INPUT_W;
    input_dims.h = GROUPED_CONV_3_INPUT_H;
    input_dims.c = GROUPED_CONV_3_IN_CH;
    filter_dims.w = GROUPED_CONV_3_FILTER_X;
    filter_dims.h = GROUPED_CONV_3_FILTER_Y;
    filter_dims.c = GROUPED_CONV_3_FILTER_CH;
    output_dims.w = GROUPED_CONV_3_OUTPUT_W;
    output_dims.h = GROUPED_CONV_3_OUTPUT_H;
    output_dims.c = GROUPED_CONV_3_OUT_CH;

    conv_params.padding.w = GROUPED_CONV_3_PAD_X;
    conv_params.padding.h = GROUPED_CONV_3_PAD_Y;
    conv_params.stride.w = GROUPED_CONV_3_STRIDE_X;
    conv_params.stride.h = GROUPED_CONV_3_STRIDE_Y;
    conv_params.dilation.w = GROUPED_CONV_3_DILATION_X;
    conv_params.dilation.h = GROUPED_CONV_3_DILATION_Y;
    conv_params.input_offset = GROUPED_CONV_3_INPUT_OFFSET;
    conv_params.output_offset = GROUPED_CONV_3_OUTPUT_OFFSET;
    conv_params.activation.min = GROUPED_CONV_3_OUT_ACTIVATION_MIN;
    conv_params.activation.max = GROUPED_CONV_3_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)grouped_conv_3_output_mult;
    quant_params.shift = (int32_t *)grouped_conv_3_output_shift;

    int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("grouped_convolve_s8_3",
                    "in=" STR(GROUPED_CONV_3_INPUT_W) "x" STR(GROUPED_CONV_3_INPUT_H) "x" STR(GROUPED_CONV_3_IN_CH)
                    " filt=" STR(GROUPED_CONV_3_FILTER_X) "x" STR(GROUPED_CONV_3_FILTER_Y)
                    " stride=" STR(GROUPED_CONV_3_STRIDE_X) "x" STR(GROUPED_CONV_3_STRIDE_Y)
                    " out=" STR(GROUPED_CONV_3_OUTPUT_W) "x" STR(GROUPED_CONV_3_OUTPUT_H) "x" STR(GROUPED_CONV_3_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_s8(&ctx,
                                          &conv_params,
                                          &quant_params,
                                          &input_dims,
                                          input_data,
                                          &filter_dims,
                                          kernel_data,
                                          &bias_dims,
                                          bias_data,
                                          NULL,
                                          &output_dims,
                                          output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

static void bench_grouped_convolve_s8_4(void)
{
    int8_t output[GROUPED_CONV_4_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_conv_params conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = grouped_conv_4_biases;
    const int8_t *kernel_data = grouped_conv_4_weights;
    const int8_t *input_data = grouped_conv_4_input;

    input_dims.n = GROUPED_CONV_4_INPUT_BATCHES;
    input_dims.w = GROUPED_CONV_4_INPUT_W;
    input_dims.h = GROUPED_CONV_4_INPUT_H;
    input_dims.c = GROUPED_CONV_4_IN_CH;
    filter_dims.w = GROUPED_CONV_4_FILTER_X;
    filter_dims.h = GROUPED_CONV_4_FILTER_Y;
    filter_dims.c = GROUPED_CONV_4_FILTER_CH;
    output_dims.w = GROUPED_CONV_4_OUTPUT_W;
    output_dims.h = GROUPED_CONV_4_OUTPUT_H;
    output_dims.c = GROUPED_CONV_4_OUT_CH;

    conv_params.padding.w = GROUPED_CONV_4_PAD_X;
    conv_params.padding.h = GROUPED_CONV_4_PAD_Y;
    conv_params.stride.w = GROUPED_CONV_4_STRIDE_X;
    conv_params.stride.h = GROUPED_CONV_4_STRIDE_Y;
    conv_params.dilation.w = GROUPED_CONV_4_DILATION_X;
    conv_params.dilation.h = GROUPED_CONV_4_DILATION_Y;
    conv_params.input_offset = GROUPED_CONV_4_INPUT_OFFSET;
    conv_params.output_offset = GROUPED_CONV_4_OUTPUT_OFFSET;
    conv_params.activation.min = GROUPED_CONV_4_OUT_ACTIVATION_MIN;
    conv_params.activation.max = GROUPED_CONV_4_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)grouped_conv_4_output_mult;
    quant_params.shift = (int32_t *)grouped_conv_4_output_shift;

    int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("grouped_convolve_s8_4",
                    "in=" STR(GROUPED_CONV_4_INPUT_W) "x" STR(GROUPED_CONV_4_INPUT_H) "x" STR(GROUPED_CONV_4_IN_CH)
                    " filt=" STR(GROUPED_CONV_4_FILTER_X) "x" STR(GROUPED_CONV_4_FILTER_Y)
                    " stride=" STR(GROUPED_CONV_4_STRIDE_X) "x" STR(GROUPED_CONV_4_STRIDE_Y)
                    " out=" STR(GROUPED_CONV_4_OUTPUT_W) "x" STR(GROUPED_CONV_4_OUTPUT_H) "x" STR(GROUPED_CONV_4_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_s8(&ctx,
                                          &conv_params,
                                          &quant_params,
                                          &input_dims,
                                          input_data,
                                          &filter_dims,
                                          kernel_data,
                                          &bias_dims,
                                          bias_data,
                                          NULL,
                                          &output_dims,
                                          output);
                    },
                    {
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

/* DS-CNN-S layer 1: in=49x10x1, filt=10x4, stride=2x2, pad=5x1, out=25x5x64 */
#define TYPICAL_CONV_INPUT_W  10
#define TYPICAL_CONV_INPUT_H  49
#define TYPICAL_CONV_IN_CH     1
#define TYPICAL_CONV_FILTER_X  4
#define TYPICAL_CONV_FILTER_Y 10
#define TYPICAL_CONV_STRIDE_X  2
#define TYPICAL_CONV_STRIDE_Y  2
#define TYPICAL_CONV_PAD_X     1
#define TYPICAL_CONV_PAD_Y     5
#define TYPICAL_CONV_OUTPUT_W  5
#define TYPICAL_CONV_OUTPUT_H 25
#define TYPICAL_CONV_OUT_CH   64

static int8_t  typical_conv_input[TYPICAL_CONV_INPUT_W * TYPICAL_CONV_INPUT_H * TYPICAL_CONV_IN_CH];
static int8_t  typical_conv_weights[TYPICAL_CONV_FILTER_X * TYPICAL_CONV_FILTER_Y * TYPICAL_CONV_IN_CH * TYPICAL_CONV_OUT_CH];
static int32_t typical_conv_bias[TYPICAL_CONV_OUT_CH];
static int32_t typical_conv_mult[TYPICAL_CONV_OUT_CH];
static int32_t typical_conv_shift[TYPICAL_CONV_OUT_CH];
static int8_t  typical_conv_output[TYPICAL_CONV_OUTPUT_W * TYPICAL_CONV_OUTPUT_H * TYPICAL_CONV_OUT_CH];

static void bench_convolve_s8_typical(void)
{
    const int in_size  = TYPICAL_CONV_INPUT_W * TYPICAL_CONV_INPUT_H * TYPICAL_CONV_IN_CH;
    const int ker_size = TYPICAL_CONV_FILTER_X * TYPICAL_CONV_FILTER_Y * TYPICAL_CONV_IN_CH * TYPICAL_CONV_OUT_CH;

    for (int i = 0; i < in_size; i++)
        typical_conv_input[i] = (int8_t)(i % 9 - 4);
    for (int i = 0; i < ker_size; i++)
        typical_conv_weights[i] = (int8_t)(i % 3 - 1);
    for (int i = 0; i < TYPICAL_CONV_OUT_CH; i++)
    {
        typical_conv_bias[i]  = 0;
        typical_conv_mult[i]  = 1073741824;
        typical_conv_shift[i] = -8;
    }

    xtsis_nn_context ctx;
    xtsis_nn_conv_params conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims = {0};
    xtsis_nn_dims output_dims;

    input_dims.n  = 1;
    input_dims.w  = TYPICAL_CONV_INPUT_W;
    input_dims.h  = TYPICAL_CONV_INPUT_H;
    input_dims.c  = TYPICAL_CONV_IN_CH;
    filter_dims.w = TYPICAL_CONV_FILTER_X;
    filter_dims.h = TYPICAL_CONV_FILTER_Y;
    filter_dims.c = TYPICAL_CONV_IN_CH;
    output_dims.w = TYPICAL_CONV_OUTPUT_W;
    output_dims.h = TYPICAL_CONV_OUTPUT_H;
    output_dims.c = TYPICAL_CONV_OUT_CH;

    conv_params.padding.w    = TYPICAL_CONV_PAD_X;
    conv_params.padding.h    = TYPICAL_CONV_PAD_Y;
    conv_params.stride.w     = TYPICAL_CONV_STRIDE_X;
    conv_params.stride.h     = TYPICAL_CONV_STRIDE_Y;
    conv_params.dilation.w   = 1;
    conv_params.dilation.h   = 1;
    conv_params.input_offset  = 128;
    conv_params.output_offset = -128;
    conv_params.activation.min = -128;
    conv_params.activation.max =  127;
    quant_params.multiplier = typical_conv_mult;
    quant_params.shift      = typical_conv_shift;

    int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf  = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_s8_typical",
                    "in=" STR(TYPICAL_CONV_INPUT_W) "x" STR(TYPICAL_CONV_INPUT_H) "x" STR(TYPICAL_CONV_IN_CH)
                    " filt=" STR(TYPICAL_CONV_FILTER_X) "x" STR(TYPICAL_CONV_FILTER_Y)
                    " stride=" STR(TYPICAL_CONV_STRIDE_X) "x" STR(TYPICAL_CONV_STRIDE_Y)
                    " out=" STR(TYPICAL_CONV_OUTPUT_W) "x" STR(TYPICAL_CONV_OUTPUT_H) "x" STR(TYPICAL_CONV_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_s8(&ctx,
                                          &conv_params,
                                          &quant_params,
                                          &input_dims,
                                          typical_conv_input,
                                          &filter_dims,
                                          typical_conv_weights,
                                          &bias_dims,
                                          typical_conv_bias,
                                          NULL,
                                          &output_dims,
                                          typical_conv_output);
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
    printf("xtsis-nn Benchmark: convolve_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_convolve_s8_basic();
    bench_convolve_s8_stride2pad1();
    bench_convolve_s8_conv_2();
    bench_convolve_s8_conv_3();
    bench_grouped_convolve_s8_1();
    bench_grouped_convolve_s8_2();
    bench_grouped_convolve_s8_3();
    bench_grouped_convolve_s8_4();
    bench_convolve_s8_typical();
    return 0;
}
