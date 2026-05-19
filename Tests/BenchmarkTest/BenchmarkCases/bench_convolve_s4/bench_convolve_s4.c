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

#include "TestData/basic_int4/test_data.h"
#include "TestData/stride2pad1_int4/test_data.h"
#include "TestData/conv_2_int4/test_data.h"
#include "TestData/conv_3_int4/test_data.h"
#include "TestData/kernel1x1_int4/test_data.h"

static void bench_convolve_s4_basic(void)
{
    int8_t output[BASIC_INT4_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_conv_params conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims;
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = basic_int4_biases;
    const int8_t *kernel_data = basic_int4_weights;
    const int8_t *input_data = basic_int4_input;

    input_dims.n = BASIC_INT4_INPUT_BATCHES;
    input_dims.w = BASIC_INT4_INPUT_W;
    input_dims.h = BASIC_INT4_INPUT_H;
    input_dims.c = BASIC_INT4_IN_CH;
    filter_dims.w = BASIC_INT4_FILTER_X;
    filter_dims.h = BASIC_INT4_FILTER_Y;
    filter_dims.c = BASIC_INT4_IN_CH;
    output_dims.w = BASIC_INT4_OUTPUT_W;
    output_dims.h = BASIC_INT4_OUTPUT_H;
    output_dims.c = BASIC_INT4_OUT_CH;

    conv_params.padding.w = BASIC_INT4_PAD_X;
    conv_params.padding.h = BASIC_INT4_PAD_Y;
    conv_params.stride.w = BASIC_INT4_STRIDE_X;
    conv_params.stride.h = BASIC_INT4_STRIDE_Y;
    conv_params.dilation.w = BASIC_INT4_DILATION_X;
    conv_params.dilation.h = BASIC_INT4_DILATION_Y;
    conv_params.input_offset = BASIC_INT4_INPUT_OFFSET;
    conv_params.output_offset = BASIC_INT4_OUTPUT_OFFSET;
    conv_params.activation.min = BASIC_INT4_OUT_ACTIVATION_MIN;
    conv_params.activation.max = BASIC_INT4_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)basic_int4_output_mult;
    quant_params.shift = (int32_t *)basic_int4_output_shift;

    int32_t buf_size = riscv_convolve_s4_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_s4_basic",
              "in=" STR(BASIC_INT4_INPUT_W) "x" STR(BASIC_INT4_INPUT_H) "x" STR(BASIC_INT4_IN_CH)
              " filt=" STR(BASIC_INT4_FILTER_X) "x" STR(BASIC_INT4_FILTER_Y)
              " stride=" STR(BASIC_INT4_STRIDE_X) "x" STR(BASIC_INT4_STRIDE_Y)
              " out=" STR(BASIC_INT4_OUTPUT_W) "x" STR(BASIC_INT4_OUTPUT_H) "x" STR(BASIC_INT4_OUT_CH),
              { (void)0; },
              {
                  riscv_convolve_s4(&ctx,
                                    &conv_params,
                                    &quant_params,
                                    &input_dims,
                                    input_data,
                                    &filter_dims,
                                    kernel_data,
                                    &bias_dims,
                                    bias_data,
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

static void bench_convolve_s4_stride2pad1(void)
{
    int8_t output[STRIDE2PAD1_INT4_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_conv_params conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims;
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = stride2pad1_int4_biases;
    const int8_t *kernel_data = stride2pad1_int4_weights;
    const int8_t *input_data = stride2pad1_int4_input;

    input_dims.n = STRIDE2PAD1_INT4_INPUT_BATCHES;
    input_dims.w = STRIDE2PAD1_INT4_INPUT_W;
    input_dims.h = STRIDE2PAD1_INT4_INPUT_H;
    input_dims.c = STRIDE2PAD1_INT4_IN_CH;
    filter_dims.w = STRIDE2PAD1_INT4_FILTER_X;
    filter_dims.h = STRIDE2PAD1_INT4_FILTER_Y;
    filter_dims.c = STRIDE2PAD1_INT4_IN_CH;
    output_dims.w = STRIDE2PAD1_INT4_OUTPUT_W;
    output_dims.h = STRIDE2PAD1_INT4_OUTPUT_H;
    output_dims.c = STRIDE2PAD1_INT4_OUT_CH;

    conv_params.padding.w = STRIDE2PAD1_INT4_PAD_X;
    conv_params.padding.h = STRIDE2PAD1_INT4_PAD_Y;
    conv_params.stride.w = STRIDE2PAD1_INT4_STRIDE_X;
    conv_params.stride.h = STRIDE2PAD1_INT4_STRIDE_Y;
    conv_params.dilation.w = STRIDE2PAD1_INT4_DILATION_X;
    conv_params.dilation.h = STRIDE2PAD1_INT4_DILATION_Y;
    conv_params.input_offset = STRIDE2PAD1_INT4_INPUT_OFFSET;
    conv_params.output_offset = STRIDE2PAD1_INT4_OUTPUT_OFFSET;
    conv_params.activation.min = STRIDE2PAD1_INT4_OUT_ACTIVATION_MIN;
    conv_params.activation.max = STRIDE2PAD1_INT4_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)stride2pad1_int4_output_mult;
    quant_params.shift = (int32_t *)stride2pad1_int4_output_shift;

    int32_t buf_size = riscv_convolve_s4_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_s4_stride2pad1",
              "in=" STR(STRIDE2PAD1_INT4_INPUT_W) "x" STR(STRIDE2PAD1_INT4_INPUT_H) "x" STR(STRIDE2PAD1_INT4_IN_CH)
              " filt=" STR(STRIDE2PAD1_INT4_FILTER_X) "x" STR(STRIDE2PAD1_INT4_FILTER_Y)
              " stride=" STR(STRIDE2PAD1_INT4_STRIDE_X) "x" STR(STRIDE2PAD1_INT4_STRIDE_Y)
              " out=" STR(STRIDE2PAD1_INT4_OUTPUT_W) "x" STR(STRIDE2PAD1_INT4_OUTPUT_H) "x" STR(STRIDE2PAD1_INT4_OUT_CH),
              { (void)0; },
              {
                  riscv_convolve_s4(&ctx,
                                    &conv_params,
                                    &quant_params,
                                    &input_dims,
                                    input_data,
                                    &filter_dims,
                                    kernel_data,
                                    &bias_dims,
                                    bias_data,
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

static void bench_convolve_s4_conv_2(void)
{
    int8_t output[CONV_2_INT4_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_conv_params conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims;
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = conv_2_int4_biases;
    const int8_t *kernel_data = conv_2_int4_weights;
    const int8_t *input_data = conv_2_int4_input;

    input_dims.n = CONV_2_INT4_INPUT_BATCHES;
    input_dims.w = CONV_2_INT4_INPUT_W;
    input_dims.h = CONV_2_INT4_INPUT_H;
    input_dims.c = CONV_2_INT4_IN_CH;
    filter_dims.w = CONV_2_INT4_FILTER_X;
    filter_dims.h = CONV_2_INT4_FILTER_Y;
    filter_dims.c = CONV_2_INT4_IN_CH;
    output_dims.w = CONV_2_INT4_OUTPUT_W;
    output_dims.h = CONV_2_INT4_OUTPUT_H;
    output_dims.c = CONV_2_INT4_OUT_CH;

    conv_params.padding.w = CONV_2_INT4_PAD_X;
    conv_params.padding.h = CONV_2_INT4_PAD_Y;
    conv_params.stride.w = CONV_2_INT4_STRIDE_X;
    conv_params.stride.h = CONV_2_INT4_STRIDE_Y;
    conv_params.dilation.w = CONV_2_INT4_DILATION_X;
    conv_params.dilation.h = CONV_2_INT4_DILATION_Y;
    conv_params.input_offset = CONV_2_INT4_INPUT_OFFSET;
    conv_params.output_offset = CONV_2_INT4_OUTPUT_OFFSET;
    conv_params.activation.min = CONV_2_INT4_OUT_ACTIVATION_MIN;
    conv_params.activation.max = CONV_2_INT4_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)conv_2_int4_output_mult;
    quant_params.shift = (int32_t *)conv_2_int4_output_shift;

    int32_t buf_size = riscv_convolve_s4_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_s4_conv_2",
              "in=" STR(CONV_2_INT4_INPUT_W) "x" STR(CONV_2_INT4_INPUT_H) "x" STR(CONV_2_INT4_IN_CH)
              " filt=" STR(CONV_2_INT4_FILTER_X) "x" STR(CONV_2_INT4_FILTER_Y)
              " stride=" STR(CONV_2_INT4_STRIDE_X) "x" STR(CONV_2_INT4_STRIDE_Y)
              " out=" STR(CONV_2_INT4_OUTPUT_W) "x" STR(CONV_2_INT4_OUTPUT_H) "x" STR(CONV_2_INT4_OUT_CH),
              { (void)0; },
              {
                  riscv_convolve_s4(&ctx,
                                    &conv_params,
                                    &quant_params,
                                    &input_dims,
                                    input_data,
                                    &filter_dims,
                                    kernel_data,
                                    &bias_dims,
                                    bias_data,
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

static void bench_convolve_s4_conv_3(void)
{
    int8_t output[CONV_3_INT4_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_conv_params conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims;
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = conv_3_int4_biases;
    const int8_t *kernel_data = conv_3_int4_weights;
    const int8_t *input_data = conv_3_int4_input;

    input_dims.n = CONV_3_INT4_INPUT_BATCHES;
    input_dims.w = CONV_3_INT4_INPUT_W;
    input_dims.h = CONV_3_INT4_INPUT_H;
    input_dims.c = CONV_3_INT4_IN_CH;
    filter_dims.w = CONV_3_INT4_FILTER_X;
    filter_dims.h = CONV_3_INT4_FILTER_Y;
    filter_dims.c = CONV_3_INT4_IN_CH;
    output_dims.w = CONV_3_INT4_OUTPUT_W;
    output_dims.h = CONV_3_INT4_OUTPUT_H;
    output_dims.c = CONV_3_INT4_OUT_CH;

    conv_params.padding.w = CONV_3_INT4_PAD_X;
    conv_params.padding.h = CONV_3_INT4_PAD_Y;
    conv_params.stride.w = CONV_3_INT4_STRIDE_X;
    conv_params.stride.h = CONV_3_INT4_STRIDE_Y;
    conv_params.dilation.w = CONV_3_INT4_DILATION_X;
    conv_params.dilation.h = CONV_3_INT4_DILATION_Y;
    conv_params.input_offset = CONV_3_INT4_INPUT_OFFSET;
    conv_params.output_offset = CONV_3_INT4_OUTPUT_OFFSET;
    conv_params.activation.min = CONV_3_INT4_OUT_ACTIVATION_MIN;
    conv_params.activation.max = CONV_3_INT4_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)conv_3_int4_output_mult;
    quant_params.shift = (int32_t *)conv_3_int4_output_shift;

    int32_t buf_size = riscv_convolve_s4_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_s4_conv_3",
              "in=" STR(CONV_3_INT4_INPUT_W) "x" STR(CONV_3_INT4_INPUT_H) "x" STR(CONV_3_INT4_IN_CH)
              " filt=" STR(CONV_3_INT4_FILTER_X) "x" STR(CONV_3_INT4_FILTER_Y)
              " stride=" STR(CONV_3_INT4_STRIDE_X) "x" STR(CONV_3_INT4_STRIDE_Y)
              " out=" STR(CONV_3_INT4_OUTPUT_W) "x" STR(CONV_3_INT4_OUTPUT_H) "x" STR(CONV_3_INT4_OUT_CH),
              { (void)0; },
              {
                  riscv_convolve_s4(&ctx,
                                    &conv_params,
                                    &quant_params,
                                    &input_dims,
                                    input_data,
                                    &filter_dims,
                                    kernel_data,
                                    &bias_dims,
                                    bias_data,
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

static void bench_convolve_1x1_s4_fast_kernel1x1(void)
{
    int8_t output[KERNEL1X1_INT4_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_conv_params conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims;
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = kernel1x1_int4_biases;
    const int8_t *kernel_data = kernel1x1_int4_weights;
    const int8_t *input_data = kernel1x1_int4_input;

    input_dims.n = KERNEL1X1_INT4_INPUT_BATCHES;
    input_dims.h = KERNEL1X1_INT4_INPUT_H;
    input_dims.w = KERNEL1X1_INT4_INPUT_W;
    input_dims.c = KERNEL1X1_INT4_IN_CH;
    filter_dims.n = KERNEL1X1_INT4_OUT_CH;
    filter_dims.h = KERNEL1X1_INT4_FILTER_Y;
    filter_dims.w = KERNEL1X1_INT4_FILTER_X;
    filter_dims.c = KERNEL1X1_INT4_IN_CH;
    output_dims.n = KERNEL1X1_INT4_INPUT_BATCHES;
    output_dims.h = KERNEL1X1_INT4_OUTPUT_H;
    output_dims.w = KERNEL1X1_INT4_OUTPUT_W;
    output_dims.c = KERNEL1X1_INT4_OUT_CH;

    conv_params.padding.h = KERNEL1X1_INT4_PAD_Y;
    conv_params.padding.w = KERNEL1X1_INT4_PAD_X;
    conv_params.stride.h = KERNEL1X1_INT4_STRIDE_Y;
    conv_params.stride.w = KERNEL1X1_INT4_STRIDE_X;
    conv_params.dilation.w = KERNEL1X1_INT4_DILATION_X;
    conv_params.dilation.h = KERNEL1X1_INT4_DILATION_Y;

    bias_dims.n = 1;
    bias_dims.h = 1;
    bias_dims.w = 1;
    bias_dims.c = output_dims.c;

    conv_params.input_offset = KERNEL1X1_INT4_INPUT_OFFSET;
    conv_params.output_offset = KERNEL1X1_INT4_OUTPUT_OFFSET;
    conv_params.activation.min = KERNEL1X1_INT4_OUT_ACTIVATION_MIN;
    conv_params.activation.max = KERNEL1X1_INT4_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)kernel1x1_int4_output_mult;
    quant_params.shift = (int32_t *)kernel1x1_int4_output_shift;

    const int32_t buf_size = riscv_convolve_1x1_s4_fast_get_buffer_size(&input_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_1x1_s4_fast_kernel1x1",
              "in=" STR(KERNEL1X1_INT4_INPUT_W) "x" STR(KERNEL1X1_INT4_INPUT_H) "x" STR(KERNEL1X1_INT4_IN_CH)
              " filt=1x1"
              " stride=" STR(KERNEL1X1_INT4_STRIDE_X) "x" STR(KERNEL1X1_INT4_STRIDE_Y)
              " out=" STR(KERNEL1X1_INT4_OUTPUT_W) "x" STR(KERNEL1X1_INT4_OUTPUT_H) "x" STR(KERNEL1X1_INT4_OUT_CH),
              { (void)0; },
              {
                  riscv_convolve_1x1_s4_fast(&ctx,
                                             &conv_params,
                                             &quant_params,
                                             &input_dims,
                                             input_data,
                                             &filter_dims,
                                             kernel_data,
                                             &bias_dims,
                                             bias_data,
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

/* Typical s4 conv: in=10x49x1, filt=4x10, stride=2x2, out=5x25x64 (DS-CNN-S layer 1 shape, int4 weights) */
#define TYPICAL_S4_INPUT_W  10
#define TYPICAL_S4_INPUT_H  49
#define TYPICAL_S4_IN_CH     1
#define TYPICAL_S4_FILTER_X  4
#define TYPICAL_S4_FILTER_Y 10
#define TYPICAL_S4_STRIDE_X  2
#define TYPICAL_S4_STRIDE_Y  2
#define TYPICAL_S4_PAD_X     1
#define TYPICAL_S4_PAD_Y     5
#define TYPICAL_S4_OUTPUT_W  5
#define TYPICAL_S4_OUTPUT_H 25
#define TYPICAL_S4_OUT_CH   64

static int8_t  typical_s4_input[TYPICAL_S4_INPUT_W * TYPICAL_S4_INPUT_H * TYPICAL_S4_IN_CH];
static int8_t  typical_s4_weights[(TYPICAL_S4_FILTER_X * TYPICAL_S4_FILTER_Y * TYPICAL_S4_IN_CH * TYPICAL_S4_OUT_CH + 1) / 2];
static int32_t typical_s4_bias[TYPICAL_S4_OUT_CH];
static int32_t typical_s4_mult[TYPICAL_S4_OUT_CH];
static int32_t typical_s4_shift[TYPICAL_S4_OUT_CH];
static int8_t  typical_s4_output[TYPICAL_S4_OUTPUT_W * TYPICAL_S4_OUTPUT_H * TYPICAL_S4_OUT_CH];

static void bench_convolve_s4_typical(void)
{
    const int in_size  = TYPICAL_S4_INPUT_W * TYPICAL_S4_INPUT_H * TYPICAL_S4_IN_CH;
    const int ker_size = (TYPICAL_S4_FILTER_X * TYPICAL_S4_FILTER_Y * TYPICAL_S4_IN_CH * TYPICAL_S4_OUT_CH + 1) / 2;
    for (int i = 0; i < in_size; i++)
        typical_s4_input[i] = (int8_t)(i % 9 - 4);
    for (int i = 0; i < ker_size; i++)
        typical_s4_weights[i] = (int8_t)(i % 3 - 1);
    for (int i = 0; i < TYPICAL_S4_OUT_CH; i++)
    {
        typical_s4_bias[i]  = 0;
        typical_s4_mult[i]  = 1073741824;
        typical_s4_shift[i] = -8;
    }

    cmsis_nn_context ctx;
    cmsis_nn_conv_params conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {0};
    cmsis_nn_dims output_dims;

    input_dims.n  = 1;
    input_dims.w  = TYPICAL_S4_INPUT_W;
    input_dims.h  = TYPICAL_S4_INPUT_H;
    input_dims.c  = TYPICAL_S4_IN_CH;
    filter_dims.w = TYPICAL_S4_FILTER_X;
    filter_dims.h = TYPICAL_S4_FILTER_Y;
    filter_dims.c = TYPICAL_S4_IN_CH;
    output_dims.w = TYPICAL_S4_OUTPUT_W;
    output_dims.h = TYPICAL_S4_OUTPUT_H;
    output_dims.c = TYPICAL_S4_OUT_CH;

    conv_params.padding.w     = TYPICAL_S4_PAD_X;
    conv_params.padding.h     = TYPICAL_S4_PAD_Y;
    conv_params.stride.w      = TYPICAL_S4_STRIDE_X;
    conv_params.stride.h      = TYPICAL_S4_STRIDE_Y;
    conv_params.dilation.w    = 1;
    conv_params.dilation.h    = 1;
    conv_params.input_offset  = 128;
    conv_params.output_offset = -128;
    conv_params.activation.min = -128;
    conv_params.activation.max =  127;
    quant_params.multiplier = typical_s4_mult;
    quant_params.shift      = typical_s4_shift;

    int32_t buf_size = riscv_convolve_s4_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf  = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_s4_typical",
                    "in=" STR(TYPICAL_S4_INPUT_W) "x" STR(TYPICAL_S4_INPUT_H) "x" STR(TYPICAL_S4_IN_CH)
                    " filt=" STR(TYPICAL_S4_FILTER_X) "x" STR(TYPICAL_S4_FILTER_Y)
                    " stride=" STR(TYPICAL_S4_STRIDE_X) "x" STR(TYPICAL_S4_STRIDE_Y)
                    " out=" STR(TYPICAL_S4_OUTPUT_W) "x" STR(TYPICAL_S4_OUTPUT_H) "x" STR(TYPICAL_S4_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_s4(&ctx,
                                          &conv_params,
                                          &quant_params,
                                          &input_dims,
                                          typical_s4_input,
                                          &filter_dims,
                                          typical_s4_weights,
                                          &bias_dims,
                                          typical_s4_bias,
                                          &output_dims,
                                          typical_s4_output);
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
    printf("CMSIS-NN Benchmark: convolve_s4 (and 1x1_s4_fast)\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_convolve_s4_basic();
    bench_convolve_s4_stride2pad1();
    bench_convolve_s4_conv_2();
    bench_convolve_s4_conv_3();
    bench_convolve_1x1_s4_fast_kernel1x1();
    bench_convolve_s4_typical();
    return 0;
}
