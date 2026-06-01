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

#include "TestData/depthwise_int4_generic/test_data.h"
#include "TestData/depthwise_int4_generic_2/test_data.h"
#include "TestData/depthwise_int4_1/test_data.h"
#include "TestData/depthwise_int4_2/test_data.h"

static void bench_depthwise_conv_s4_generic(void)
{
    int8_t output[DEPTHWISE_INT4_GENERIC_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_dw_conv_params dw_conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims = {};
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = depthwise_int4_generic_biases;
    const int8_t *kernel_data = depthwise_int4_generic_weights;
    const int8_t *input_data = depthwise_int4_generic_input;

    input_dims.n = DEPTHWISE_INT4_GENERIC_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_INT4_GENERIC_INPUT_W;
    input_dims.h = DEPTHWISE_INT4_GENERIC_INPUT_H;
    input_dims.c = DEPTHWISE_INT4_GENERIC_IN_CH;
    filter_dims.w = DEPTHWISE_INT4_GENERIC_FILTER_X;
    filter_dims.h = DEPTHWISE_INT4_GENERIC_FILTER_Y;
    output_dims.w = DEPTHWISE_INT4_GENERIC_OUTPUT_W;
    output_dims.h = DEPTHWISE_INT4_GENERIC_OUTPUT_H;
    output_dims.c = DEPTHWISE_INT4_GENERIC_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_INT4_GENERIC_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_INT4_GENERIC_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_INT4_GENERIC_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_INT4_GENERIC_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_INT4_GENERIC_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_INT4_GENERIC_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_INT4_GENERIC_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_INT4_GENERIC_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_INT4_GENERIC_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_INT4_GENERIC_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_INT4_GENERIC_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_int4_generic_output_mult;
    quant_params.shift = (int32_t *)depthwise_int4_generic_output_shift;

    ctx.size = riscv_depthwise_conv_wrapper_s4_get_buffer_size(&dw_conv_params, &input_dims, &filter_dims, &output_dims);
    ctx.buf = ctx.size > 0 ? malloc(ctx.size) : NULL;

    BENCH_RUN_SHAPE("depthwise_conv_s4_generic",
              "in=" STR(DEPTHWISE_INT4_GENERIC_INPUT_W) "x" STR(DEPTHWISE_INT4_GENERIC_INPUT_H) "x" STR(DEPTHWISE_INT4_GENERIC_IN_CH)
              " filt=" STR(DEPTHWISE_INT4_GENERIC_FILTER_X) "x" STR(DEPTHWISE_INT4_GENERIC_FILTER_Y)
              " stride=" STR(DEPTHWISE_INT4_GENERIC_STRIDE_X) "x" STR(DEPTHWISE_INT4_GENERIC_STRIDE_Y)
              " out=" STR(DEPTHWISE_INT4_GENERIC_OUTPUT_W) "x" STR(DEPTHWISE_INT4_GENERIC_OUTPUT_H) "x" STR(DEPTHWISE_INT4_GENERIC_OUT_CH),
              { (void)0; },
              {
                  riscv_depthwise_conv_s4(&ctx,
                                          &dw_conv_params,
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
                      memset(ctx.buf, 0, ctx.size);
                      free(ctx.buf);
                  }
              });
}

static void bench_depthwise_conv_s4_generic_2(void)
{
    int8_t output[DEPTHWISE_INT4_GENERIC_2_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_dw_conv_params dw_conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims = {};
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = depthwise_int4_generic_2_biases;
    const int8_t *kernel_data = depthwise_int4_generic_2_weights;
    const int8_t *input_data = depthwise_int4_generic_2_input;

    input_dims.n = DEPTHWISE_INT4_GENERIC_2_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_INT4_GENERIC_2_INPUT_W;
    input_dims.h = DEPTHWISE_INT4_GENERIC_2_INPUT_H;
    input_dims.c = DEPTHWISE_INT4_GENERIC_2_IN_CH;
    filter_dims.w = DEPTHWISE_INT4_GENERIC_2_FILTER_X;
    filter_dims.h = DEPTHWISE_INT4_GENERIC_2_FILTER_Y;
    output_dims.w = DEPTHWISE_INT4_GENERIC_2_OUTPUT_W;
    output_dims.h = DEPTHWISE_INT4_GENERIC_2_OUTPUT_H;
    output_dims.c = DEPTHWISE_INT4_GENERIC_2_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_INT4_GENERIC_2_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_INT4_GENERIC_2_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_INT4_GENERIC_2_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_INT4_GENERIC_2_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_INT4_GENERIC_2_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_INT4_GENERIC_2_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_INT4_GENERIC_2_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_INT4_GENERIC_2_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_INT4_GENERIC_2_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_INT4_GENERIC_2_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_INT4_GENERIC_2_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_int4_generic_2_output_mult;
    quant_params.shift = (int32_t *)depthwise_int4_generic_2_output_shift;

    ctx.size = riscv_depthwise_conv_wrapper_s4_get_buffer_size(&dw_conv_params, &input_dims, &filter_dims, &output_dims);
    ctx.buf = ctx.size > 0 ? malloc(ctx.size) : NULL;

    BENCH_RUN_SHAPE("depthwise_conv_s4_generic_2",
              "in=" STR(DEPTHWISE_INT4_GENERIC_2_INPUT_W) "x" STR(DEPTHWISE_INT4_GENERIC_2_INPUT_H) "x" STR(DEPTHWISE_INT4_GENERIC_2_IN_CH)
              " filt=" STR(DEPTHWISE_INT4_GENERIC_2_FILTER_X) "x" STR(DEPTHWISE_INT4_GENERIC_2_FILTER_Y)
              " stride=" STR(DEPTHWISE_INT4_GENERIC_2_STRIDE_X) "x" STR(DEPTHWISE_INT4_GENERIC_2_STRIDE_Y)
              " out=" STR(DEPTHWISE_INT4_GENERIC_2_OUTPUT_W) "x" STR(DEPTHWISE_INT4_GENERIC_2_OUTPUT_H) "x" STR(DEPTHWISE_INT4_GENERIC_2_OUT_CH),
              { (void)0; },
              {
                  riscv_depthwise_conv_s4(&ctx,
                                          &dw_conv_params,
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
                      memset(ctx.buf, 0, ctx.size);
                      free(ctx.buf);
                  }
              });
}

static void bench_depthwise_conv_s4_opt_1(void)
{
    int8_t output[DEPTHWISE_INT4_1_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_dw_conv_params dw_conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims = {};
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = depthwise_int4_1_biases;
    const int8_t *kernel_data = depthwise_int4_1_weights;
    const int8_t *input_data = depthwise_int4_1_input;

    input_dims.n = DEPTHWISE_INT4_1_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_INT4_1_INPUT_W;
    input_dims.h = DEPTHWISE_INT4_1_INPUT_H;
    input_dims.c = DEPTHWISE_INT4_1_IN_CH;
    filter_dims.w = DEPTHWISE_INT4_1_FILTER_X;
    filter_dims.h = DEPTHWISE_INT4_1_FILTER_Y;
    output_dims.w = DEPTHWISE_INT4_1_OUTPUT_W;
    output_dims.h = DEPTHWISE_INT4_1_OUTPUT_H;
    output_dims.c = DEPTHWISE_INT4_1_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_INT4_1_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_INT4_1_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_INT4_1_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_INT4_1_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_INT4_1_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_INT4_1_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_INT4_1_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_INT4_1_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_INT4_1_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_INT4_1_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_INT4_1_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_int4_1_output_mult;
    quant_params.shift = (int32_t *)depthwise_int4_1_output_shift;

    ctx.size = riscv_depthwise_conv_s4_opt_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = ctx.size > 0 ? malloc(ctx.size) : NULL;

    BENCH_RUN_SHAPE("depthwise_conv_s4_opt_1",
              "in=" STR(DEPTHWISE_INT4_1_INPUT_W) "x" STR(DEPTHWISE_INT4_1_INPUT_H) "x" STR(DEPTHWISE_INT4_1_IN_CH)
              " filt=" STR(DEPTHWISE_INT4_1_FILTER_X) "x" STR(DEPTHWISE_INT4_1_FILTER_Y)
              " stride=" STR(DEPTHWISE_INT4_1_STRIDE_X) "x" STR(DEPTHWISE_INT4_1_STRIDE_Y)
              " out=" STR(DEPTHWISE_INT4_1_OUTPUT_W) "x" STR(DEPTHWISE_INT4_1_OUTPUT_H) "x" STR(DEPTHWISE_INT4_1_OUT_CH),
              { (void)0; },
              {
                  riscv_depthwise_conv_s4_opt(&ctx,
                                              &dw_conv_params,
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
                      memset(ctx.buf, 0, ctx.size);
                      free(ctx.buf);
                  }
              });
}

static void bench_depthwise_conv_s4_opt_2(void)
{
    int8_t output[DEPTHWISE_INT4_2_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_dw_conv_params dw_conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims = {};
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = depthwise_int4_2_biases;
    const int8_t *kernel_data = depthwise_int4_2_weights;
    const int8_t *input_data = depthwise_int4_2_input;

    input_dims.n = DEPTHWISE_INT4_2_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_INT4_2_INPUT_W;
    input_dims.h = DEPTHWISE_INT4_2_INPUT_H;
    input_dims.c = DEPTHWISE_INT4_2_IN_CH;
    filter_dims.w = DEPTHWISE_INT4_2_FILTER_X;
    filter_dims.h = DEPTHWISE_INT4_2_FILTER_Y;
    output_dims.w = DEPTHWISE_INT4_2_OUTPUT_W;
    output_dims.h = DEPTHWISE_INT4_2_OUTPUT_H;
    output_dims.c = DEPTHWISE_INT4_2_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_INT4_2_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_INT4_2_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_INT4_2_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_INT4_2_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_INT4_2_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_INT4_2_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_INT4_2_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_INT4_2_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_INT4_2_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_INT4_2_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_INT4_2_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_int4_2_output_mult;
    quant_params.shift = (int32_t *)depthwise_int4_2_output_shift;

    ctx.size = riscv_depthwise_conv_s4_opt_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = ctx.size > 0 ? malloc(ctx.size) : NULL;

    BENCH_RUN_SHAPE("depthwise_conv_s4_opt_2",
              "in=" STR(DEPTHWISE_INT4_2_INPUT_W) "x" STR(DEPTHWISE_INT4_2_INPUT_H) "x" STR(DEPTHWISE_INT4_2_IN_CH)
              " filt=" STR(DEPTHWISE_INT4_2_FILTER_X) "x" STR(DEPTHWISE_INT4_2_FILTER_Y)
              " stride=" STR(DEPTHWISE_INT4_2_STRIDE_X) "x" STR(DEPTHWISE_INT4_2_STRIDE_Y)
              " out=" STR(DEPTHWISE_INT4_2_OUTPUT_W) "x" STR(DEPTHWISE_INT4_2_OUTPUT_H) "x" STR(DEPTHWISE_INT4_2_OUT_CH),
              { (void)0; },
              {
                  riscv_depthwise_conv_s4_opt(&ctx,
                                              &dw_conv_params,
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
                      memset(ctx.buf, 0, ctx.size);
                      free(ctx.buf);
                  }
              });
}

/* Typical s4 depthwise opt: in=25x5x64, filt=3x3, stride=1x1, pad=1x1, ch_mult=1, out=25x5x64 */
#define TYPICAL_DWS4_INPUT_W  25
#define TYPICAL_DWS4_INPUT_H   5
#define TYPICAL_DWS4_IN_CH    64
#define TYPICAL_DWS4_FILTER_X  3
#define TYPICAL_DWS4_FILTER_Y  3
#define TYPICAL_DWS4_STRIDE_X  1
#define TYPICAL_DWS4_STRIDE_Y  1
#define TYPICAL_DWS4_PAD_X     1
#define TYPICAL_DWS4_PAD_Y     1
#define TYPICAL_DWS4_OUTPUT_W 25
#define TYPICAL_DWS4_OUTPUT_H  5
#define TYPICAL_DWS4_OUT_CH   64

static int8_t  typical_dws4_input[TYPICAL_DWS4_INPUT_W * TYPICAL_DWS4_INPUT_H * TYPICAL_DWS4_IN_CH];
static int8_t  typical_dws4_weights[(TYPICAL_DWS4_FILTER_X * TYPICAL_DWS4_FILTER_Y * TYPICAL_DWS4_IN_CH + 1) / 2];
static int32_t typical_dws4_bias[TYPICAL_DWS4_OUT_CH];
static int32_t typical_dws4_mult[TYPICAL_DWS4_OUT_CH];
static int32_t typical_dws4_shift[TYPICAL_DWS4_OUT_CH];
static int8_t  typical_dws4_output[TYPICAL_DWS4_OUTPUT_W * TYPICAL_DWS4_OUTPUT_H * TYPICAL_DWS4_OUT_CH];

static void bench_depthwise_conv_s4_opt_typical(void)
{
    const int in_size  = TYPICAL_DWS4_INPUT_W * TYPICAL_DWS4_INPUT_H * TYPICAL_DWS4_IN_CH;
    const int ker_size = (TYPICAL_DWS4_FILTER_X * TYPICAL_DWS4_FILTER_Y * TYPICAL_DWS4_IN_CH + 1) / 2;
    for (int i = 0; i < in_size; i++)
        typical_dws4_input[i] = (int8_t)(i % 9 - 4);
    for (int i = 0; i < ker_size; i++)
        typical_dws4_weights[i] = (int8_t)(i % 3 - 1);
    for (int i = 0; i < TYPICAL_DWS4_OUT_CH; i++)
    {
        typical_dws4_bias[i]  = 0;
        typical_dws4_mult[i]  = 1073741824;
        typical_dws4_shift[i] = -8;
    }

    xtsis_nn_context ctx;
    xtsis_nn_dw_conv_params dw_conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims = {0};
    xtsis_nn_dims output_dims;

    input_dims.n  = 1;
    input_dims.w  = TYPICAL_DWS4_INPUT_W;
    input_dims.h  = TYPICAL_DWS4_INPUT_H;
    input_dims.c  = TYPICAL_DWS4_IN_CH;
    filter_dims.w = TYPICAL_DWS4_FILTER_X;
    filter_dims.h = TYPICAL_DWS4_FILTER_Y;
    output_dims.w = TYPICAL_DWS4_OUTPUT_W;
    output_dims.h = TYPICAL_DWS4_OUTPUT_H;
    output_dims.c = TYPICAL_DWS4_OUT_CH;

    dw_conv_params.padding.w     = TYPICAL_DWS4_PAD_X;
    dw_conv_params.padding.h     = TYPICAL_DWS4_PAD_Y;
    dw_conv_params.stride.w      = TYPICAL_DWS4_STRIDE_X;
    dw_conv_params.stride.h      = TYPICAL_DWS4_STRIDE_Y;
    dw_conv_params.dilation.w    = 1;
    dw_conv_params.dilation.h    = 1;
    dw_conv_params.ch_mult       = 1;
    dw_conv_params.input_offset  = 128;
    dw_conv_params.output_offset = -128;
    dw_conv_params.activation.min = -128;
    dw_conv_params.activation.max =  127;
    quant_params.multiplier = typical_dws4_mult;
    quant_params.shift      = typical_dws4_shift;

    ctx.size = riscv_depthwise_conv_s4_opt_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = ctx.size > 0 ? malloc(ctx.size) : NULL;

    BENCH_RUN_SHAPE("depthwise_conv_s4_opt_typical",
                    "in=" STR(TYPICAL_DWS4_INPUT_W) "x" STR(TYPICAL_DWS4_INPUT_H) "x" STR(TYPICAL_DWS4_IN_CH)
                    " filt=" STR(TYPICAL_DWS4_FILTER_X) "x" STR(TYPICAL_DWS4_FILTER_Y)
                    " stride=" STR(TYPICAL_DWS4_STRIDE_X) "x" STR(TYPICAL_DWS4_STRIDE_Y)
                    " out=" STR(TYPICAL_DWS4_OUTPUT_W) "x" STR(TYPICAL_DWS4_OUTPUT_H) "x" STR(TYPICAL_DWS4_OUT_CH),
                    { (void)0; },
                    {
                        riscv_depthwise_conv_s4_opt(&ctx,
                                                    &dw_conv_params,
                                                    &quant_params,
                                                    &input_dims,
                                                    typical_dws4_input,
                                                    &filter_dims,
                                                    typical_dws4_weights,
                                                    &bias_dims,
                                                    typical_dws4_bias,
                                                    &output_dims,
                                                    typical_dws4_output);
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
    printf("xtsis-nn Benchmark: depthwise_conv_s4 (and _opt)\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_depthwise_conv_s4_generic();
    bench_depthwise_conv_s4_generic_2();
    bench_depthwise_conv_s4_opt_1();
    bench_depthwise_conv_s4_opt_2();
    bench_depthwise_conv_s4_opt_typical();
    return 0;
}
