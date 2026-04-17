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

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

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

    BENCH_RUN("depthwise_conv_s4_generic",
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

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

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

    BENCH_RUN("depthwise_conv_s4_generic_2",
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

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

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

    BENCH_RUN("depthwise_conv_s4_opt_1",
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

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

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

    BENCH_RUN("depthwise_conv_s4_opt_2",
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

int main(void)
{
    printf("CMSIS-NN Benchmark: depthwise_conv_s4 (and _opt)\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_depthwise_conv_s4_generic();
    bench_depthwise_conv_s4_generic_2();
    bench_depthwise_conv_s4_opt_1();
    bench_depthwise_conv_s4_opt_2();
    return 0;
}
