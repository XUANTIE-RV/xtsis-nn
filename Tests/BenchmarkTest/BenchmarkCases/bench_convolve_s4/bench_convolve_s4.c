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

    BENCH_RUN("convolve_s4_basic",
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

    BENCH_RUN("convolve_s4_stride2pad1",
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

    BENCH_RUN("convolve_s4_conv_2",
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

    BENCH_RUN("convolve_s4_conv_3",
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

    BENCH_RUN("convolve_1x1_s4_fast_kernel1x1",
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
    return 0;
}
