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

#include "TestData/depthwise_2/test_data.h"
#include "TestData/depthwise_dilation/test_data.h"
#include "TestData/depthwise_mult_batches/test_data.h"
#include "TestData/depthwise_kernel_3x3/test_data.h"
#include "TestData/depthwise_kernel_3x3_typical/test_data.h"
#include "TestData/depthwise_eq_in_out_ch/test_data.h"
#include "TestData/depthwise_null_bias_1/test_data.h"

static inline const int32_t *get_bias_address(const int32_t *bias, int32_t size)
{
    const int32_t *return_bias = NULL;
    for (int i = 0; i < size; i++)
    {
        if (bias[i] != 0)
        {
            return_bias = bias;
            break;
        }
    }
    return return_bias;
}

static void bench_depthwise_conv_s8_depthwise_2(void)
{
    int8_t output[DEPTHWISE_2_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = get_bias_address(depthwise_2_biases, DEPTHWISE_2_OUT_CH);
    const int8_t *kernel_data = depthwise_2_weights;
    const int8_t *input_data = depthwise_2_input;

    input_dims.n = DEPTHWISE_2_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_2_INPUT_W;
    input_dims.h = DEPTHWISE_2_INPUT_H;
    input_dims.c = DEPTHWISE_2_IN_CH;
    filter_dims.w = DEPTHWISE_2_FILTER_X;
    filter_dims.h = DEPTHWISE_2_FILTER_Y;
    output_dims.w = DEPTHWISE_2_OUTPUT_W;
    output_dims.h = DEPTHWISE_2_OUTPUT_H;
    output_dims.c = DEPTHWISE_2_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_2_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_2_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_2_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_2_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_2_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_2_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_2_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_2_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_2_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_2_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_2_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_2_output_mult;
    quant_params.shift = (int32_t *)depthwise_2_output_shift;

    ctx.buf = NULL;
    ctx.size = 0;

    BENCH_RUN_SHAPE("depthwise_conv_s8_depthwise_2",
                    "in=" STR(DEPTHWISE_2_INPUT_W) "x" STR(DEPTHWISE_2_INPUT_H) "x" STR(DEPTHWISE_2_IN_CH)
                    " filt=" STR(DEPTHWISE_2_FILTER_X) "x" STR(DEPTHWISE_2_FILTER_Y)
                    " stride=" STR(DEPTHWISE_2_STRIDE_X) "x" STR(DEPTHWISE_2_STRIDE_Y)
                    " ch_mult=" STR(DEPTHWISE_2_CH_MULT)
                    " out=" STR(DEPTHWISE_2_OUTPUT_W) "x" STR(DEPTHWISE_2_OUTPUT_H) "x" STR(DEPTHWISE_2_OUT_CH),
                    { (void)0; },
                    {
                        riscv_depthwise_conv_s8(&ctx,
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
                    { (void)0; });
}

static void bench_depthwise_conv_s8_mult_batches(void)
{
    int8_t output[DEPTHWISE_MULT_BATCHES_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = get_bias_address(depthwise_mult_batches_biases, DEPTHWISE_MULT_BATCHES_OUT_CH);
    const int8_t *kernel_data = depthwise_mult_batches_weights;
    const int8_t *input_data = depthwise_mult_batches_input;

    input_dims.n = DEPTHWISE_MULT_BATCHES_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_MULT_BATCHES_INPUT_W;
    input_dims.h = DEPTHWISE_MULT_BATCHES_INPUT_H;
    input_dims.c = DEPTHWISE_MULT_BATCHES_IN_CH;
    filter_dims.w = DEPTHWISE_MULT_BATCHES_FILTER_X;
    filter_dims.h = DEPTHWISE_MULT_BATCHES_FILTER_Y;
    output_dims.w = DEPTHWISE_MULT_BATCHES_OUTPUT_W;
    output_dims.h = DEPTHWISE_MULT_BATCHES_OUTPUT_H;
    output_dims.c = DEPTHWISE_MULT_BATCHES_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_MULT_BATCHES_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_MULT_BATCHES_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_MULT_BATCHES_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_MULT_BATCHES_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_MULT_BATCHES_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_MULT_BATCHES_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_MULT_BATCHES_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_MULT_BATCHES_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_MULT_BATCHES_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_MULT_BATCHES_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_MULT_BATCHES_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_mult_batches_output_mult;
    quant_params.shift = (int32_t *)depthwise_mult_batches_output_shift;

    ctx.buf = NULL;
    ctx.size = 0;

    BENCH_RUN_SHAPE("depthwise_conv_s8_mult_batches",
                    "in=" STR(DEPTHWISE_MULT_BATCHES_INPUT_W) "x" STR(DEPTHWISE_MULT_BATCHES_INPUT_H) "x" STR(DEPTHWISE_MULT_BATCHES_IN_CH)
                    " batch=" STR(DEPTHWISE_MULT_BATCHES_INPUT_BATCHES)
                    " filt=" STR(DEPTHWISE_MULT_BATCHES_FILTER_X) "x" STR(DEPTHWISE_MULT_BATCHES_FILTER_Y)
                    " out=" STR(DEPTHWISE_MULT_BATCHES_OUTPUT_W) "x" STR(DEPTHWISE_MULT_BATCHES_OUTPUT_H) "x" STR(DEPTHWISE_MULT_BATCHES_OUT_CH),
                    { (void)0; },
                    {
                        riscv_depthwise_conv_s8(&ctx,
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
                    { (void)0; });
}

static void bench_depthwise_conv_s8_dilation(void)
{
    int8_t output[DEPTHWISE_DILATION_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = get_bias_address(depthwise_dilation_biases, DEPTHWISE_DILATION_OUT_CH);
    const int8_t *kernel_data = depthwise_dilation_weights;
    const int8_t *input_data = depthwise_dilation_input;

    input_dims.n = DEPTHWISE_DILATION_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_DILATION_INPUT_W;
    input_dims.h = DEPTHWISE_DILATION_INPUT_H;
    input_dims.c = DEPTHWISE_DILATION_IN_CH;
    filter_dims.w = DEPTHWISE_DILATION_FILTER_X;
    filter_dims.h = DEPTHWISE_DILATION_FILTER_Y;
    output_dims.w = DEPTHWISE_DILATION_OUTPUT_W;
    output_dims.h = DEPTHWISE_DILATION_OUTPUT_H;
    output_dims.c = DEPTHWISE_DILATION_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_DILATION_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_DILATION_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_DILATION_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_DILATION_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_DILATION_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_DILATION_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_DILATION_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_DILATION_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_DILATION_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_DILATION_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_DILATION_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_dilation_output_mult;
    quant_params.shift = (int32_t *)depthwise_dilation_output_shift;

    ctx.buf = NULL;
    ctx.size = 0;

    BENCH_RUN_SHAPE("depthwise_conv_s8_dilation",
                    "in=" STR(DEPTHWISE_DILATION_INPUT_W) "x" STR(DEPTHWISE_DILATION_INPUT_H) "x" STR(DEPTHWISE_DILATION_IN_CH)
                    " filt=" STR(DEPTHWISE_DILATION_FILTER_X) "x" STR(DEPTHWISE_DILATION_FILTER_Y)
                    " dilation=" STR(DEPTHWISE_DILATION_DILATION_X) "x" STR(DEPTHWISE_DILATION_DILATION_Y)
                    " out=" STR(DEPTHWISE_DILATION_OUTPUT_W) "x" STR(DEPTHWISE_DILATION_OUTPUT_H) "x" STR(DEPTHWISE_DILATION_OUT_CH),
                    { (void)0; },
                    {
                        riscv_depthwise_conv_s8(&ctx,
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
                    { (void)0; });
}

/* 3x3 specialized path (small correctness case): ch_mult=1, 3x3 kernel, pad<=1, batch=1, dilation=1
 * -> riscv_depthwise_conv_3x3_s8 */
static void bench_depthwise_conv_s8_kernel_3x3(void)
{
    int8_t output[DEPTHWISE_KERNEL_3X3_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = get_bias_address(depthwise_kernel_3x3_biases, DEPTHWISE_KERNEL_3X3_OUT_CH);
    const int8_t *kernel_data = depthwise_kernel_3x3_weights;
    const int8_t *input_data = depthwise_kernel_3x3_input;

    input_dims.n = DEPTHWISE_KERNEL_3X3_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_KERNEL_3X3_INPUT_W;
    input_dims.h = DEPTHWISE_KERNEL_3X3_INPUT_H;
    input_dims.c = DEPTHWISE_KERNEL_3X3_IN_CH;
    filter_dims.w = DEPTHWISE_KERNEL_3X3_FILTER_X;
    filter_dims.h = DEPTHWISE_KERNEL_3X3_FILTER_Y;
    output_dims.w = DEPTHWISE_KERNEL_3X3_OUTPUT_W;
    output_dims.h = DEPTHWISE_KERNEL_3X3_OUTPUT_H;
    output_dims.c = DEPTHWISE_KERNEL_3X3_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_KERNEL_3X3_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_KERNEL_3X3_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_KERNEL_3X3_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_KERNEL_3X3_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_KERNEL_3X3_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_KERNEL_3X3_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_KERNEL_3X3_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_KERNEL_3X3_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_KERNEL_3X3_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_KERNEL_3X3_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_KERNEL_3X3_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_kernel_3x3_output_mult;
    quant_params.shift = (int32_t *)depthwise_kernel_3x3_output_shift;

    int32_t buf_size =
        riscv_depthwise_conv_wrapper_s8_get_buffer_size(&dw_conv_params, &input_dims, &filter_dims, &output_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    BENCH_RUN_SHAPE("depthwise_conv_s8_kernel_3x3",
                    "in=" STR(DEPTHWISE_KERNEL_3X3_INPUT_W) "x" STR(DEPTHWISE_KERNEL_3X3_INPUT_H) "x" STR(DEPTHWISE_KERNEL_3X3_IN_CH)
                    " filt=3x3 pad=1 stride=1"
                    " out=" STR(DEPTHWISE_KERNEL_3X3_OUTPUT_W) "x" STR(DEPTHWISE_KERNEL_3X3_OUTPUT_H) "x" STR(DEPTHWISE_KERNEL_3X3_OUT_CH),
                    { (void)0; },
                    {
                        riscv_depthwise_conv_wrapper_s8(&ctx,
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
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

/* 3x3 specialized path (typical DS-CNN-S layer): 25x5x64, stride=1, pad=1
 * -> riscv_depthwise_conv_3x3_s8 */
static void bench_depthwise_conv_s8_kernel_3x3_typical(void)
{
    int8_t output[DEPTHWISE_KERNEL_3X3_TYPICAL_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = get_bias_address(depthwise_kernel_3x3_typical_biases,
                                                 DEPTHWISE_KERNEL_3X3_TYPICAL_OUT_CH);
    const int8_t *kernel_data = depthwise_kernel_3x3_typical_weights;
    const int8_t *input_data = depthwise_kernel_3x3_typical_input;

    input_dims.n = DEPTHWISE_KERNEL_3X3_TYPICAL_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_KERNEL_3X3_TYPICAL_INPUT_W;
    input_dims.h = DEPTHWISE_KERNEL_3X3_TYPICAL_INPUT_H;
    input_dims.c = DEPTHWISE_KERNEL_3X3_TYPICAL_IN_CH;
    filter_dims.w = DEPTHWISE_KERNEL_3X3_TYPICAL_FILTER_X;
    filter_dims.h = DEPTHWISE_KERNEL_3X3_TYPICAL_FILTER_Y;
    output_dims.w = DEPTHWISE_KERNEL_3X3_TYPICAL_OUTPUT_W;
    output_dims.h = DEPTHWISE_KERNEL_3X3_TYPICAL_OUTPUT_H;
    output_dims.c = DEPTHWISE_KERNEL_3X3_TYPICAL_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_KERNEL_3X3_TYPICAL_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_KERNEL_3X3_TYPICAL_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_KERNEL_3X3_TYPICAL_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_KERNEL_3X3_TYPICAL_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_KERNEL_3X3_TYPICAL_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_KERNEL_3X3_TYPICAL_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_KERNEL_3X3_TYPICAL_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_KERNEL_3X3_TYPICAL_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_KERNEL_3X3_TYPICAL_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_KERNEL_3X3_TYPICAL_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_KERNEL_3X3_TYPICAL_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_kernel_3x3_typical_output_mult;
    quant_params.shift = (int32_t *)depthwise_kernel_3x3_typical_output_shift;

    int32_t buf_size =
        riscv_depthwise_conv_wrapper_s8_get_buffer_size(&dw_conv_params, &input_dims, &filter_dims, &output_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    BENCH_RUN_SHAPE("depthwise_conv_s8_kernel_3x3_typical",
                    "in=" STR(DEPTHWISE_KERNEL_3X3_TYPICAL_INPUT_W) "x" STR(DEPTHWISE_KERNEL_3X3_TYPICAL_INPUT_H) "x" STR(DEPTHWISE_KERNEL_3X3_TYPICAL_IN_CH)
                    " filt=3x3 pad=1 stride=1"
                    " out=" STR(DEPTHWISE_KERNEL_3X3_TYPICAL_OUTPUT_W) "x" STR(DEPTHWISE_KERNEL_3X3_TYPICAL_OUTPUT_H) "x" STR(DEPTHWISE_KERNEL_3X3_TYPICAL_OUT_CH),
                    { (void)0; },
                    {
                        riscv_depthwise_conv_wrapper_s8(&ctx,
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
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

/* opt path: ch_mult=1, non-3x3 kernel, batch=1, dilation=1
 * -> riscv_depthwise_conv_s8_opt (DSP optimized, im2col + SMLAD) */
static void bench_depthwise_conv_s8_eq_in_out_ch(void)
{
    int8_t output[DEPTHWISE_EQ_IN_OUT_CH_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = get_bias_address(depthwise_eq_in_out_ch_biases, DEPTHWISE_EQ_IN_OUT_CH_OUT_CH);
    const int8_t *kernel_data = depthwise_eq_in_out_ch_weights;
    const int8_t *input_data = depthwise_eq_in_out_ch_input;

    input_dims.n = DEPTHWISE_EQ_IN_OUT_CH_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_EQ_IN_OUT_CH_INPUT_W;
    input_dims.h = DEPTHWISE_EQ_IN_OUT_CH_INPUT_H;
    input_dims.c = DEPTHWISE_EQ_IN_OUT_CH_IN_CH;
    filter_dims.w = DEPTHWISE_EQ_IN_OUT_CH_FILTER_X;
    filter_dims.h = DEPTHWISE_EQ_IN_OUT_CH_FILTER_Y;
    output_dims.w = DEPTHWISE_EQ_IN_OUT_CH_OUTPUT_W;
    output_dims.h = DEPTHWISE_EQ_IN_OUT_CH_OUTPUT_H;
    output_dims.c = DEPTHWISE_EQ_IN_OUT_CH_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_EQ_IN_OUT_CH_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_EQ_IN_OUT_CH_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_EQ_IN_OUT_CH_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_EQ_IN_OUT_CH_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_EQ_IN_OUT_CH_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_EQ_IN_OUT_CH_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_EQ_IN_OUT_CH_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_EQ_IN_OUT_CH_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_EQ_IN_OUT_CH_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_EQ_IN_OUT_CH_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_EQ_IN_OUT_CH_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_eq_in_out_ch_output_mult;
    quant_params.shift = (int32_t *)depthwise_eq_in_out_ch_output_shift;

    int32_t buf_size =
        riscv_depthwise_conv_wrapper_s8_get_buffer_size(&dw_conv_params, &input_dims, &filter_dims, &output_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    BENCH_RUN_SHAPE("depthwise_conv_s8_eq_in_out_ch",
                    "in=" STR(DEPTHWISE_EQ_IN_OUT_CH_INPUT_W) "x" STR(DEPTHWISE_EQ_IN_OUT_CH_INPUT_H) "x" STR(DEPTHWISE_EQ_IN_OUT_CH_IN_CH)
                    " filt=" STR(DEPTHWISE_EQ_IN_OUT_CH_FILTER_X) "x" STR(DEPTHWISE_EQ_IN_OUT_CH_FILTER_Y)
                    " out=" STR(DEPTHWISE_EQ_IN_OUT_CH_OUTPUT_W) "x" STR(DEPTHWISE_EQ_IN_OUT_CH_OUTPUT_H) "x" STR(DEPTHWISE_EQ_IN_OUT_CH_OUT_CH),
                    { (void)0; },
                    {
                        riscv_depthwise_conv_wrapper_s8(&ctx,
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
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

/* ch_mult=8 (multiple of 4), batch=1, dilation=1
 * -> depthwise_conv_s8_mult_4 (no DSP optimization) */
static void bench_depthwise_conv_s8_null_bias_1(void)
{
    int8_t output[DEPTHWISE_NULL_BIAS_1_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = get_bias_address(depthwise_null_bias_1_biases, DEPTHWISE_NULL_BIAS_1_OUT_CH);
    const int8_t *kernel_data = depthwise_null_bias_1_weights;
    const int8_t *input_data = depthwise_null_bias_1_input;

    input_dims.n = DEPTHWISE_NULL_BIAS_1_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_NULL_BIAS_1_INPUT_W;
    input_dims.h = DEPTHWISE_NULL_BIAS_1_INPUT_H;
    input_dims.c = DEPTHWISE_NULL_BIAS_1_IN_CH;
    filter_dims.w = DEPTHWISE_NULL_BIAS_1_FILTER_X;
    filter_dims.h = DEPTHWISE_NULL_BIAS_1_FILTER_Y;
    output_dims.w = DEPTHWISE_NULL_BIAS_1_OUTPUT_W;
    output_dims.h = DEPTHWISE_NULL_BIAS_1_OUTPUT_H;
    output_dims.c = DEPTHWISE_NULL_BIAS_1_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_NULL_BIAS_1_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_NULL_BIAS_1_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_NULL_BIAS_1_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_NULL_BIAS_1_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_NULL_BIAS_1_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_NULL_BIAS_1_DILATION_Y;
    dw_conv_params.ch_mult = DEPTHWISE_NULL_BIAS_1_CH_MULT;
    dw_conv_params.input_offset = DEPTHWISE_NULL_BIAS_1_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_NULL_BIAS_1_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_NULL_BIAS_1_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_NULL_BIAS_1_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_null_bias_1_output_mult;
    quant_params.shift = (int32_t *)depthwise_null_bias_1_output_shift;

    ctx.buf = NULL;
    ctx.size = 0;

    BENCH_RUN_SHAPE("depthwise_conv_s8_null_bias_1",
                    "in=" STR(DEPTHWISE_NULL_BIAS_1_INPUT_W) "x" STR(DEPTHWISE_NULL_BIAS_1_INPUT_H) "x" STR(DEPTHWISE_NULL_BIAS_1_IN_CH)
                    " filt=" STR(DEPTHWISE_NULL_BIAS_1_FILTER_X) "x" STR(DEPTHWISE_NULL_BIAS_1_FILTER_Y)
                    " ch_mult=" STR(DEPTHWISE_NULL_BIAS_1_CH_MULT)
                    " out=" STR(DEPTHWISE_NULL_BIAS_1_OUTPUT_W) "x" STR(DEPTHWISE_NULL_BIAS_1_OUTPUT_H) "x" STR(DEPTHWISE_NULL_BIAS_1_OUT_CH),
                    { (void)0; },
                    {
                        riscv_depthwise_conv_wrapper_s8(&ctx,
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
                    { (void)0; });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: depthwise_conv_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_depthwise_conv_s8_depthwise_2();
    bench_depthwise_conv_s8_mult_batches();
    bench_depthwise_conv_s8_dilation();
    bench_depthwise_conv_s8_kernel_3x3();
    bench_depthwise_conv_s8_kernel_3x3_typical();
    bench_depthwise_conv_s8_eq_in_out_ch();
    bench_depthwise_conv_s8_null_bias_1();
    return 0;
}
