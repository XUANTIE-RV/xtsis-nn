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

#include "TestData/fully_connected/test_data.h"
#include "TestData/fully_connected_out_activation/test_data.h"
#include "TestData/fully_connected_w_zp/test_data.h"

static void bench_fully_connected_s8_basic(void)
{
    int8_t output[FULLY_CONNECTED_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_fc_params fc_params;
    xtsis_nn_per_tensor_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = fully_connected_biases;
    const int8_t *kernel_data = fully_connected_weights;
    const int8_t *input_data = fully_connected_input;

    input_dims.n = FULLY_CONNECTED_INPUT_BATCHES;
    input_dims.w = FULLY_CONNECTED_INPUT_W;
    input_dims.h = FULLY_CONNECTED_INPUT_H;
    input_dims.c = FULLY_CONNECTED_IN_CH;
    filter_dims.n = FULLY_CONNECTED_ACCUMULATION_DEPTH;
    filter_dims.c = FULLY_CONNECTED_OUT_CH;
    output_dims.n = FULLY_CONNECTED_INPUT_BATCHES;
    output_dims.c = FULLY_CONNECTED_OUT_CH;

    fc_params.input_offset = FULLY_CONNECTED_INPUT_OFFSET;
    fc_params.filter_offset = 0;
    fc_params.output_offset = FULLY_CONNECTED_OUTPUT_OFFSET;
    fc_params.activation.min = FULLY_CONNECTED_OUT_ACTIVATION_MIN;
    fc_params.activation.max = FULLY_CONNECTED_OUT_ACTIVATION_MAX;

    quant_params.multiplier = FULLY_CONNECTED_OUTPUT_MULTIPLIER;
    quant_params.shift = FULLY_CONNECTED_OUTPUT_SHIFT;

    const int32_t buf_size = riscv_fully_connected_s8_get_buffer_size(&filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    BENCH_RUN_SHAPE("fully_connected_s8",
                    "in=" STR(FULLY_CONNECTED_ACCUMULATION_DEPTH) " out=" STR(FULLY_CONNECTED_OUT_CH),
                    { (void)0; },
                    {
                        riscv_fully_connected_s8(&ctx,
                                                  &fc_params,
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

static void bench_fully_connected_s8_w_zp(void)
{
    int8_t output[FULLY_CONNECTED_W_ZP_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_fc_params fc_params;
    xtsis_nn_per_tensor_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = fully_connected_w_zp_biases;
    const int8_t *kernel_data = fully_connected_w_zp_weights;
    const int8_t *input_data = fully_connected_w_zp_input;

    input_dims.n = FULLY_CONNECTED_W_ZP_INPUT_BATCHES;
    input_dims.w = FULLY_CONNECTED_W_ZP_INPUT_W;
    input_dims.h = FULLY_CONNECTED_W_ZP_INPUT_H;
    input_dims.c = FULLY_CONNECTED_W_ZP_IN_CH;
    filter_dims.n = FULLY_CONNECTED_W_ZP_ACCUMULATION_DEPTH;
    filter_dims.c = FULLY_CONNECTED_W_ZP_OUT_CH;
    output_dims.n = FULLY_CONNECTED_W_ZP_INPUT_BATCHES;
    output_dims.c = FULLY_CONNECTED_W_ZP_OUT_CH;

    fc_params.input_offset = FULLY_CONNECTED_W_ZP_INPUT_OFFSET;
    fc_params.filter_offset = FULLY_CONNECTED_W_ZP_FILTER_OFFSET;
    fc_params.output_offset = FULLY_CONNECTED_W_ZP_OUTPUT_OFFSET;
    fc_params.activation.min = FULLY_CONNECTED_W_ZP_OUT_ACTIVATION_MIN;
    fc_params.activation.max = FULLY_CONNECTED_W_ZP_OUT_ACTIVATION_MAX;

    quant_params.multiplier = FULLY_CONNECTED_W_ZP_OUTPUT_MULTIPLIER;
    quant_params.shift = FULLY_CONNECTED_W_ZP_OUTPUT_SHIFT;

    const int32_t buf_size = riscv_fully_connected_s8_get_buffer_size(&filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    BENCH_RUN_SHAPE("fully_connected_s8_w_zp",
                    "in=" STR(FULLY_CONNECTED_W_ZP_ACCUMULATION_DEPTH) " out=" STR(FULLY_CONNECTED_W_ZP_OUT_CH),
                    { (void)0; },
                    {
                        riscv_fully_connected_s8(&ctx,
                                                  &fc_params,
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

static void bench_fully_connected_s8_out_activation(void)
{
    int8_t output[FULLY_CONNECTED_OUT_ACTIVATION_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_fc_params fc_params;
    xtsis_nn_per_tensor_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    const int32_t *bias_data = fully_connected_out_activation_biases;
    const int8_t *kernel_data = fully_connected_out_activation_weights;
    const int8_t *input_data = fully_connected_out_activation_input;

    input_dims.n = FULLY_CONNECTED_OUT_ACTIVATION_INPUT_BATCHES;
    input_dims.w = FULLY_CONNECTED_OUT_ACTIVATION_INPUT_W;
    input_dims.h = FULLY_CONNECTED_OUT_ACTIVATION_INPUT_H;
    input_dims.c = FULLY_CONNECTED_OUT_ACTIVATION_IN_CH;
    filter_dims.n = FULLY_CONNECTED_OUT_ACTIVATION_ACCUMULATION_DEPTH;
    filter_dims.c = FULLY_CONNECTED_OUT_ACTIVATION_OUT_CH;
    output_dims.n = FULLY_CONNECTED_OUT_ACTIVATION_INPUT_BATCHES;
    output_dims.c = FULLY_CONNECTED_OUT_ACTIVATION_OUT_CH;

    fc_params.input_offset = FULLY_CONNECTED_OUT_ACTIVATION_INPUT_OFFSET;
    fc_params.filter_offset = 0;
    fc_params.output_offset = FULLY_CONNECTED_OUT_ACTIVATION_OUTPUT_OFFSET;
    fc_params.activation.min = FULLY_CONNECTED_OUT_ACTIVATION_OUT_ACTIVATION_MIN;
    fc_params.activation.max = FULLY_CONNECTED_OUT_ACTIVATION_OUT_ACTIVATION_MAX;

    quant_params.multiplier = FULLY_CONNECTED_OUT_ACTIVATION_OUTPUT_MULTIPLIER;
    quant_params.shift = FULLY_CONNECTED_OUT_ACTIVATION_OUTPUT_SHIFT;

    const int32_t buf_size = riscv_fully_connected_s8_get_buffer_size(&filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    BENCH_RUN_SHAPE("fully_connected_s8_out_activation",
                    "in=" STR(FULLY_CONNECTED_OUT_ACTIVATION_ACCUMULATION_DEPTH) " out=" STR(FULLY_CONNECTED_OUT_ACTIVATION_OUT_CH),
                    { (void)0; },
                    {
                        riscv_fully_connected_s8(&ctx,
                                                  &fc_params,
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

/* Typical FC: 256 inputs -> 64 outputs */
#define TYPICAL_FC_IN  256
#define TYPICAL_FC_OUT 64

static int8_t typical_fc_input[TYPICAL_FC_IN];
static int8_t typical_fc_weights[TYPICAL_FC_OUT * TYPICAL_FC_IN];
static int32_t typical_fc_bias[TYPICAL_FC_OUT];
static int8_t typical_fc_output[TYPICAL_FC_OUT];

static void bench_fully_connected_s8_typical(void)
{
    /* Fill with simple pattern */
    for (int i = 0; i < TYPICAL_FC_IN; i++)
        typical_fc_input[i] = (int8_t)(i & 0x7f);
    for (int i = 0; i < TYPICAL_FC_OUT * TYPICAL_FC_IN; i++)
        typical_fc_weights[i] = (int8_t)((i * 7 + 3) & 0x7f);
    for (int i = 0; i < TYPICAL_FC_OUT; i++)
        typical_fc_bias[i] = i * 100;

    xtsis_nn_context ctx;
    xtsis_nn_fc_params fc_params;
    xtsis_nn_per_tensor_quant_params quant_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims bias_dims;
    xtsis_nn_dims output_dims;

    input_dims.n = 1;
    input_dims.w = 1;
    input_dims.h = 1;
    input_dims.c = TYPICAL_FC_IN;
    filter_dims.n = TYPICAL_FC_IN;
    filter_dims.c = TYPICAL_FC_OUT;
    output_dims.n = 1;
    output_dims.c = TYPICAL_FC_OUT;

    fc_params.input_offset = 128;
    fc_params.filter_offset = 0;
    fc_params.output_offset = -10;
    fc_params.activation.min = -128;
    fc_params.activation.max = 127;

    quant_params.multiplier = 1342580370;
    quant_params.shift = -9;

    const int32_t buf_size = riscv_fully_connected_s8_get_buffer_size(&filter_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    BENCH_RUN_SHAPE("fully_connected_s8_typical",
                    "in=" STR(TYPICAL_FC_IN) " out=" STR(TYPICAL_FC_OUT),
                    { (void)0; },
                    {
                        riscv_fully_connected_s8(&ctx,
                                                  &fc_params,
                                                  &quant_params,
                                                  &input_dims,
                                                  typical_fc_input,
                                                  &filter_dims,
                                                  typical_fc_weights,
                                                  &bias_dims,
                                                  typical_fc_bias,
                                                  &output_dims,
                                                  typical_fc_output);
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
    printf("xtsis-nn Benchmark: fully_connected_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_fully_connected_s8_basic();
    bench_fully_connected_s8_w_zp();
    bench_fully_connected_s8_out_activation();
    bench_fully_connected_s8_typical();
    return 0;
}
