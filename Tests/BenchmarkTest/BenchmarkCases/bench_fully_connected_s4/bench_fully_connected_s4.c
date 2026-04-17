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

#include "TestData/fully_connected_int4/test_data.h"
#include "TestData/fully_connected_int4_2/test_data.h"
#include "TestData/fully_connected_int4_3/test_data.h"
#include "TestData/fully_connected_int4_4/test_data.h"

static void bench_fully_connected_s4_int4_1(void)
{
    int8_t output[FULLY_CONNECTED_INT4_DST_SIZE];

    cmsis_nn_context ctx = {.buf = NULL, .size = 0};
    cmsis_nn_fc_params fc_params;
    cmsis_nn_per_tensor_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    input_dims.n = FULLY_CONNECTED_INT4_INPUT_BATCHES;
    input_dims.w = FULLY_CONNECTED_INT4_INPUT_W;
    input_dims.h = FULLY_CONNECTED_INT4_INPUT_H;
    input_dims.c = FULLY_CONNECTED_INT4_IN_CH;
    filter_dims.n = FULLY_CONNECTED_INT4_ACCUMULATION_DEPTH;
    filter_dims.c = FULLY_CONNECTED_INT4_OUT_CH;
    output_dims.n = FULLY_CONNECTED_INT4_INPUT_BATCHES;
    output_dims.c = FULLY_CONNECTED_INT4_OUT_CH;

    fc_params.input_offset = FULLY_CONNECTED_INT4_INPUT_OFFSET;
    fc_params.filter_offset = 0;
    fc_params.output_offset = FULLY_CONNECTED_INT4_OUTPUT_OFFSET;
    fc_params.activation.min = FULLY_CONNECTED_INT4_OUT_ACTIVATION_MIN;
    fc_params.activation.max = FULLY_CONNECTED_INT4_OUT_ACTIVATION_MAX;
    quant_params.multiplier = FULLY_CONNECTED_INT4_OUTPUT_MULTIPLIER;
    quant_params.shift = FULLY_CONNECTED_INT4_OUTPUT_SHIFT;

    BENCH_RUN("fully_connected_s4_int4_1",
              { (void)0; },
              {
                  riscv_fully_connected_s4(&ctx,
                                           &fc_params,
                                           &quant_params,
                                           &input_dims,
                                           fully_connected_int4_input,
                                           &filter_dims,
                                           fully_connected_int4_weights,
                                           &bias_dims,
                                           fully_connected_int4_biases,
                                           &output_dims,
                                           output);
              },
              { (void)0; });
}

static void bench_fully_connected_s4_int4_2(void)
{
    int8_t output[FULLY_CONNECTED_INT4_2_DST_SIZE];

    cmsis_nn_context ctx = {.buf = NULL, .size = 0};
    cmsis_nn_fc_params fc_params;
    cmsis_nn_per_tensor_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    input_dims.n = FULLY_CONNECTED_INT4_2_INPUT_BATCHES;
    input_dims.w = FULLY_CONNECTED_INT4_2_INPUT_W;
    input_dims.h = FULLY_CONNECTED_INT4_2_INPUT_H;
    input_dims.c = FULLY_CONNECTED_INT4_2_IN_CH;
    filter_dims.n = FULLY_CONNECTED_INT4_2_ACCUMULATION_DEPTH;
    filter_dims.c = FULLY_CONNECTED_INT4_2_OUT_CH;
    output_dims.n = FULLY_CONNECTED_INT4_2_INPUT_BATCHES;
    output_dims.c = FULLY_CONNECTED_INT4_2_OUT_CH;

    fc_params.input_offset = FULLY_CONNECTED_INT4_2_INPUT_OFFSET;
    fc_params.filter_offset = 0;
    fc_params.output_offset = FULLY_CONNECTED_INT4_2_OUTPUT_OFFSET;
    fc_params.activation.min = FULLY_CONNECTED_INT4_2_OUT_ACTIVATION_MIN;
    fc_params.activation.max = FULLY_CONNECTED_INT4_2_OUT_ACTIVATION_MAX;
    quant_params.multiplier = FULLY_CONNECTED_INT4_2_OUTPUT_MULTIPLIER;
    quant_params.shift = FULLY_CONNECTED_INT4_2_OUTPUT_SHIFT;

    BENCH_RUN("fully_connected_s4_int4_2",
              { (void)0; },
              {
                  riscv_fully_connected_s4(&ctx,
                                           &fc_params,
                                           &quant_params,
                                           &input_dims,
                                           fully_connected_int4_2_input,
                                           &filter_dims,
                                           fully_connected_int4_2_weights,
                                           &bias_dims,
                                           fully_connected_int4_2_biases,
                                           &output_dims,
                                           output);
              },
              { (void)0; });
}

static void bench_fully_connected_s4_int4_3(void)
{
    int8_t output[FULLY_CONNECTED_INT4_3_DST_SIZE];

    cmsis_nn_context ctx = {.buf = NULL, .size = 0};
    cmsis_nn_fc_params fc_params;
    cmsis_nn_per_tensor_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    input_dims.n = FULLY_CONNECTED_INT4_3_INPUT_BATCHES;
    input_dims.w = FULLY_CONNECTED_INT4_3_INPUT_W;
    input_dims.h = FULLY_CONNECTED_INT4_3_INPUT_H;
    input_dims.c = FULLY_CONNECTED_INT4_3_IN_CH;
    filter_dims.n = FULLY_CONNECTED_INT4_3_ACCUMULATION_DEPTH;
    filter_dims.c = FULLY_CONNECTED_INT4_3_OUT_CH;
    output_dims.n = FULLY_CONNECTED_INT4_3_INPUT_BATCHES;
    output_dims.c = FULLY_CONNECTED_INT4_3_OUT_CH;

    fc_params.input_offset = FULLY_CONNECTED_INT4_3_INPUT_OFFSET;
    fc_params.filter_offset = 0;
    fc_params.output_offset = FULLY_CONNECTED_INT4_3_OUTPUT_OFFSET;
    fc_params.activation.min = FULLY_CONNECTED_INT4_3_OUT_ACTIVATION_MIN;
    fc_params.activation.max = FULLY_CONNECTED_INT4_3_OUT_ACTIVATION_MAX;
    quant_params.multiplier = FULLY_CONNECTED_INT4_3_OUTPUT_MULTIPLIER;
    quant_params.shift = FULLY_CONNECTED_INT4_3_OUTPUT_SHIFT;

    BENCH_RUN("fully_connected_s4_int4_3",
              { (void)0; },
              {
                  riscv_fully_connected_s4(&ctx,
                                           &fc_params,
                                           &quant_params,
                                           &input_dims,
                                           fully_connected_int4_3_input,
                                           &filter_dims,
                                           fully_connected_int4_3_weights,
                                           &bias_dims,
                                           fully_connected_int4_3_biases,
                                           &output_dims,
                                           output);
              },
              { (void)0; });
}

static void bench_fully_connected_s4_int4_4(void)
{
    int8_t output[FULLY_CONNECTED_INT4_4_DST_SIZE];

    cmsis_nn_context ctx = {.buf = NULL, .size = 0};
    cmsis_nn_fc_params fc_params;
    cmsis_nn_per_tensor_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    input_dims.n = FULLY_CONNECTED_INT4_4_INPUT_BATCHES;
    input_dims.w = FULLY_CONNECTED_INT4_4_INPUT_W;
    input_dims.h = FULLY_CONNECTED_INT4_4_INPUT_H;
    input_dims.c = FULLY_CONNECTED_INT4_4_IN_CH;
    filter_dims.n = FULLY_CONNECTED_INT4_4_ACCUMULATION_DEPTH;
    filter_dims.c = FULLY_CONNECTED_INT4_4_OUT_CH;
    output_dims.n = FULLY_CONNECTED_INT4_4_INPUT_BATCHES;
    output_dims.c = FULLY_CONNECTED_INT4_4_OUT_CH;

    fc_params.input_offset = FULLY_CONNECTED_INT4_4_INPUT_OFFSET;
    fc_params.filter_offset = 0;
    fc_params.output_offset = FULLY_CONNECTED_INT4_4_OUTPUT_OFFSET;
    fc_params.activation.min = FULLY_CONNECTED_INT4_4_OUT_ACTIVATION_MIN;
    fc_params.activation.max = FULLY_CONNECTED_INT4_4_OUT_ACTIVATION_MAX;
    quant_params.multiplier = FULLY_CONNECTED_INT4_4_OUTPUT_MULTIPLIER;
    quant_params.shift = FULLY_CONNECTED_INT4_4_OUTPUT_SHIFT;

    BENCH_RUN("fully_connected_s4_int4_4",
              { (void)0; },
              {
                  riscv_fully_connected_s4(&ctx,
                                           &fc_params,
                                           &quant_params,
                                           &input_dims,
                                           fully_connected_int4_4_input,
                                           &filter_dims,
                                           fully_connected_int4_4_weights,
                                           &bias_dims,
                                           fully_connected_int4_4_biases,
                                           &output_dims,
                                           output);
              },
              { (void)0; });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: fully_connected_s4\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_fully_connected_s4_int4_1();
    bench_fully_connected_s4_int4_2();
    bench_fully_connected_s4_int4_3();
    bench_fully_connected_s4_int4_4();
    return 0;
}
