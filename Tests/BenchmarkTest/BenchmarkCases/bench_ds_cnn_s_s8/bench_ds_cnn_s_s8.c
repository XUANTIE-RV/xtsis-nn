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
#include <stdio.h>

#include <riscv_nnfunctions.h>

#include "bench_framework.h"
#include "bench_cycle_count.h"

#include "TestData/ds_cnn_s/test_data.h"

/* ----------------------------------------------------------------------
 *  Convert avg cycles to wall-clock latency and print it.
 *  CPU frequency comes from BENCH_CPU_FREQ_HZ defined in bench_framework.h.
 *
 *  Note: The platform's lightweight printf in retarget.c only supports
 *  %s %d %u %x %lu %ld %lx %% — width / padding modifiers like %03u are
 *  not implemented and would corrupt the output. So we manually split
 *  the 0..999 fractional milliseconds into three decimal digits and feed
 *  them as separate %u arguments.
 * ---------------------------------------------------------------------- */
static void ds_cnn_print_latency(uint32_t avg_cycles)
{
    const uint32_t freq_hz  = (uint32_t)BENCH_CPU_FREQ_HZ;
    const uint32_t freq_khz = freq_hz / 1000U;
    const uint32_t freq_mhz = freq_hz / 1000000U;

    /* Use 64-bit math to keep the intermediates safe. */
    const uint64_t cycles64 = (uint64_t)avg_cycles;

    /* Microseconds (rounded). */
    const uint64_t us       = (cycles64 + (freq_mhz / 2U)) / freq_mhz;
    const uint32_t ms_int   = (uint32_t)(us / 1000ULL);
    const uint32_t ms_frac  = (uint32_t)(us % 1000ULL); /* 0..999 */

    /* Split the 3-digit fractional part by hand so we never need %03u. */
    const uint32_t frac_d0 = (ms_frac / 100U) % 10U;
    const uint32_t frac_d1 = (ms_frac / 10U)  % 10U;
    const uint32_t frac_d2 =  ms_frac         % 10U;

    printf("BENCH_LATENCY,ds_cnn_s_s8_inference,cycles=%u,freq_hz=%u,"
           "us=%u,ms_int=%u,ms_frac=%u%u%u\n",
           avg_cycles,
           (unsigned)freq_hz,
           (unsigned)us,
           ms_int,
           frac_d0, frac_d1, frac_d2);

    printf("ds_cnn_s_s8 latency: %u.%u%u%u ms  (%u cycles @ %u kHz)\n",
           ms_int,
           frac_d0, frac_d1, frac_d2,
           avg_cycles,
           (unsigned)freq_khz);
}

/* Network buffers: word-aligned ping-pong region for layer outputs.
 * Mirrors the layout used by test_riscv_ds_cnn_s_s8. */
#define MAX_DIM_SIZE_BYTE_0 (CONV_2D_1_OUTPUT_W * CONV_2D_1_OUTPUT_H * CONV_2D_1_OUT_CH)
#define MAX_DIM_SIZE_BYTE_1 (DEPTHWISE_CONV_2D_2_OUTPUT_H * DEPTHWISE_CONV_2D_2_OUTPUT_W * DEPTHWISE_CONV_2D_2_OUT_CH)
#define MAX_SIZE_BYTES (MAX_DIM_SIZE_BYTE_0 > MAX_DIM_SIZE_BYTE_1 ? MAX_DIM_SIZE_BYTE_0 : MAX_DIM_SIZE_BYTE_1)
#define MAX_NUM_WORDS_IN_OUT ((MAX_DIM_SIZE_BYTE_0 + MAX_DIM_SIZE_BYTE_1 + 3) / 4)
#define IN_OUT_BUFER_0_BYTE_OFFSET (0)
#define IN_OUT_BUFER_1_BYTE_OFFSET (MAX_SIZE_BYTES + MAX_SIZE_BYTES % 4)

static int32_t in_out_buf_main[MAX_NUM_WORDS_IN_OUT];

/* Compute the maximum scratch buffer size required by any layer in DS_CNN_S. */
static int ds_cnn_s_s8_get_buffer_size(void)
{
    int max_buffer = 0;
    xtsis_nn_conv_params conv_params;
    xtsis_nn_dims input_dims;
    xtsis_nn_dims filter_dims;
    xtsis_nn_dims output_dims;

    /* Layer 0 - Conv */
    conv_params.padding.h = CONV_2D_1_PAD_H;
    conv_params.padding.w = CONV_2D_1_PAD_W;
    conv_params.stride.h = CONV_2D_1_STRIDE_H;
    conv_params.stride.w = CONV_2D_1_STRIDE_W;
    conv_params.dilation.h = CONV_2D_1_DILATION_H;
    conv_params.dilation.w = CONV_2D_1_DILATION_W;

    input_dims.n = CONV_2D_1_INPUT_BATCHES;
    input_dims.h = CONV_2D_1_INPUT_H;
    input_dims.w = CONV_2D_1_INPUT_W;
    input_dims.c = CONV_2D_1_IN_CH;

    filter_dims.h = CONV_2D_1_FILTER_H;
    filter_dims.w = CONV_2D_1_FILTER_W;
    filter_dims.c = CONV_2D_1_IN_CH;

    output_dims.n = input_dims.n;
    output_dims.h = CONV_2D_1_OUTPUT_H;
    output_dims.w = CONV_2D_1_OUTPUT_W;
    output_dims.c = CONV_2D_1_OUT_CH;

    int32_t size = riscv_convolve_wrapper_s8_get_buffer_size(&conv_params, &input_dims, &filter_dims, &output_dims);
    max_buffer = size > max_buffer ? size : max_buffer;

    /* Layer 0 - DW Conv */
    xtsis_nn_dw_conv_params dw_conv_params;
    dw_conv_params.activation.min = DEPTHWISE_CONV_2D_2_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_CONV_2D_2_OUT_ACTIVATION_MAX;
    dw_conv_params.ch_mult = 1;
    dw_conv_params.dilation.h = DEPTHWISE_CONV_2D_2_DILATION_H;
    dw_conv_params.dilation.w = DEPTHWISE_CONV_2D_2_DILATION_W;
    dw_conv_params.input_offset = DEPTHWISE_CONV_2D_2_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_CONV_2D_2_OUTPUT_OFFSET;
    dw_conv_params.padding.h = DEPTHWISE_CONV_2D_2_PAD_H;
    dw_conv_params.padding.w = DEPTHWISE_CONV_2D_2_PAD_W;
    dw_conv_params.stride.h = DEPTHWISE_CONV_2D_2_STRIDE_H;
    dw_conv_params.stride.w = DEPTHWISE_CONV_2D_2_STRIDE_W;

    filter_dims.h = DEPTHWISE_CONV_2D_2_FILTER_H;
    filter_dims.w = DEPTHWISE_CONV_2D_2_FILTER_W;

    input_dims.n = 1;
    input_dims.h = DEPTHWISE_CONV_2D_2_INPUT_H;
    input_dims.w = DEPTHWISE_CONV_2D_2_INPUT_W;
    input_dims.c = DEPTHWISE_CONV_2D_2_OUT_CH;

    output_dims.h = DEPTHWISE_CONV_2D_2_OUTPUT_H;
    output_dims.w = DEPTHWISE_CONV_2D_2_OUTPUT_W;
    output_dims.c = DEPTHWISE_CONV_2D_2_OUT_CH;

    size = riscv_depthwise_conv_wrapper_s8_get_buffer_size(&dw_conv_params, &input_dims, &filter_dims, &output_dims);
    max_buffer = size > max_buffer ? size : max_buffer;

    /* Layer 10 - Average Pool */
    size = riscv_avgpool_s8_get_buffer_size(DEPTHWISE_CONV_2D_2_OUTPUT_W, DEPTHWISE_CONV_2D_2_OUT_CH);
    max_buffer = size > max_buffer ? size : max_buffer;

    /* Layer 12 - Fully connected */
    size = FULLY_CONNECTED_12_OUTPUT_W * sizeof(int32_t);
    max_buffer = size > max_buffer ? size : max_buffer;

    return max_buffer;
}

/* Run a single forward pass of DS_CNN_S. Layout mirrors test_riscv_ds_cnn_s_s8. */
static void ds_cnn_s_inference(xtsis_nn_context *ctx, int8_t *in_out_buf_0, int8_t *in_out_buf_1)
{
    xtsis_nn_conv_params conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims in_out_dim_0;
    xtsis_nn_dims conv_filter_dims;
    xtsis_nn_dims dw_conv_filter_dims;
    xtsis_nn_dims in_out_dim_1;
    xtsis_nn_dims bias_dims;

    /* Layer 1 - Conv */
    conv_params.padding.h = CONV_2D_1_PAD_H;
    conv_params.padding.w = CONV_2D_1_PAD_W;
    conv_params.stride.h = CONV_2D_1_STRIDE_H;
    conv_params.stride.w = CONV_2D_1_STRIDE_W;
    conv_params.dilation.h = CONV_2D_1_DILATION_H;
    conv_params.dilation.w = CONV_2D_1_DILATION_W;
    conv_params.input_offset = CONV_2D_1_INPUT_OFFSET;
    conv_params.output_offset = CONV_2D_1_OUTPUT_OFFSET;
    conv_params.activation.min = -128;
    conv_params.activation.max = 127;

    quant_params.multiplier = (int32_t *)ds_cnn_s_layer_1_conv_2d_output_mult;
    quant_params.shift = (int32_t *)ds_cnn_s_layer_1_conv_2d_output_shift;

    in_out_dim_0.n = CONV_2D_1_INPUT_BATCHES;
    in_out_dim_0.h = CONV_2D_1_INPUT_H;
    in_out_dim_0.w = CONV_2D_1_INPUT_W;
    in_out_dim_0.c = CONV_2D_1_IN_CH;

    conv_filter_dims.h = CONV_2D_1_FILTER_H;
    conv_filter_dims.w = CONV_2D_1_FILTER_W;
    conv_filter_dims.c = CONV_2D_1_IN_CH;

    in_out_dim_1.n = in_out_dim_0.n;
    in_out_dim_1.h = CONV_2D_1_OUTPUT_H;
    in_out_dim_1.w = CONV_2D_1_OUTPUT_W;
    in_out_dim_1.c = CONV_2D_1_OUT_CH;
    bias_dims.c = CONV_2D_1_OUT_CH;

    riscv_convolve_wrapper_s8(ctx,
                              &conv_params,
                              &quant_params,
                              &in_out_dim_0,
                              ds_cnn_s_input,
                              &conv_filter_dims,
                              ds_cnn_s_layer_1_conv_2d_weights,
                              &bias_dims,
                              ds_cnn_s_layer_1_conv_2d_bias,
                              &in_out_dim_1,
                              in_out_buf_0);

    /***************** Depthwise Separable Block 1 *****************/
    xtsis_nn_dw_conv_params dw_conv_params;
    dw_conv_params.activation.min = DEPTHWISE_CONV_2D_2_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_CONV_2D_2_OUT_ACTIVATION_MAX;
    dw_conv_params.ch_mult = 1;
    dw_conv_params.dilation.h = DEPTHWISE_CONV_2D_2_DILATION_H;
    dw_conv_params.dilation.w = DEPTHWISE_CONV_2D_2_DILATION_W;
    dw_conv_params.padding.h = DEPTHWISE_CONV_2D_2_PAD_H;
    dw_conv_params.padding.w = DEPTHWISE_CONV_2D_2_PAD_W;
    dw_conv_params.stride.h = DEPTHWISE_CONV_2D_2_STRIDE_H;
    dw_conv_params.stride.w = DEPTHWISE_CONV_2D_2_STRIDE_W;

    dw_conv_params.input_offset = DEPTHWISE_CONV_2D_2_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_CONV_2D_2_OUTPUT_OFFSET;

    quant_params.multiplier = (int32_t *)ds_cnn_s_layer_2_depthwise_conv_2d_output_mult;
    quant_params.shift = (int32_t *)ds_cnn_s_layer_2_depthwise_conv_2d_output_shift;

    dw_conv_filter_dims.h = DEPTHWISE_CONV_2D_2_FILTER_H;
    dw_conv_filter_dims.w = DEPTHWISE_CONV_2D_2_FILTER_W;

    in_out_dim_0.h = DEPTHWISE_CONV_2D_2_OUTPUT_H;
    in_out_dim_0.w = DEPTHWISE_CONV_2D_2_OUTPUT_W;
    in_out_dim_0.c = DEPTHWISE_CONV_2D_2_OUT_CH;
    bias_dims.c = in_out_dim_0.c;

    riscv_depthwise_conv_wrapper_s8(ctx,
                                    &dw_conv_params,
                                    &quant_params,
                                    &in_out_dim_1,
                                    in_out_buf_0,
                                    &dw_conv_filter_dims,
                                    ds_cnn_s_layer_2_depthwise_conv_2d_weights,
                                    &bias_dims,
                                    ds_cnn_s_layer_2_depthwise_conv_2d_bias,
                                    &in_out_dim_0,
                                    in_out_buf_1);

    /* Common Conv setup for the rest of DS blocks */
    in_out_dim_1.h = in_out_dim_0.h;
    in_out_dim_1.w = in_out_dim_0.w;
    in_out_dim_1.c = in_out_dim_0.c;
    conv_filter_dims.h = CONV_2D_3_FILTER_H;
    conv_filter_dims.w = CONV_2D_3_FILTER_W;
    conv_filter_dims.c = CONV_2D_3_IN_CH;
    conv_params.padding.h = CONV_2D_3_PAD_H;
    conv_params.padding.w = CONV_2D_3_PAD_W;
    conv_params.stride.h = CONV_2D_3_STRIDE_H;
    conv_params.stride.w = CONV_2D_3_STRIDE_W;

    conv_params.input_offset = CONV_2D_3_INPUT_OFFSET;
    conv_params.output_offset = CONV_2D_3_OUTPUT_OFFSET;
    quant_params.multiplier = (int32_t *)ds_cnn_s_layer_3_conv_2d_output_mult;
    quant_params.shift = (int32_t *)ds_cnn_s_layer_3_conv_2d_output_shift;

    riscv_convolve_wrapper_s8(ctx,
                              &conv_params,
                              &quant_params,
                              &in_out_dim_0,
                              in_out_buf_1,
                              &conv_filter_dims,
                              ds_cnn_s_layer_3_conv_2d_weights,
                              &bias_dims,
                              ds_cnn_s_layer_3_conv_2d_bias,
                              &in_out_dim_1,
                              in_out_buf_0);

    /***************** Depthwise Separable Block 2 *****************/
    dw_conv_params.input_offset = DEPTHWISE_CONV_2D_4_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_CONV_2D_4_OUTPUT_OFFSET;
    quant_params.multiplier = (int32_t *)ds_cnn_s_layer_4_depthwise_conv_2d_output_mult;
    quant_params.shift = (int32_t *)ds_cnn_s_layer_4_depthwise_conv_2d_output_shift;

    riscv_depthwise_conv_wrapper_s8(ctx,
                                    &dw_conv_params,
                                    &quant_params,
                                    &in_out_dim_1,
                                    in_out_buf_0,
                                    &dw_conv_filter_dims,
                                    ds_cnn_s_layer_4_depthwise_conv_2d_weights,
                                    &bias_dims,
                                    ds_cnn_s_layer_4_depthwise_conv_2d_bias,
                                    &in_out_dim_0,
                                    in_out_buf_1);

    conv_params.input_offset = CONV_2D_5_INPUT_OFFSET;
    conv_params.output_offset = CONV_2D_5_OUTPUT_OFFSET;
    quant_params.multiplier = (int32_t *)ds_cnn_s_layer_5_conv_2d_output_mult;
    quant_params.shift = (int32_t *)ds_cnn_s_layer_5_conv_2d_output_shift;

    riscv_convolve_wrapper_s8(ctx,
                              &conv_params,
                              &quant_params,
                              &in_out_dim_0,
                              in_out_buf_1,
                              &conv_filter_dims,
                              ds_cnn_s_layer_5_conv_2d_weights,
                              &bias_dims,
                              ds_cnn_s_layer_5_conv_2d_bias,
                              &in_out_dim_1,
                              in_out_buf_0);

    /***************** Depthwise Separable Block 3 *****************/
    dw_conv_params.input_offset = DEPTHWISE_CONV_2D_6_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_CONV_2D_6_OUTPUT_OFFSET;
    quant_params.multiplier = (int32_t *)ds_cnn_s_layer_6_depthwise_conv_2d_output_mult;
    quant_params.shift = (int32_t *)ds_cnn_s_layer_6_depthwise_conv_2d_output_shift;

    riscv_depthwise_conv_wrapper_s8(ctx,
                                    &dw_conv_params,
                                    &quant_params,
                                    &in_out_dim_1,
                                    in_out_buf_0,
                                    &dw_conv_filter_dims,
                                    ds_cnn_s_layer_6_depthwise_conv_2d_weights,
                                    &bias_dims,
                                    ds_cnn_s_layer_6_depthwise_conv_2d_bias,
                                    &in_out_dim_0,
                                    in_out_buf_1);

    conv_params.input_offset = CONV_2D_7_INPUT_OFFSET;
    conv_params.output_offset = CONV_2D_7_OUTPUT_OFFSET;
    quant_params.multiplier = (int32_t *)ds_cnn_s_layer_7_conv_2d_output_mult;
    quant_params.shift = (int32_t *)ds_cnn_s_layer_7_conv_2d_output_shift;

    riscv_convolve_wrapper_s8(ctx,
                              &conv_params,
                              &quant_params,
                              &in_out_dim_0,
                              in_out_buf_1,
                              &conv_filter_dims,
                              ds_cnn_s_layer_7_conv_2d_weights,
                              &bias_dims,
                              ds_cnn_s_layer_7_conv_2d_bias,
                              &in_out_dim_1,
                              in_out_buf_0);

    /***************** Depthwise Separable Block 4 *****************/
    dw_conv_params.input_offset = DEPTHWISE_CONV_2D_8_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_CONV_2D_8_OUTPUT_OFFSET;
    quant_params.multiplier = (int32_t *)ds_cnn_s_layer_8_depthwise_conv_2d_output_mult;
    quant_params.shift = (int32_t *)ds_cnn_s_layer_8_depthwise_conv_2d_output_shift;

    riscv_depthwise_conv_wrapper_s8(ctx,
                                    &dw_conv_params,
                                    &quant_params,
                                    &in_out_dim_1,
                                    in_out_buf_0,
                                    &dw_conv_filter_dims,
                                    ds_cnn_s_layer_8_depthwise_conv_2d_weights,
                                    &bias_dims,
                                    ds_cnn_s_layer_8_depthwise_conv_2d_bias,
                                    &in_out_dim_0,
                                    in_out_buf_1);

    conv_params.input_offset = CONV_2D_9_INPUT_OFFSET;
    conv_params.output_offset = CONV_2D_9_OUTPUT_OFFSET;
    quant_params.multiplier = (int32_t *)ds_cnn_s_layer_9_conv_2d_output_mult;
    quant_params.shift = (int32_t *)ds_cnn_s_layer_9_conv_2d_output_shift;

    riscv_convolve_wrapper_s8(ctx,
                              &conv_params,
                              &quant_params,
                              &in_out_dim_0,
                              in_out_buf_1,
                              &conv_filter_dims,
                              ds_cnn_s_layer_9_conv_2d_weights,
                              &bias_dims,
                              ds_cnn_s_layer_9_conv_2d_bias,
                              &in_out_dim_1,
                              in_out_buf_0);

    /***************** Average Pool *****************/
    xtsis_nn_pool_params pool_params;
    pool_params.activation.max = AVERAGE_POOL_2D_10_OUT_ACTIVATION_MAX;
    pool_params.activation.min = AVERAGE_POOL_2D_10_OUT_ACTIVATION_MIN;
    pool_params.padding.h = AVERAGE_POOL_2D_10_PAD_H;
    pool_params.padding.w = AVERAGE_POOL_2D_10_PAD_W;
    pool_params.stride.h = AVERAGE_POOL_2D_10_STRIDE_H;
    pool_params.stride.w = AVERAGE_POOL_2D_10_STRIDE_W;

    conv_filter_dims.h = AVERAGE_POOL_2D_10_FILTER_H;
    conv_filter_dims.w = AVERAGE_POOL_2D_10_FILTER_W;

    in_out_dim_0.n = 1;
    in_out_dim_0.h = AVERAGE_POOL_2D_10_OUTPUT_H;
    in_out_dim_0.w = AVERAGE_POOL_2D_10_OUTPUT_W;
    in_out_dim_0.c = in_out_dim_1.c;

    riscv_avgpool_s8(ctx, &pool_params, &in_out_dim_1, in_out_buf_0, &conv_filter_dims, &in_out_dim_0, in_out_buf_1);

    /***************** Fully Connected *****************/
    xtsis_nn_fc_params fc_params;
    fc_params.activation.max = FULLY_CONNECTED_12_OUT_ACTIVATION_MAX;
    fc_params.activation.min = FULLY_CONNECTED_12_OUT_ACTIVATION_MIN;
    fc_params.filter_offset = 0;
    fc_params.input_offset = FULLY_CONNECTED_12_INPUT_OFFSET;
    fc_params.output_offset = FULLY_CONNECTED_12_OUTPUT_OFFSET;

    xtsis_nn_per_tensor_quant_params per_tensor_quant_params;
    per_tensor_quant_params.multiplier = FULLY_CONNECTED_12_OUTPUT_MULTIPLIER;
    per_tensor_quant_params.shift = FULLY_CONNECTED_12_OUTPUT_SHIFT;

    in_out_dim_0.c = in_out_dim_0.c * in_out_dim_0.h * in_out_dim_0.w;
    in_out_dim_0.h = 1;
    in_out_dim_0.w = 1;

    conv_filter_dims.n = in_out_dim_0.c;
    conv_filter_dims.h = 1;
    conv_filter_dims.w = 1;
    conv_filter_dims.c = FULLY_CONNECTED_12_OUTPUT_W;

    in_out_dim_1.n = 1;
    in_out_dim_1.h = 1;
    in_out_dim_1.w = 1;
    in_out_dim_1.c = FULLY_CONNECTED_12_OUTPUT_W;
    bias_dims.c = in_out_dim_1.c;

    riscv_fully_connected_s8(ctx,
                             &fc_params,
                             &per_tensor_quant_params,
                             &in_out_dim_0,
                             in_out_buf_1,
                             &conv_filter_dims,
                             ds_cnn_s_layer_12_fully_connected_weights,
                             &bias_dims,
                             ds_cnn_s_layer_12_fully_connected_bias,
                             &in_out_dim_1,
                             in_out_buf_0);

    /***************** Softmax *****************/
    riscv_softmax_s8(in_out_buf_0,
                     SOFTMAX_13_NUM_ROWS,
                     SOFTMAX_13_ROW_SIZE,
                     SOFTMAX_13_MULT,
                     SOFTMAX_13_SHIFT,
                     SOFTMAX_13_DIFF_MIN,
                     in_out_buf_0);
}

static void bench_ds_cnn_s_s8_inference(void)
{
    xtsis_nn_context ctx;
    int8_t *in_out_buf_0 = (int8_t *)&in_out_buf_main[IN_OUT_BUFER_0_BYTE_OFFSET >> 2];
    int8_t *in_out_buf_1 = (int8_t *)&in_out_buf_main[IN_OUT_BUFER_1_BYTE_OFFSET >> 2];

    ctx.size = ds_cnn_s_s8_get_buffer_size();
    ctx.buf = malloc(ctx.size);

    /* Inline the BENCH_RUN logic so we can both:
     *   1. Emit the standard "BENCH_RESULT,..." line consumed by the log
     *      parser / markdown report (identical format to BENCH_RUN macro).
     *   2. Feed the avg cycle count to ds_cnn_print_latency() for ms output.
     * Iteration counts (1 warmup + 5 measured) match BENCH_RUN exactly so
     * cycle numbers stay comparable to historical logs.
     */
    bench_result_t result;
    result.name = "ds_cnn_s_s8_inference";
    result.iterations = BENCH_MEASURED_ITERATIONS;
    result.min_cycles = UINT32_MAX;
    result.max_cycles = 0;
    uint64_t total_cycles = 0;

    /* Warmup */
    for (int w = 0; w < BENCH_WARMUP_ITERATIONS; w++)
    {
        ds_cnn_s_inference(&ctx, in_out_buf_0, in_out_buf_1);
    }

    /* Measured iterations */
    for (uint32_t i = 0; i < BENCH_MEASURED_ITERATIONS; i++)
    {
        uint32_t start = bench_get_cycle();
        ds_cnn_s_inference(&ctx, in_out_buf_0, in_out_buf_1);
        uint32_t end = bench_get_cycle();
        uint32_t elapsed = end - start;
        total_cycles += elapsed;
        if (elapsed < result.min_cycles)
            result.min_cycles = elapsed;
        if (elapsed > result.max_cycles)
            result.max_cycles = elapsed;
    }
    result.avg_cycles = (uint32_t)(total_cycles / BENCH_MEASURED_ITERATIONS);

    if (ctx.buf)
    {
        memset(ctx.buf, 0, ctx.size);
        free(ctx.buf);
    }

    /* Standard BENCH_RESULT line (kept identical to BENCH_RUN output). */
    bench_print_result(&result);

    /* Additional wall-clock latency report for ds_cnn_s_s8 only. */
    ds_cnn_print_latency(result.avg_cycles);
}

int main(void)
{
    printf("xtsis-nn Benchmark: ds_cnn_s_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_ds_cnn_s_s8_inference();
    return 0;
}
