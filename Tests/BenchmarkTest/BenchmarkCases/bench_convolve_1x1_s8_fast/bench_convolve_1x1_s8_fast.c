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

#include "TestData/kernel1x1/test_data.h"
#include "TestData/kernel1x1_stride_x/test_data.h"
#include "TestData/kernel1x1_stride_x_y/test_data.h"
#include "TestData/kernel1x1_stride_x_y_1/test_data.h"
#include "TestData/kernel1x1_stride_x_y_2/test_data.h"

/* riscv_convolve_1x1_s8_fast: 1x1 kernel, stride=1, dilation=1.
 * The fast path skips im2col since each output position consumes
 * exactly one input position. */
static void bench_convolve_1x1_s8_fast_kernel1x1(void)
{
    int8_t output[KERNEL1X1_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_conv_params conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims;
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = kernel1x1_biases;
    const int8_t *input_data = kernel1x1_input;

    input_dims.n = KERNEL1X1_INPUT_BATCHES;
    input_dims.h = KERNEL1X1_INPUT_H;
    input_dims.w = KERNEL1X1_INPUT_W;
    input_dims.c = KERNEL1X1_IN_CH;
    filter_dims.n = KERNEL1X1_OUT_CH;
    filter_dims.h = KERNEL1X1_FILTER_Y;
    filter_dims.w = KERNEL1X1_FILTER_X;
    filter_dims.c = KERNEL1X1_IN_CH;
    output_dims.n = KERNEL1X1_INPUT_BATCHES;
    output_dims.h = KERNEL1X1_OUTPUT_H;
    output_dims.w = KERNEL1X1_OUTPUT_W;
    output_dims.c = KERNEL1X1_OUT_CH;

    bias_dims.n = 1;
    bias_dims.h = 1;
    bias_dims.w = 1;
    bias_dims.c = output_dims.c;

    conv_params.padding.h = KERNEL1X1_PAD_Y;
    conv_params.padding.w = KERNEL1X1_PAD_X;
    conv_params.stride.h = KERNEL1X1_STRIDE_Y;
    conv_params.stride.w = KERNEL1X1_STRIDE_X;
    conv_params.input_offset = KERNEL1X1_INPUT_OFFSET;
    conv_params.output_offset = KERNEL1X1_OUTPUT_OFFSET;
    conv_params.activation.min = KERNEL1X1_OUT_ACTIVATION_MIN;
    conv_params.activation.max = KERNEL1X1_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)kernel1x1_output_mult;
    quant_params.shift = (int32_t *)kernel1x1_output_shift;

    int32_t buf_size = riscv_convolve_1x1_s8_fast_get_buffer_size(&input_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_1x1_s8_fast_kernel1x1",
                    "in=" STR(KERNEL1X1_INPUT_W) "x" STR(KERNEL1X1_INPUT_H) "x" STR(KERNEL1X1_IN_CH)
                    " filt=1x1"
                    " stride=" STR(KERNEL1X1_STRIDE_X) "x" STR(KERNEL1X1_STRIDE_Y)
                    " out=" STR(KERNEL1X1_OUTPUT_W) "x" STR(KERNEL1X1_OUTPUT_H) "x" STR(KERNEL1X1_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_1x1_s8_fast(&ctx,
                                                   &conv_params,
                                                   &quant_params,
                                                   &input_dims,
                                                   input_data,
                                                   &filter_dims,
                                                   kernel1x1_weights,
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

/* riscv_convolve_1x1_s8 (general): handles stride > 1 cases that the fast
 * path rejects. Below cases all have non-trivial stride or padding. */
#define DEFINE_CONV_1X1_BENCH(suffix, prefix)                                                                          \
    static void bench_convolve_1x1_s8_##suffix(void)                                                                   \
    {                                                                                                                  \
        int8_t output[prefix##_DST_SIZE];                                                                              \
                                                                                                                       \
        cmsis_nn_context ctx;                                                                                          \
        cmsis_nn_conv_params conv_params;                                                                              \
        cmsis_nn_per_channel_quant_params quant_params;                                                                \
        cmsis_nn_dims input_dims;                                                                                      \
        cmsis_nn_dims filter_dims;                                                                                     \
        cmsis_nn_dims bias_dims;                                                                                       \
        cmsis_nn_dims output_dims;                                                                                     \
                                                                                                                       \
        input_dims.n = prefix##_INPUT_BATCHES;                                                                         \
        input_dims.h = prefix##_INPUT_H;                                                                               \
        input_dims.w = prefix##_INPUT_W;                                                                               \
        input_dims.c = prefix##_IN_CH;                                                                                 \
        filter_dims.n = prefix##_OUT_CH;                                                                               \
        filter_dims.h = prefix##_FILTER_Y;                                                                             \
        filter_dims.w = prefix##_FILTER_X;                                                                             \
        filter_dims.c = prefix##_IN_CH;                                                                                \
        output_dims.n = prefix##_INPUT_BATCHES;                                                                        \
        output_dims.h = prefix##_OUTPUT_H;                                                                             \
        output_dims.w = prefix##_OUTPUT_W;                                                                             \
        output_dims.c = prefix##_OUT_CH;                                                                               \
        bias_dims.n = 1;                                                                                               \
        bias_dims.h = 1;                                                                                               \
        bias_dims.w = 1;                                                                                               \
        bias_dims.c = output_dims.c;                                                                                   \
                                                                                                                       \
        conv_params.padding.w = prefix##_PAD_X;                                                                        \
        conv_params.padding.h = prefix##_PAD_Y;                                                                        \
        conv_params.stride.w = prefix##_STRIDE_X;                                                                      \
        conv_params.stride.h = prefix##_STRIDE_Y;                                                                      \
        conv_params.dilation.w = prefix##_DILATION_X;                                                                  \
        conv_params.dilation.h = prefix##_DILATION_Y;                                                                  \
        conv_params.input_offset = prefix##_INPUT_OFFSET;                                                              \
        conv_params.output_offset = prefix##_OUTPUT_OFFSET;                                                            \
        conv_params.activation.min = prefix##_OUT_ACTIVATION_MIN;                                                      \
        conv_params.activation.max = prefix##_OUT_ACTIVATION_MAX;                                                      \
        quant_params.multiplier = (int32_t *)suffix##_output_mult;                                                     \
        quant_params.shift = (int32_t *)suffix##_output_shift;                                                         \
                                                                                                                       \
        ctx.buf = NULL;                                                                                                \
        ctx.size = 0;                                                                                                  \
                                                                                                                       \
        BENCH_RUN_SHAPE("convolve_1x1_s8_" #suffix,                                                                       \
                  "in=" STR(prefix##_INPUT_W) "x" STR(prefix##_INPUT_H) "x" STR(prefix##_IN_CH)                         \
                  " filt=1x1"                                                                                            \
                  " stride=" STR(prefix##_STRIDE_X) "x" STR(prefix##_STRIDE_Y)                                          \
                  " out=" STR(prefix##_OUTPUT_W) "x" STR(prefix##_OUTPUT_H) "x" STR(prefix##_OUT_CH),                   \
                  { (void)0; },                                                                                          \
                  {                                                                                                      \
                      riscv_convolve_1x1_s8(&ctx,                                                                        \
                                            &conv_params,                                                                \
                                            &quant_params,                                                               \
                                            &input_dims,                                                                 \
                                            suffix##_input,                                                              \
                                            &filter_dims,                                                                \
                                            suffix##_weights,                                                            \
                                            &bias_dims,                                                                  \
                                            suffix##_biases,                                                             \
                                            &output_dims,                                                                \
                                            output);                                                                     \
                  },                                                                                                     \
                  { (void)0; });                                                                                         \
    }

DEFINE_CONV_1X1_BENCH(kernel1x1_stride_x, KERNEL1X1_STRIDE_X)
DEFINE_CONV_1X1_BENCH(kernel1x1_stride_x_y, KERNEL1X1_STRIDE_X_Y)
DEFINE_CONV_1X1_BENCH(kernel1x1_stride_x_y_1, KERNEL1X1_STRIDE_X_Y_1)
DEFINE_CONV_1X1_BENCH(kernel1x1_stride_x_y_2, KERNEL1X1_STRIDE_X_Y_2)

/* DS-CNN-S pointwise conv: in=25x5x64, filt=1x1, stride=1x1, out=25x5x64 */
#define TYPICAL_1X1_INPUT_W  25
#define TYPICAL_1X1_INPUT_H   5
#define TYPICAL_1X1_IN_CH    64
#define TYPICAL_1X1_OUT_CH   64
#define TYPICAL_1X1_OUTPUT_W 25
#define TYPICAL_1X1_OUTPUT_H  5

static int8_t  typical_1x1_input[TYPICAL_1X1_INPUT_W * TYPICAL_1X1_INPUT_H * TYPICAL_1X1_IN_CH];
static int8_t  typical_1x1_weights[TYPICAL_1X1_IN_CH * TYPICAL_1X1_OUT_CH];
static int32_t typical_1x1_bias[TYPICAL_1X1_OUT_CH];
static int32_t typical_1x1_mult[TYPICAL_1X1_OUT_CH];
static int32_t typical_1x1_shift[TYPICAL_1X1_OUT_CH];
static int8_t  typical_1x1_output[TYPICAL_1X1_OUTPUT_W * TYPICAL_1X1_OUTPUT_H * TYPICAL_1X1_OUT_CH];

static void bench_convolve_1x1_s8_fast_typical(void)
{
    const int in_size  = TYPICAL_1X1_INPUT_W * TYPICAL_1X1_INPUT_H * TYPICAL_1X1_IN_CH;
    const int ker_size = TYPICAL_1X1_IN_CH * TYPICAL_1X1_OUT_CH;
    for (int i = 0; i < in_size; i++)
        typical_1x1_input[i] = (int8_t)(i % 9 - 4);
    for (int i = 0; i < ker_size; i++)
        typical_1x1_weights[i] = (int8_t)(i % 3 - 1);
    for (int i = 0; i < TYPICAL_1X1_OUT_CH; i++)
    {
        typical_1x1_bias[i]  = 0;
        typical_1x1_mult[i]  = 1073741824;
        typical_1x1_shift[i] = -8;
    }

    cmsis_nn_context ctx;
    cmsis_nn_conv_params conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims;
    cmsis_nn_dims output_dims;

    input_dims.n  = 1;
    input_dims.w  = TYPICAL_1X1_INPUT_W;
    input_dims.h  = TYPICAL_1X1_INPUT_H;
    input_dims.c  = TYPICAL_1X1_IN_CH;
    filter_dims.n = TYPICAL_1X1_OUT_CH;
    filter_dims.w = 1;
    filter_dims.h = 1;
    filter_dims.c = TYPICAL_1X1_IN_CH;
    output_dims.n = 1;
    output_dims.w = TYPICAL_1X1_OUTPUT_W;
    output_dims.h = TYPICAL_1X1_OUTPUT_H;
    output_dims.c = TYPICAL_1X1_OUT_CH;
    bias_dims.c   = TYPICAL_1X1_OUT_CH;

    conv_params.padding.w     = 0;
    conv_params.padding.h     = 0;
    conv_params.stride.w      = 1;
    conv_params.stride.h      = 1;
    conv_params.dilation.w    = 1;
    conv_params.dilation.h    = 1;
    conv_params.input_offset  = 128;
    conv_params.output_offset = -128;
    conv_params.activation.min = -128;
    conv_params.activation.max =  127;
    quant_params.multiplier = typical_1x1_mult;
    quant_params.shift      = typical_1x1_shift;

    int32_t buf_size = riscv_convolve_1x1_s8_fast_get_buffer_size(&input_dims);
    ctx.buf  = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("convolve_1x1_s8_fast_typical",
                    "in=" STR(TYPICAL_1X1_INPUT_W) "x" STR(TYPICAL_1X1_INPUT_H) "x" STR(TYPICAL_1X1_IN_CH)
                    " filt=1x1"
                    " stride=1x1"
                    " out=" STR(TYPICAL_1X1_OUTPUT_W) "x" STR(TYPICAL_1X1_OUTPUT_H) "x" STR(TYPICAL_1X1_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_1x1_s8_fast(&ctx,
                                                   &conv_params,
                                                   &quant_params,
                                                   &input_dims,
                                                   typical_1x1_input,
                                                   &filter_dims,
                                                   typical_1x1_weights,
                                                   &bias_dims,
                                                   typical_1x1_bias,
                                                   &output_dims,
                                                   typical_1x1_output);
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
    printf("CMSIS-NN Benchmark: convolve_1x1_s8_fast\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_convolve_1x1_s8_fast_kernel1x1();
    bench_convolve_1x1_s8_kernel1x1_stride_x();
    bench_convolve_1x1_s8_kernel1x1_stride_x_y();
    bench_convolve_1x1_s8_kernel1x1_stride_x_y_1();
    bench_convolve_1x1_s8_kernel1x1_stride_x_y_2();
    bench_convolve_1x1_s8_fast_typical();
    return 0;
}
