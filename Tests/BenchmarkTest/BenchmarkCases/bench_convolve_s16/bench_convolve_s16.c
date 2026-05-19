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

#include <riscv_nnfunctions.h>

#include "bench_framework.h"

/* Subset of the unit test cases chosen to fit in ISRAM while covering both
 * bias paths (int64 with is_int32_bias=false; int32 with is_int32_bias=true),
 * dilation, and the requantize_s64 special path. Larger spill / basic cases
 * are intentionally omitted. */
#include "TestData/int16xint8_dilation_2/test_data.h"
#include "TestData/int16xint8_dilation_3/test_data.h"
#include "TestData/int16xint8xint32_3/test_data.h"
#include "TestData/int16xint8xint32_5/test_data.h"
#include "TestData/int16xint8xint32_6/test_data.h"
#include "TestData/requantize_s64/test_data.h"

/* riscv_convolve_s16: int16 input, int8 weights, int16 output.
 * Bias may be int32 (is_int32_bias=true) or int64 (is_int32_bias=false). */
#define DEFINE_CONV_S16_BENCH(suffix, prefix, bias_t, bias_is_int32)                                                   \
    static void bench_convolve_s16_##suffix(void)                                                                      \
    {                                                                                                                  \
        int16_t output[prefix##_DST_SIZE];                                                                             \
                                                                                                                       \
        cmsis_nn_context ctx;                                                                                          \
        cmsis_nn_conv_params conv_params;                                                                              \
        cmsis_nn_per_channel_quant_params quant_params;                                                                \
        cmsis_nn_dims input_dims;                                                                                      \
        cmsis_nn_dims filter_dims;                                                                                     \
        cmsis_nn_dims bias_dims = {0};                                                                                 \
        cmsis_nn_dims output_dims;                                                                                     \
                                                                                                                       \
        const bias_t *bias_arr = suffix##_biases;                                                                      \
        const cmsis_nn_bias_data bias_data = {bias_arr, bias_is_int32};                                                \
                                                                                                                       \
        input_dims.n = prefix##_INPUT_BATCHES;                                                                         \
        input_dims.w = prefix##_INPUT_W;                                                                               \
        input_dims.h = prefix##_INPUT_H;                                                                               \
        input_dims.c = prefix##_IN_CH;                                                                                 \
        filter_dims.w = prefix##_FILTER_X;                                                                             \
        filter_dims.h = prefix##_FILTER_Y;                                                                             \
        output_dims.w = prefix##_OUTPUT_W;                                                                             \
        output_dims.h = prefix##_OUTPUT_H;                                                                             \
        output_dims.c = prefix##_OUT_CH;                                                                               \
                                                                                                                       \
        conv_params.padding.w = prefix##_PAD_X;                                                                        \
        conv_params.padding.h = prefix##_PAD_Y;                                                                        \
        conv_params.stride.w = prefix##_STRIDE_X;                                                                      \
        conv_params.stride.h = prefix##_STRIDE_Y;                                                                      \
        conv_params.dilation.w = prefix##_DILATION_X;                                                                  \
        conv_params.dilation.h = prefix##_DILATION_Y;                                                                  \
        conv_params.input_offset = 0;                                                                                  \
        conv_params.output_offset = 0;                                                                                 \
        conv_params.activation.min = prefix##_OUT_ACTIVATION_MIN;                                                      \
        conv_params.activation.max = prefix##_OUT_ACTIVATION_MAX;                                                      \
        quant_params.multiplier = (int32_t *)suffix##_output_mult;                                                     \
        quant_params.shift = (int32_t *)suffix##_output_shift;                                                         \
                                                                                                                       \
        int buf_size = riscv_convolve_s16_get_buffer_size(&input_dims, &filter_dims);                                  \
        ctx.buf = malloc(buf_size);                                                                                    \
                                                                                                                       \
        BENCH_RUN_SHAPE("convolve_s16_" #suffix,                                                                        \
                  "in=" STR(prefix##_INPUT_W) "x" STR(prefix##_INPUT_H) "x" STR(prefix##_IN_CH)                         \
                  " filt=" STR(prefix##_FILTER_X) "x" STR(prefix##_FILTER_Y)                                            \
                  " stride=" STR(prefix##_STRIDE_X) "x" STR(prefix##_STRIDE_Y)                                          \
                  " out=" STR(prefix##_OUTPUT_W) "x" STR(prefix##_OUTPUT_H) "x" STR(prefix##_OUT_CH),                   \
                  { (void)0; },                                                                                          \
                  {                                                                                                      \
                      riscv_convolve_s16(&ctx,                                                                           \
                                         &conv_params,                                                                   \
                                         &quant_params,                                                                  \
                                         &input_dims,                                                                    \
                                         suffix##_input,                                                                 \
                                         &filter_dims,                                                                   \
                                         suffix##_weights,                                                               \
                                         &bias_dims,                                                                     \
                                         &bias_data,                                                                     \
                                         &output_dims,                                                                   \
                                         output);                                                                        \
                  },                                                                                                     \
                  {                                                                                                      \
                      if (ctx.buf)                                                                                       \
                      {                                                                                                  \
                          memset(ctx.buf, 0, buf_size);                                                                  \
                          free(ctx.buf);                                                                                 \
                      }                                                                                                  \
                  });                                                                                                    \
    }

DEFINE_CONV_S16_BENCH(int16xint8_dilation_2, INT16XINT8_DILATION_2, int64_t, false)
DEFINE_CONV_S16_BENCH(int16xint8_dilation_3, INT16XINT8_DILATION_3, int64_t, false)
DEFINE_CONV_S16_BENCH(requantize_s64, REQUANTIZE_S64, int64_t, false)
DEFINE_CONV_S16_BENCH(int16xint8xint32_3, INT16XINT8XINT32_3, int32_t, true)
DEFINE_CONV_S16_BENCH(int16xint8xint32_5, INT16XINT8XINT32_5, int32_t, true)
DEFINE_CONV_S16_BENCH(int16xint8xint32_6, INT16XINT8XINT32_6, int32_t, true)

/* Typical s16 conv: in=25x5x32, filt=3x3, stride=1x1, pad=1x1, out=25x5x32, int32 bias */
#define TYPICAL_S16_INPUT_W  25
#define TYPICAL_S16_INPUT_H   5
#define TYPICAL_S16_IN_CH    32
#define TYPICAL_S16_FILTER_X  3
#define TYPICAL_S16_FILTER_Y  3
#define TYPICAL_S16_STRIDE_X  1
#define TYPICAL_S16_STRIDE_Y  1
#define TYPICAL_S16_PAD_X     1
#define TYPICAL_S16_PAD_Y     1
#define TYPICAL_S16_OUTPUT_W 25
#define TYPICAL_S16_OUTPUT_H  5
#define TYPICAL_S16_OUT_CH   32

static int16_t typical_s16_input[TYPICAL_S16_INPUT_W * TYPICAL_S16_INPUT_H * TYPICAL_S16_IN_CH];
static int8_t  typical_s16_weights[TYPICAL_S16_FILTER_X * TYPICAL_S16_FILTER_Y * TYPICAL_S16_IN_CH * TYPICAL_S16_OUT_CH];
static int32_t typical_s16_bias[TYPICAL_S16_OUT_CH];
static int32_t typical_s16_mult[TYPICAL_S16_OUT_CH];
static int32_t typical_s16_shift[TYPICAL_S16_OUT_CH];
static int16_t typical_s16_output[TYPICAL_S16_OUTPUT_W * TYPICAL_S16_OUTPUT_H * TYPICAL_S16_OUT_CH];

static void bench_convolve_s16_typical(void)
{
    const int in_size  = TYPICAL_S16_INPUT_W * TYPICAL_S16_INPUT_H * TYPICAL_S16_IN_CH;
    const int ker_size = TYPICAL_S16_FILTER_X * TYPICAL_S16_FILTER_Y * TYPICAL_S16_IN_CH * TYPICAL_S16_OUT_CH;
    for (int i = 0; i < in_size; i++)
        typical_s16_input[i] = (int16_t)(i % 9 - 4);
    for (int i = 0; i < ker_size; i++)
        typical_s16_weights[i] = (int8_t)(i % 3 - 1);
    for (int i = 0; i < TYPICAL_S16_OUT_CH; i++)
    {
        typical_s16_bias[i]  = 0;
        typical_s16_mult[i]  = 1073741824;
        typical_s16_shift[i] = -8;
    }

    cmsis_nn_context ctx;
    cmsis_nn_conv_params conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {0};
    cmsis_nn_dims output_dims;

    const cmsis_nn_bias_data bias_data = {typical_s16_bias, true};

    input_dims.n  = 1;
    input_dims.w  = TYPICAL_S16_INPUT_W;
    input_dims.h  = TYPICAL_S16_INPUT_H;
    input_dims.c  = TYPICAL_S16_IN_CH;
    filter_dims.w = TYPICAL_S16_FILTER_X;
    filter_dims.h = TYPICAL_S16_FILTER_Y;
    output_dims.w = TYPICAL_S16_OUTPUT_W;
    output_dims.h = TYPICAL_S16_OUTPUT_H;
    output_dims.c = TYPICAL_S16_OUT_CH;

    conv_params.padding.w     = TYPICAL_S16_PAD_X;
    conv_params.padding.h     = TYPICAL_S16_PAD_Y;
    conv_params.stride.w      = TYPICAL_S16_STRIDE_X;
    conv_params.stride.h      = TYPICAL_S16_STRIDE_Y;
    conv_params.dilation.w    = 1;
    conv_params.dilation.h    = 1;
    conv_params.input_offset  = 0;
    conv_params.output_offset = 0;
    conv_params.activation.min = -32768;
    conv_params.activation.max =  32767;
    quant_params.multiplier = typical_s16_mult;
    quant_params.shift      = typical_s16_shift;

    int buf_size = riscv_convolve_s16_get_buffer_size(&input_dims, &filter_dims);
    ctx.buf = malloc(buf_size);

    BENCH_RUN_SHAPE("convolve_s16_typical",
                    "in=" STR(TYPICAL_S16_INPUT_W) "x" STR(TYPICAL_S16_INPUT_H) "x" STR(TYPICAL_S16_IN_CH)
                    " filt=" STR(TYPICAL_S16_FILTER_X) "x" STR(TYPICAL_S16_FILTER_Y)
                    " stride=" STR(TYPICAL_S16_STRIDE_X) "x" STR(TYPICAL_S16_STRIDE_Y)
                    " out=" STR(TYPICAL_S16_OUTPUT_W) "x" STR(TYPICAL_S16_OUTPUT_H) "x" STR(TYPICAL_S16_OUT_CH),
                    { (void)0; },
                    {
                        riscv_convolve_s16(&ctx,
                                           &conv_params,
                                           &quant_params,
                                           &input_dims,
                                           typical_s16_input,
                                           &filter_dims,
                                           typical_s16_weights,
                                           &bias_dims,
                                           &bias_data,
                                           &output_dims,
                                           typical_s16_output);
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
    printf("CMSIS-NN Benchmark: convolve_s16\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_convolve_s16_int16xint8_dilation_2();
    bench_convolve_s16_int16xint8_dilation_3();
    bench_convolve_s16_requantize_s64();
    bench_convolve_s16_int16xint8xint32_3();
    bench_convolve_s16_int16xint8xint32_5();
    bench_convolve_s16_int16xint8xint32_6();
    bench_convolve_s16_typical();
    return 0;
}
