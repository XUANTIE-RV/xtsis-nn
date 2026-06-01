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

#include "TestData/reverse_transpose_conv_1/test_data.h"
#include "TestData/reverse_transpose_conv_2/test_data.h"
#include "TestData/reverse_transpose_conv_3/test_data.h"
#include "TestData/reverse_transpose_conv_4/test_data.h"

#define DEFINE_REVERSE_TRANSPOSE_CONV_BENCH(suffix, prefix)                                                            \
    static void bench_reverse_transpose_conv_s8_##suffix(void)                                                         \
    {                                                                                                                  \
        int8_t output[prefix##_DST_SIZE];                                                                              \
                                                                                                                       \
        xtsis_nn_context ctx;                                                                                          \
        xtsis_nn_context reverse_conv_ctx;                                                                             \
        xtsis_nn_transpose_conv_params transpose_conv_params;                                                          \
        xtsis_nn_per_channel_quant_params quant_params;                                                                \
        xtsis_nn_dims input_dims;                                                                                      \
        xtsis_nn_dims filter_dims;                                                                                     \
        xtsis_nn_dims bias_dims = {0};                                                                                 \
        xtsis_nn_dims output_dims;                                                                                     \
                                                                                                                       \
        input_dims.n = prefix##_INPUT_BATCHES;                                                                         \
        input_dims.w = prefix##_INPUT_W;                                                                               \
        input_dims.h = prefix##_INPUT_H;                                                                               \
        input_dims.c = prefix##_IN_CH;                                                                                 \
        filter_dims.w = prefix##_FILTER_X;                                                                             \
        filter_dims.h = prefix##_FILTER_Y;                                                                             \
        filter_dims.n = prefix##_OUT_CH;                                                                               \
        filter_dims.c = prefix##_IN_CH;                                                                                \
        output_dims.n = prefix##_INPUT_BATCHES;                                                                        \
        output_dims.w = prefix##_OUTPUT_W;                                                                             \
        output_dims.h = prefix##_OUTPUT_H;                                                                             \
        output_dims.c = prefix##_OUT_CH;                                                                               \
                                                                                                                       \
        transpose_conv_params.padding.w = prefix##_PAD_X;                                                              \
        transpose_conv_params.padding.h = prefix##_PAD_Y;                                                              \
        transpose_conv_params.padding_offsets.w = prefix##_PAD_X_WITH_OFFSET;                                          \
        transpose_conv_params.padding_offsets.h = prefix##_PAD_Y_WITH_OFFSET;                                          \
        transpose_conv_params.stride.w = prefix##_STRIDE_X;                                                            \
        transpose_conv_params.stride.h = prefix##_STRIDE_Y;                                                            \
        transpose_conv_params.dilation.w = prefix##_DILATION_X;                                                        \
        transpose_conv_params.dilation.h = prefix##_DILATION_Y;                                                        \
        transpose_conv_params.input_offset = prefix##_INPUT_OFFSET;                                                    \
        transpose_conv_params.output_offset = prefix##_OUTPUT_OFFSET;                                                  \
        transpose_conv_params.activation.min = prefix##_OUT_ACTIVATION_MIN;                                            \
        transpose_conv_params.activation.max = prefix##_OUT_ACTIVATION_MAX;                                            \
        quant_params.multiplier = (int32_t *)suffix##_output_mult;                                                     \
        quant_params.shift = (int32_t *)suffix##_output_shift;                                                         \
                                                                                                                       \
        const int32_t buf_size =                                                                                       \
            riscv_transpose_conv_s8_get_buffer_size(&transpose_conv_params, &input_dims, &filter_dims, &output_dims);  \
        ctx.buf = malloc(buf_size);                                                                                    \
        ctx.size = buf_size;                                                                                           \
                                                                                                                       \
        const int32_t reverse_conv_buf_size =                                                                          \
            riscv_transpose_conv_s8_get_reverse_conv_buffer_size(&transpose_conv_params, &input_dims, &filter_dims);   \
        reverse_conv_ctx.buf = malloc(reverse_conv_buf_size);                                                          \
        reverse_conv_ctx.size = reverse_conv_buf_size;                                                                 \
                                                                                                                       \
        BENCH_RUN_SHAPE("reverse_transpose_conv_s8_" #suffix,                                                            \
                  "in=" STR(prefix##_INPUT_W) "x" STR(prefix##_INPUT_H) "x" STR(prefix##_IN_CH)                        \
                  " filt=" STR(prefix##_FILTER_X) "x" STR(prefix##_FILTER_Y)                                           \
                  " stride=" STR(prefix##_STRIDE_X) "x" STR(prefix##_STRIDE_Y)                                         \
                  " out=" STR(prefix##_OUTPUT_W) "x" STR(prefix##_OUTPUT_H) "x" STR(prefix##_OUT_CH),                  \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_transpose_conv_wrapper_s8(&ctx,                                                            \
                                                      &reverse_conv_ctx,                                               \
                                                      &transpose_conv_params,                                          \
                                                      &quant_params,                                                   \
                                                      &input_dims,                                                     \
                                                      suffix##_input,                                                  \
                                                      &filter_dims,                                                    \
                                                      suffix##_weights,                                                \
                                                      &bias_dims,                                                      \
                                                      suffix##_biases,                                                 \
                                                      &output_dims,                                                    \
                                                      output);                                                         \
                  },                                                                                                   \
                  {                                                                                                    \
                      if (reverse_conv_ctx.buf)                                                                        \
                      {                                                                                                \
                          memset(reverse_conv_ctx.buf, 0, reverse_conv_ctx.size);                                      \
                          free(reverse_conv_ctx.buf);                                                                  \
                      }                                                                                                \
                      if (ctx.buf)                                                                                     \
                      {                                                                                                \
                          memset(ctx.buf, 0, buf_size);                                                                \
                          free(ctx.buf);                                                                               \
                      }                                                                                                \
                  });                                                                                                  \
    }

DEFINE_REVERSE_TRANSPOSE_CONV_BENCH(reverse_transpose_conv_1, REVERSE_TRANSPOSE_CONV_1)
DEFINE_REVERSE_TRANSPOSE_CONV_BENCH(reverse_transpose_conv_2, REVERSE_TRANSPOSE_CONV_2)
DEFINE_REVERSE_TRANSPOSE_CONV_BENCH(reverse_transpose_conv_3, REVERSE_TRANSPOSE_CONV_3)
DEFINE_REVERSE_TRANSPOSE_CONV_BENCH(reverse_transpose_conv_4, REVERSE_TRANSPOSE_CONV_4)

/* Typical: input 5x5x32, filter 4x4, stride 2, out_ch=16 -> output 10x10x16 */
#define TYP_RTC_IN_W      5
#define TYP_RTC_IN_H      5
#define TYP_RTC_IN_CH     32
#define TYP_RTC_OUT_CH    16
#define TYP_RTC_FILTER_X  4
#define TYP_RTC_FILTER_Y  4
#define TYP_RTC_STRIDE_X  2
#define TYP_RTC_STRIDE_Y  2
#define TYP_RTC_PAD_X     1
#define TYP_RTC_PAD_Y     1
#define TYP_RTC_OUT_W     10
#define TYP_RTC_OUT_H     10
#define TYP_RTC_DST_SIZE  (1 * TYP_RTC_OUT_W * TYP_RTC_OUT_H * TYP_RTC_OUT_CH)

static int8_t  typ_rtc_input[1 * TYP_RTC_IN_H * TYP_RTC_IN_W * TYP_RTC_IN_CH];
static int8_t  typ_rtc_weights[TYP_RTC_OUT_CH * TYP_RTC_FILTER_Y * TYP_RTC_FILTER_X * TYP_RTC_IN_CH];
static int32_t typ_rtc_biases[TYP_RTC_OUT_CH];
static int32_t typ_rtc_output_mult[TYP_RTC_OUT_CH];
static int32_t typ_rtc_output_shift[TYP_RTC_OUT_CH];

static void bench_reverse_transpose_conv_s8_typical(void)
{
    int i;
    for (i = 0; i < (int)sizeof(typ_rtc_input); i++)
        typ_rtc_input[i] = (int8_t)(i % 9 - 4);
    for (i = 0; i < (int)sizeof(typ_rtc_weights); i++)
        typ_rtc_weights[i] = (int8_t)(i % 7 - 3);
    for (i = 0; i < TYP_RTC_OUT_CH; i++) {
        typ_rtc_biases[i] = 0;
        typ_rtc_output_mult[i] = 1073741824;
        typ_rtc_output_shift[i] = -8;
    }

    int8_t output[TYP_RTC_DST_SIZE];

    xtsis_nn_context ctx;
    xtsis_nn_context reverse_conv_ctx;
    xtsis_nn_transpose_conv_params transpose_conv_params;
    xtsis_nn_per_channel_quant_params quant_params;
    xtsis_nn_dims input_dims = {1, TYP_RTC_IN_H, TYP_RTC_IN_W, TYP_RTC_IN_CH};
    xtsis_nn_dims filter_dims = {TYP_RTC_OUT_CH, TYP_RTC_FILTER_Y, TYP_RTC_FILTER_X, TYP_RTC_IN_CH};
    xtsis_nn_dims bias_dims = {0};
    xtsis_nn_dims output_dims = {1, TYP_RTC_OUT_H, TYP_RTC_OUT_W, TYP_RTC_OUT_CH};

    transpose_conv_params.padding.w = TYP_RTC_PAD_X;
    transpose_conv_params.padding.h = TYP_RTC_PAD_Y;
    transpose_conv_params.padding_offsets.w = TYP_RTC_PAD_X;
    transpose_conv_params.padding_offsets.h = TYP_RTC_PAD_Y;
    transpose_conv_params.stride.w = TYP_RTC_STRIDE_X;
    transpose_conv_params.stride.h = TYP_RTC_STRIDE_Y;
    transpose_conv_params.dilation.w = 1;
    transpose_conv_params.dilation.h = 1;
    transpose_conv_params.input_offset = 128;
    transpose_conv_params.output_offset = -128;
    transpose_conv_params.activation.min = -128;
    transpose_conv_params.activation.max = 127;
    quant_params.multiplier = typ_rtc_output_mult;
    quant_params.shift = typ_rtc_output_shift;

    const int32_t buf_size =
        riscv_transpose_conv_s8_get_buffer_size(&transpose_conv_params, &input_dims, &filter_dims, &output_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    const int32_t reverse_conv_buf_size =
        riscv_transpose_conv_s8_get_reverse_conv_buffer_size(&transpose_conv_params, &input_dims, &filter_dims);
    reverse_conv_ctx.buf = malloc(reverse_conv_buf_size);
    reverse_conv_ctx.size = reverse_conv_buf_size;

    BENCH_RUN_SHAPE("reverse_transpose_conv_s8_typical",
                    "in=" STR(TYP_RTC_IN_W) "x" STR(TYP_RTC_IN_H) "x" STR(TYP_RTC_IN_CH)
                    " filt=" STR(TYP_RTC_FILTER_X) "x" STR(TYP_RTC_FILTER_Y)
                    " stride=" STR(TYP_RTC_STRIDE_X) "x" STR(TYP_RTC_STRIDE_Y)
                    " out=" STR(TYP_RTC_OUT_W) "x" STR(TYP_RTC_OUT_H) "x" STR(TYP_RTC_OUT_CH),
                    { (void)0; },
                    {
                        riscv_transpose_conv_wrapper_s8(&ctx,
                                                        &reverse_conv_ctx,
                                                        &transpose_conv_params,
                                                        &quant_params,
                                                        &input_dims,
                                                        typ_rtc_input,
                                                        &filter_dims,
                                                        typ_rtc_weights,
                                                        &bias_dims,
                                                        typ_rtc_biases,
                                                        &output_dims,
                                                        output);
                    },
                    {
                        if (reverse_conv_ctx.buf)
                        {
                            memset(reverse_conv_ctx.buf, 0, reverse_conv_ctx.size);
                            free(reverse_conv_ctx.buf);
                        }
                        if (ctx.buf)
                        {
                            memset(ctx.buf, 0, buf_size);
                            free(ctx.buf);
                        }
                    });
}

int main(void)
{
    printf("xtsis-nn Benchmark: reverse_transpose_conv_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_reverse_transpose_conv_s8_reverse_transpose_conv_1();
    bench_reverse_transpose_conv_s8_reverse_transpose_conv_2();
    bench_reverse_transpose_conv_s8_reverse_transpose_conv_3();
    bench_reverse_transpose_conv_s8_reverse_transpose_conv_4();
    bench_reverse_transpose_conv_s8_typical();
    return 0;
}
