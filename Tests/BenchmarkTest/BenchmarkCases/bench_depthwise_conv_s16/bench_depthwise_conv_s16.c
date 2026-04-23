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

#include "TestData/dw_int16xint8/test_data.h"
#include "TestData/dw_int16xint8_dilation/test_data.h"
#include "TestData/dw_int16xint8_mult4/test_data.h"
#include "TestData/dw_int16xint8_fast/test_data.h"
#include "TestData/dw_int16xint8_fast_spill/test_data.h"
#include "TestData/dw_int16xint8_fast_stride/test_data.h"
#include "TestData/dw_int16xint8_fast_null_bias/test_data.h"
#include "TestData/dw_int16xint8_fast_multiple_batches_uneven_buffers/test_data.h"
#include "TestData/dw_int16xint8_fast_test_bias/test_data.h"

/* Returns NULL if all biases are zero (matches unit-test helper). */
static inline const int64_t *get_bias_s64_address(const int64_t *bias, int32_t size)
{
    for (int i = 0; i < size; i++)
    {
        if (bias[i] != 0)
        {
            return bias;
        }
    }
    return NULL;
}

/* riscv_depthwise_conv_s16: generic int16 depthwise (3 cases) */
#define DEFINE_DW_S16_BENCH(suffix, prefix)                                                                            \
    static void bench_depthwise_conv_s16_##suffix(void)                                                                \
    {                                                                                                                  \
        int16_t output[prefix##_DST_SIZE];                                                                             \
                                                                                                                       \
        cmsis_nn_context ctx;                                                                                          \
        cmsis_nn_dw_conv_params dw_conv_params;                                                                        \
        cmsis_nn_per_channel_quant_params quant_params;                                                                \
        cmsis_nn_dims input_dims, filter_dims, bias_dims = {}, output_dims;                                            \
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
        dw_conv_params.padding.w = prefix##_PAD_X;                                                                     \
        dw_conv_params.padding.h = prefix##_PAD_Y;                                                                     \
        dw_conv_params.stride.w = prefix##_STRIDE_X;                                                                   \
        dw_conv_params.stride.h = prefix##_STRIDE_Y;                                                                   \
        dw_conv_params.dilation.w = prefix##_DILATION_X;                                                               \
        dw_conv_params.dilation.h = prefix##_DILATION_Y;                                                               \
        dw_conv_params.ch_mult = prefix##_CH_MULT;                                                                     \
        dw_conv_params.input_offset = prefix##_INPUT_OFFSET;                                                           \
        dw_conv_params.output_offset = prefix##_OUTPUT_OFFSET;                                                         \
        dw_conv_params.activation.min = prefix##_OUT_ACTIVATION_MIN;                                                   \
        dw_conv_params.activation.max = prefix##_OUT_ACTIVATION_MAX;                                                   \
        quant_params.multiplier = (int32_t *)suffix##_output_mult;                                                     \
        quant_params.shift = (int32_t *)suffix##_output_shift;                                                         \
                                                                                                                       \
        int buf_size = riscv_depthwise_conv_wrapper_s16_get_buffer_size_dsp(                                           \
            &dw_conv_params, &input_dims, &filter_dims, &output_dims);                                                 \
        ctx.buf = buf_size > 0 ? malloc(buf_size) : NULL;                                                              \
        ctx.size = buf_size;                                                                                           \
                                                                                                                       \
        BENCH_RUN("depthwise_conv_s16_" #suffix,                                                                       \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_depthwise_conv_s16(&ctx,                                                                   \
                                               &dw_conv_params,                                                        \
                                               &quant_params,                                                          \
                                               &input_dims,                                                            \
                                               suffix##_input,                                                         \
                                               &filter_dims,                                                           \
                                               suffix##_weights,                                                       \
                                               &bias_dims,                                                             \
                                               suffix##_biases,                                                        \
                                               &output_dims,                                                           \
                                               output);                                                                \
                  },                                                                                                   \
                  {                                                                                                    \
                      if (ctx.buf)                                                                                     \
                      {                                                                                                \
                          memset(ctx.buf, 0, buf_size);                                                                \
                          free(ctx.buf);                                                                               \
                      }                                                                                                \
                  });                                                                                                  \
    }

/* riscv_depthwise_conv_fast_s16: optimized int16 depthwise. Requires
 * scratch buffer; bias may be NULL when all entries are zero. */
#define DEFINE_DW_FAST_S16_BENCH(suffix, prefix)                                                                       \
    static void bench_depthwise_conv_fast_s16_##suffix(void)                                                           \
    {                                                                                                                  \
        int16_t output[prefix##_DST_SIZE];                                                                             \
                                                                                                                       \
        cmsis_nn_context ctx;                                                                                          \
        cmsis_nn_dw_conv_params dw_conv_params;                                                                        \
        cmsis_nn_per_channel_quant_params quant_params;                                                                \
        cmsis_nn_dims input_dims, filter_dims, bias_dims = {}, output_dims;                                            \
                                                                                                                       \
        const int64_t *bias_data = get_bias_s64_address(suffix##_biases, prefix##_OUT_CH);                             \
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
        dw_conv_params.padding.w = prefix##_PAD_X;                                                                     \
        dw_conv_params.padding.h = prefix##_PAD_Y;                                                                     \
        dw_conv_params.stride.w = prefix##_STRIDE_X;                                                                   \
        dw_conv_params.stride.h = prefix##_STRIDE_Y;                                                                   \
        dw_conv_params.dilation.w = prefix##_DILATION_X;                                                               \
        dw_conv_params.dilation.h = prefix##_DILATION_Y;                                                               \
        dw_conv_params.ch_mult = prefix##_CH_MULT;                                                                     \
        dw_conv_params.input_offset = prefix##_INPUT_OFFSET;                                                           \
        dw_conv_params.output_offset = prefix##_OUTPUT_OFFSET;                                                         \
        dw_conv_params.activation.min = prefix##_OUT_ACTIVATION_MIN;                                                   \
        dw_conv_params.activation.max = prefix##_OUT_ACTIVATION_MAX;                                                   \
        quant_params.multiplier = (int32_t *)suffix##_output_mult;                                                     \
        quant_params.shift = (int32_t *)suffix##_output_shift;                                                         \
                                                                                                                       \
        int buf_size = riscv_depthwise_conv_fast_s16_get_buffer_size(&input_dims, &filter_dims);                       \
        ctx.buf = malloc(buf_size);                                                                                    \
                                                                                                                       \
        BENCH_RUN("depthwise_conv_fast_s16_" #suffix,                                                                  \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_depthwise_conv_fast_s16(&ctx,                                                              \
                                                    &dw_conv_params,                                                   \
                                                    &quant_params,                                                     \
                                                    &input_dims,                                                       \
                                                    suffix##_input,                                                    \
                                                    &filter_dims,                                                      \
                                                    suffix##_weights,                                                  \
                                                    &bias_dims,                                                        \
                                                    bias_data,                                                         \
                                                    &output_dims,                                                      \
                                                    output);                                                           \
                  },                                                                                                   \
                  {                                                                                                    \
                      if (ctx.buf)                                                                                     \
                      {                                                                                                \
                          memset(ctx.buf, 0, buf_size);                                                                \
                          free(ctx.buf);                                                                               \
                      }                                                                                                \
                  });                                                                                                  \
    }

DEFINE_DW_S16_BENCH(dw_int16xint8, DW_INT16XINT8)
DEFINE_DW_S16_BENCH(dw_int16xint8_dilation, DW_INT16XINT8_DILATION)
DEFINE_DW_S16_BENCH(dw_int16xint8_mult4, DW_INT16XINT8_MULT4)

DEFINE_DW_FAST_S16_BENCH(dw_int16xint8_fast, DW_INT16XINT8_FAST)
DEFINE_DW_FAST_S16_BENCH(dw_int16xint8_fast_spill, DW_INT16XINT8_FAST_SPILL)
DEFINE_DW_FAST_S16_BENCH(dw_int16xint8_fast_stride, DW_INT16XINT8_FAST_STRIDE)
DEFINE_DW_FAST_S16_BENCH(dw_int16xint8_fast_null_bias, DW_INT16XINT8_FAST_NULL_BIAS)
DEFINE_DW_FAST_S16_BENCH(dw_int16xint8_fast_multiple_batches_uneven_buffers,
                         DW_INT16XINT8_FAST_MULTIPLE_BATCHES_UNEVEN_BUFFERS)
DEFINE_DW_FAST_S16_BENCH(dw_int16xint8_fast_test_bias, DW_INT16XINT8_FAST_TEST_BIAS)

int main(void)
{
    printf("CMSIS-NN Benchmark: depthwise_conv_s16\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_depthwise_conv_s16_dw_int16xint8();
    bench_depthwise_conv_s16_dw_int16xint8_dilation();
    bench_depthwise_conv_s16_dw_int16xint8_mult4();
    bench_depthwise_conv_fast_s16_dw_int16xint8_fast();
    bench_depthwise_conv_fast_s16_dw_int16xint8_fast_spill();
    bench_depthwise_conv_fast_s16_dw_int16xint8_fast_stride();
    bench_depthwise_conv_fast_s16_dw_int16xint8_fast_null_bias();
    bench_depthwise_conv_fast_s16_dw_int16xint8_fast_multiple_batches_uneven_buffers();
    bench_depthwise_conv_fast_s16_dw_int16xint8_fast_test_bias();
    return 0;
}
