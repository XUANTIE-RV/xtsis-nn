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
        BENCH_RUN("convolve_s16_" #suffix,                                                                             \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_convolve_s16(&ctx,                                                                         \
                                         &conv_params,                                                                 \
                                         &quant_params,                                                                \
                                         &input_dims,                                                                  \
                                         suffix##_input,                                                               \
                                         &filter_dims,                                                                 \
                                         suffix##_weights,                                                             \
                                         &bias_dims,                                                                   \
                                         &bias_data,                                                                   \
                                         &output_dims,                                                                 \
                                         output);                                                                      \
                  },                                                                                                   \
                  {                                                                                                    \
                      if (ctx.buf)                                                                                     \
                      {                                                                                                \
                          memset(ctx.buf, 0, buf_size);                                                                \
                          free(ctx.buf);                                                                               \
                      }                                                                                                \
                  });                                                                                                  \
    }

DEFINE_CONV_S16_BENCH(int16xint8_dilation_2, INT16XINT8_DILATION_2, int64_t, false)
DEFINE_CONV_S16_BENCH(int16xint8_dilation_3, INT16XINT8_DILATION_3, int64_t, false)
DEFINE_CONV_S16_BENCH(requantize_s64, REQUANTIZE_S64, int64_t, false)
DEFINE_CONV_S16_BENCH(int16xint8xint32_3, INT16XINT8XINT32_3, int32_t, true)
DEFINE_CONV_S16_BENCH(int16xint8xint32_5, INT16XINT8XINT32_5, int32_t, true)
DEFINE_CONV_S16_BENCH(int16xint8xint32_6, INT16XINT8XINT32_6, int32_t, true)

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
    return 0;
}
