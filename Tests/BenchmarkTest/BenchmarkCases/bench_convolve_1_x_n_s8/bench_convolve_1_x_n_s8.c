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

#include "TestData/conv_1_x_n_1/test_data.h"
#include "TestData/conv_1_x_n_2/test_data.h"
#include "TestData/conv_1_x_n_3/test_data.h"
#include "TestData/conv_1_x_n_4/test_data.h"
#include "TestData/conv_1_x_n_5/test_data.h"
#include "TestData/conv_1_x_n_6_generic/test_data.h"
#include "TestData/conv_1_x_n_7/test_data.h"
#include "TestData/conv_1_x_n_8/test_data.h"

/* riscv_convolve_1_x_n_s8: optimized 1D convolution with kernel_h == 1.
 * Special-cased path that avoids 2D im2col. */
#define DEFINE_CONV_1XN_BENCH(suffix, prefix)                                                                          \
    static void bench_convolve_1_x_n_s8_##suffix(void)                                                                 \
    {                                                                                                                  \
        int8_t output[prefix##_DST_SIZE];                                                                              \
                                                                                                                       \
        cmsis_nn_context ctx;                                                                                          \
        cmsis_nn_conv_params conv_params;                                                                              \
        cmsis_nn_per_channel_quant_params quant_params;                                                                \
        cmsis_nn_dims input_dims;                                                                                      \
        cmsis_nn_dims filter_dims;                                                                                     \
        cmsis_nn_dims bias_dims = {};                                                                                  \
        cmsis_nn_dims output_dims;                                                                                     \
                                                                                                                       \
        input_dims.n = prefix##_INPUT_BATCHES;                                                                         \
        input_dims.w = prefix##_INPUT_W;                                                                               \
        input_dims.h = prefix##_INPUT_H;                                                                               \
        input_dims.c = prefix##_IN_CH;                                                                                 \
        filter_dims.w = prefix##_FILTER_X;                                                                             \
        filter_dims.h = prefix##_FILTER_Y;                                                                             \
        filter_dims.c = prefix##_IN_CH;                                                                                \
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
        conv_params.input_offset = prefix##_INPUT_OFFSET;                                                              \
        conv_params.output_offset = prefix##_OUTPUT_OFFSET;                                                            \
        conv_params.activation.min = prefix##_OUT_ACTIVATION_MIN;                                                      \
        conv_params.activation.max = prefix##_OUT_ACTIVATION_MAX;                                                      \
        quant_params.multiplier = (int32_t *)suffix##_output_mult;                                                     \
        quant_params.shift = (int32_t *)suffix##_output_shift;                                                         \
                                                                                                                       \
        int32_t buf_size =                                                                                             \
            riscv_convolve_1_x_n_s8_get_buffer_size(&conv_params, &input_dims, &filter_dims, &output_dims);            \
        ctx.buf = malloc(buf_size);                                                                                    \
        ctx.size = 0;                                                                                                  \
                                                                                                                       \
        BENCH_RUN("convolve_1_x_n_s8_" #suffix,                                                                        \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_convolve_1_x_n_s8(&ctx,                                                                    \
                                              &conv_params,                                                            \
                                              &quant_params,                                                           \
                                              &input_dims,                                                             \
                                              suffix##_input,                                                          \
                                              &filter_dims,                                                            \
                                              suffix##_weights,                                                        \
                                              &bias_dims,                                                              \
                                              suffix##_biases,                                                         \
                                              &output_dims,                                                            \
                                              output);                                                                 \
                  },                                                                                                   \
                  {                                                                                                    \
                      if (ctx.buf)                                                                                     \
                      {                                                                                                \
                          memset(ctx.buf, 0, buf_size);                                                                \
                          free(ctx.buf);                                                                               \
                      }                                                                                                \
                  });                                                                                                  \
    }

DEFINE_CONV_1XN_BENCH(conv_1_x_n_1, CONV_1_X_N_1)
DEFINE_CONV_1XN_BENCH(conv_1_x_n_2, CONV_1_X_N_2)
DEFINE_CONV_1XN_BENCH(conv_1_x_n_3, CONV_1_X_N_3)
DEFINE_CONV_1XN_BENCH(conv_1_x_n_4, CONV_1_X_N_4)
DEFINE_CONV_1XN_BENCH(conv_1_x_n_5, CONV_1_X_N_5)
DEFINE_CONV_1XN_BENCH(conv_1_x_n_6_generic, CONV_1_X_N_6_GENERIC)
DEFINE_CONV_1XN_BENCH(conv_1_x_n_7, CONV_1_X_N_7)
DEFINE_CONV_1XN_BENCH(conv_1_x_n_8, CONV_1_X_N_8)

int main(void)
{
    printf("CMSIS-NN Benchmark: convolve_1_x_n_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_convolve_1_x_n_s8_conv_1_x_n_1();
    bench_convolve_1_x_n_s8_conv_1_x_n_2();
    bench_convolve_1_x_n_s8_conv_1_x_n_3();
    bench_convolve_1_x_n_s8_conv_1_x_n_4();
    bench_convolve_1_x_n_s8_conv_1_x_n_5();
    bench_convolve_1_x_n_s8_conv_1_x_n_6_generic();
    bench_convolve_1_x_n_s8_conv_1_x_n_7();
    bench_convolve_1_x_n_s8_conv_1_x_n_8();
    return 0;
}
