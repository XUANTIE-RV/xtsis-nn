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

#include "TestData/fully_connected_int16/test_data.h"
#include "TestData/fully_connected_int16_big/test_data.h"
#include "TestData/fc_int16_slow/test_data.h"

/* riscv_fully_connected_s16: int16 input/output, int8 weights, int64 bias.
 * Uses per-tensor quantization. */
#define DEFINE_FC_S16_BENCH(suffix, prefix)                                                                            \
    static void bench_fully_connected_s16_##suffix(void)                                                               \
    {                                                                                                                  \
        int16_t output[prefix##_DST_SIZE];                                                                             \
                                                                                                                       \
        cmsis_nn_context ctx;                                                                                          \
        cmsis_nn_fc_params fc_params;                                                                                  \
        cmsis_nn_per_tensor_quant_params quant_params;                                                                 \
        cmsis_nn_dims input_dims, filter_dims, bias_dims, output_dims;                                                 \
                                                                                                                       \
        input_dims.n = prefix##_INPUT_BATCHES;                                                                         \
        input_dims.w = prefix##_INPUT_W;                                                                               \
        input_dims.h = prefix##_INPUT_H;                                                                               \
        input_dims.c = prefix##_IN_CH;                                                                                 \
        filter_dims.n = prefix##_ACCUMULATION_DEPTH;                                                                   \
        filter_dims.c = prefix##_OUT_CH;                                                                               \
        filter_dims.h = prefix##_INPUT_H;                                                                              \
        filter_dims.w = prefix##_INPUT_W;                                                                              \
        output_dims.n = prefix##_INPUT_BATCHES;                                                                        \
        output_dims.c = prefix##_OUT_CH;                                                                               \
                                                                                                                       \
        fc_params.input_offset = 0;                                                                                    \
        fc_params.filter_offset = 0;                                                                                   \
        fc_params.output_offset = 0;                                                                                   \
        fc_params.activation.min = prefix##_OUT_ACTIVATION_MIN;                                                        \
        fc_params.activation.max = prefix##_OUT_ACTIVATION_MAX;                                                        \
                                                                                                                       \
        quant_params.multiplier = prefix##_OUTPUT_MULTIPLIER;                                                          \
        quant_params.shift = prefix##_OUTPUT_SHIFT;                                                                    \
                                                                                                                       \
        int32_t buf_size = riscv_fully_connected_s16_get_buffer_size(&filter_dims);                                    \
        ctx.buf = malloc(buf_size);                                                                                    \
        ctx.size = buf_size;                                                                                           \
                                                                                                                       \
        BENCH_RUN("fully_connected_s16_" #suffix,                                                                      \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_fully_connected_s16(&ctx,                                                                  \
                                                &fc_params,                                                            \
                                                &quant_params,                                                         \
                                                &input_dims,                                                           \
                                                suffix##_input,                                                        \
                                                &filter_dims,                                                          \
                                                suffix##_weights,                                                      \
                                                &bias_dims,                                                            \
                                                suffix##_biases,                                                       \
                                                &output_dims,                                                          \
                                                output);                                                               \
                  },                                                                                                   \
                  {                                                                                                    \
                      if (ctx.buf)                                                                                     \
                      {                                                                                                \
                          memset(ctx.buf, 0, buf_size);                                                                \
                          free(ctx.buf);                                                                               \
                      }                                                                                                \
                  });                                                                                                  \
    }

DEFINE_FC_S16_BENCH(fully_connected_int16, FULLY_CONNECTED_INT16)
DEFINE_FC_S16_BENCH(fully_connected_int16_big, FULLY_CONNECTED_INT16_BIG)
DEFINE_FC_S16_BENCH(fc_int16_slow, FC_INT16_SLOW)

int main(void)
{
    printf("CMSIS-NN Benchmark: fully_connected_s16\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_fully_connected_s16_fully_connected_int16();
    bench_fully_connected_s16_fully_connected_int16_big();
    bench_fully_connected_s16_fc_int16_slow();
    return 0;
}
