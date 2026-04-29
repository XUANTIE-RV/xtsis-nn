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

#include "TestData/svdf_int8/test_data.h"
#include "TestData/svdf_int8_2/test_data.h"

/* riscv_svdf_s8: Singular Value Decomposition Filter (rank-K low-rank
 * factorization for sequence models). The unit test processes a sequence
 * of inputs (number_inputs time steps) per call. We reset state at the
 * start of each measured iteration so the workload is deterministic. */
#define DEFINE_SVDF_BENCH(suffix, prefix)                                                                              \
    static void bench_svdf_s8_##suffix(void)                                                                           \
    {                                                                                                                  \
        cmsis_nn_context input_ctx;                                                                                    \
        cmsis_nn_context output_ctx;                                                                                   \
        cmsis_nn_svdf_params params;                                                                                   \
        cmsis_nn_dims input_dims;                                                                                      \
        cmsis_nn_dims weights_feature_dims;                                                                            \
        cmsis_nn_dims weights_time_dims;                                                                               \
        cmsis_nn_dims state_dims;                                                                                      \
        cmsis_nn_dims output_dims;                                                                                     \
        cmsis_nn_dims bias_dims;                                                                                       \
        cmsis_nn_per_tensor_quant_params input_quant_params;                                                           \
        cmsis_nn_per_tensor_quant_params output_quant_params;                                                          \
        int8_t output_data[prefix##_DST_SIZE];                                                                         \
                                                                                                                       \
        input_dims.n = prefix##_INPUT_BATCHES;                                                                         \
        input_dims.h = prefix##_INPUT_SIZE;                                                                            \
        weights_feature_dims.n = prefix##_FEATURE_BATCHES;                                                             \
        weights_time_dims.h = prefix##_TIME_BATCHES;                                                                   \
                                                                                                                       \
        input_quant_params.multiplier = prefix##_MULTIPLIER_IN;                                                        \
        input_quant_params.shift = prefix##_SHIFT_1;                                                                   \
        output_quant_params.multiplier = prefix##_MULTIPLIER_OUT;                                                      \
        output_quant_params.shift = prefix##_SHIFT_2;                                                                  \
                                                                                                                       \
        params.input_activation.min = prefix##_IN_ACTIVATION_MIN;                                                      \
        params.input_activation.max = prefix##_IN_ACTIVATION_MAX;                                                      \
        params.output_activation.min = prefix##_OUT_ACTIVATION_MIN;                                                    \
        params.output_activation.max = prefix##_OUT_ACTIVATION_MAX;                                                    \
        params.input_offset = prefix##_INPUT_OFFSET;                                                                   \
        params.output_offset = prefix##_OUTPUT_OFFSET;                                                                 \
        params.rank = prefix##_RANK;                                                                                   \
                                                                                                                       \
        const int input_round_size = prefix##_INPUT_BATCHES * prefix##_INPUT_SIZE;                                     \
        const int number_inputs = sizeof(suffix##_input_sequence) / input_round_size;                                  \
        const int32_t number_units = prefix##_FEATURE_BATCHES / prefix##_RANK;                                         \
        const int scratch_size = prefix##_INPUT_BATCHES * prefix##_FEATURE_BATCHES * sizeof(int32_t);                  \
        const int scratch_size_out = prefix##_INPUT_BATCHES * number_units * sizeof(int32_t);                          \
        const int state_data_size = sizeof(suffix##_state);                                                            \
                                                                                                                       \
        cmsis_nn_context ctx;                                                                                          \
        const int32_t buf_size = riscv_svdf_s8_get_buffer_size(&weights_feature_dims);                                 \
        ctx.buf = malloc(buf_size);                                                                                    \
        ctx.size = buf_size;                                                                                           \
        input_ctx.buf = malloc(scratch_size);                                                                          \
        output_ctx.buf = malloc(scratch_size_out);                                                                     \
        int8_t *state_data = malloc(state_data_size);                                                                  \
                                                                                                                       \
        BENCH_RUN_SHAPE("svdf_s8_" #suffix,                                                                              \
                  "in=" STR(prefix##_INPUT_SIZE) " feat=" STR(prefix##_FEATURE_BATCHES)                                \
                  " time=" STR(prefix##_TIME_BATCHES) " rank=" STR(prefix##_RANK),                                     \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      memcpy(state_data, suffix##_state, state_data_size);                                             \
                      for (int j = 0; j < number_inputs; j++)                                                          \
                      {                                                                                                \
                          riscv_svdf_s8(&ctx,                                                                          \
                                        &input_ctx,                                                                    \
                                        &output_ctx,                                                                   \
                                        &params,                                                                       \
                                        &input_quant_params,                                                           \
                                        &output_quant_params,                                                          \
                                        &input_dims,                                                                   \
                                        suffix##_input_sequence + j * input_round_size,                                \
                                        &state_dims,                                                                   \
                                        state_data,                                                                    \
                                        &weights_feature_dims,                                                         \
                                        suffix##_weights_feature,                                                      \
                                        &weights_time_dims,                                                            \
                                        suffix##_weights_time,                                                         \
                                        &bias_dims,                                                                    \
                                        suffix##_biases,                                                               \
                                        &output_dims,                                                                  \
                                        output_data);                                                                  \
                      }                                                                                                \
                  },                                                                                                   \
                  {                                                                                                    \
                      free(state_data);                                                                                \
                      free(input_ctx.buf);                                                                             \
                      free(output_ctx.buf);                                                                            \
                      if (ctx.buf)                                                                                     \
                      {                                                                                                \
                          memset(ctx.buf, 0, buf_size);                                                                \
                          free(ctx.buf);                                                                               \
                      }                                                                                                \
                  });                                                                                                  \
    }

DEFINE_SVDF_BENCH(svdf_int8, SVDF_INT8)
DEFINE_SVDF_BENCH(svdf_int8_2, SVDF_INT8_2)

/* Typical SVDF: input_size=64, features=32, time=4, rank=1, 10 time steps */
#define TYPICAL_SVDF_INPUT_SIZE      64
#define TYPICAL_SVDF_FEATURE_BATCHES 32
#define TYPICAL_SVDF_TIME_BATCHES     4
#define TYPICAL_SVDF_RANK             1
#define TYPICAL_SVDF_INPUT_BATCHES    1
#define TYPICAL_SVDF_NUM_UNITS       (TYPICAL_SVDF_FEATURE_BATCHES / TYPICAL_SVDF_RANK)
#define TYPICAL_SVDF_NUM_INPUTS      10

static int8_t  typical_svdf_weights_feature[TYPICAL_SVDF_FEATURE_BATCHES * TYPICAL_SVDF_INPUT_SIZE];
static int8_t  typical_svdf_weights_time[TYPICAL_SVDF_FEATURE_BATCHES * TYPICAL_SVDF_TIME_BATCHES];
static int32_t typical_svdf_biases[TYPICAL_SVDF_NUM_UNITS];
static int8_t  typical_svdf_state[TYPICAL_SVDF_INPUT_BATCHES * TYPICAL_SVDF_FEATURE_BATCHES * TYPICAL_SVDF_TIME_BATCHES];
static int8_t  typical_svdf_input_seq[TYPICAL_SVDF_NUM_INPUTS * TYPICAL_SVDF_INPUT_BATCHES * TYPICAL_SVDF_INPUT_SIZE];

static void bench_svdf_s8_typical(void)
{
    for (int i = 0; i < TYPICAL_SVDF_FEATURE_BATCHES * TYPICAL_SVDF_INPUT_SIZE; i++)
        typical_svdf_weights_feature[i] = (int8_t)(i % 9 - 4);
    for (int i = 0; i < TYPICAL_SVDF_FEATURE_BATCHES * TYPICAL_SVDF_TIME_BATCHES; i++)
        typical_svdf_weights_time[i] = (int8_t)(i % 7 - 3);
    memset(typical_svdf_biases, 0, sizeof(typical_svdf_biases));
    memset(typical_svdf_state, 0, sizeof(typical_svdf_state));
    for (int i = 0; i < (int)sizeof(typical_svdf_input_seq); i++)
        typical_svdf_input_seq[i] = (int8_t)(i % 9 - 4);

    cmsis_nn_context ctx, input_ctx, output_ctx;
    cmsis_nn_svdf_params params;
    cmsis_nn_dims input_dims, weights_feature_dims, weights_time_dims;
    cmsis_nn_dims state_dims, output_dims, bias_dims;
    cmsis_nn_per_tensor_quant_params input_quant_params, output_quant_params;
    int8_t output_data[TYPICAL_SVDF_NUM_UNITS];

    input_dims.n = TYPICAL_SVDF_INPUT_BATCHES;
    input_dims.h = TYPICAL_SVDF_INPUT_SIZE;
    weights_feature_dims.n = TYPICAL_SVDF_FEATURE_BATCHES;
    weights_time_dims.h = TYPICAL_SVDF_TIME_BATCHES;

    input_quant_params.multiplier = 1073741824;
    input_quant_params.shift = -8;
    output_quant_params.multiplier = 1073741824;
    output_quant_params.shift = -8;

    params.input_activation.min = -128;
    params.input_activation.max = 127;
    params.output_activation.min = -128;
    params.output_activation.max = 127;
    params.input_offset = 0;
    params.output_offset = 0;
    params.rank = TYPICAL_SVDF_RANK;

    const int input_round_size = TYPICAL_SVDF_INPUT_BATCHES * TYPICAL_SVDF_INPUT_SIZE;
    const int scratch_size = TYPICAL_SVDF_INPUT_BATCHES * TYPICAL_SVDF_FEATURE_BATCHES * (int)sizeof(int32_t);
    const int scratch_size_out = TYPICAL_SVDF_INPUT_BATCHES * TYPICAL_SVDF_NUM_UNITS * (int)sizeof(int32_t);

    const int32_t buf_size = riscv_svdf_s8_get_buffer_size(&weights_feature_dims);
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;
    input_ctx.buf = malloc(scratch_size);
    output_ctx.buf = malloc(scratch_size_out);
    int8_t *state_data = malloc(sizeof(typical_svdf_state));

    BENCH_RUN_SHAPE("svdf_s8_typical",
                    "in=" STR(TYPICAL_SVDF_INPUT_SIZE) " feat=" STR(TYPICAL_SVDF_FEATURE_BATCHES)
                    " time=" STR(TYPICAL_SVDF_TIME_BATCHES) " rank=" STR(TYPICAL_SVDF_RANK),
                    { (void)0; },
                    {
                        memcpy(state_data, typical_svdf_state, sizeof(typical_svdf_state));
                        for (int j = 0; j < TYPICAL_SVDF_NUM_INPUTS; j++)
                        {
                            riscv_svdf_s8(&ctx, &input_ctx, &output_ctx, &params,
                                          &input_quant_params, &output_quant_params,
                                          &input_dims,
                                          typical_svdf_input_seq + j * input_round_size,
                                          &state_dims, state_data,
                                          &weights_feature_dims, typical_svdf_weights_feature,
                                          &weights_time_dims, typical_svdf_weights_time,
                                          &bias_dims, typical_svdf_biases,
                                          &output_dims, output_data);
                        }
                    },
                    {
                        free(state_data);
                        free(input_ctx.buf);
                        free(output_ctx.buf);
                        if (ctx.buf) { memset(ctx.buf, 0, buf_size); free(ctx.buf); }
                    });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: svdf_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_svdf_s8_svdf_int8();
    bench_svdf_s8_svdf_int8_2();
    bench_svdf_s8_typical();
    return 0;
}
