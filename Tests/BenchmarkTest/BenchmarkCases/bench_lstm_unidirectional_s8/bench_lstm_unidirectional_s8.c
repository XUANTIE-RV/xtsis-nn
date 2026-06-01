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

#include "TestData/lstm_1/test_data.h"
#include "TestData/lstm_2/test_data.h"
#include "TestData/lstm_one_time_step/test_data.h"

/* Shared scratch buffers; sized to the largest test case. */
#define LARGEST_BUFFER_SIZE (LSTM_1_HIDDEN_SIZE * LSTM_1_BATCH_SIZE * LSTM_1_TIME_STEPS)
static int8_t buffer1[LARGEST_BUFFER_SIZE];
static int8_t buffer2[LARGEST_BUFFER_SIZE];
static int8_t buffer3[LARGEST_BUFFER_SIZE];

/* riscv_lstm_unidirectional_s8: int8 unidirectional LSTM cell.
 * Per test, the setup phase (vector sums of weights, gate/params struct
 * construction) is done once outside BENCH_RUN; only the LSTM forward
 * pass itself is measured. */
#define DEFINE_LSTM_BENCH(suffix, prefix)                                                                              \
    static void bench_lstm_unidirectional_s8_##suffix(void)                                                            \
    {                                                                                                                  \
        int8_t output[prefix##_BATCH_SIZE * prefix##_TIME_STEPS * prefix##_HIDDEN_SIZE];                               \
                                                                                                                       \
        int32_t input_data_kernel_sum[prefix##_HIDDEN_SIZE];                                                           \
        int32_t forget_data_kernel_sum[prefix##_HIDDEN_SIZE];                                                          \
        int32_t cell_data_kernel_sum[prefix##_HIDDEN_SIZE];                                                            \
        int32_t output_data_kernel_sum[prefix##_HIDDEN_SIZE];                                                          \
        int32_t input_hidden_kernel_sum[prefix##_HIDDEN_SIZE];                                                         \
        int32_t forget_hidden_kernel_sum[prefix##_HIDDEN_SIZE];                                                        \
        int32_t cell_hidden_kernel_sum[prefix##_HIDDEN_SIZE];                                                          \
        int32_t output_hidden_kernel_sum[prefix##_HIDDEN_SIZE];                                                        \
                                                                                                                       \
        riscv_vector_sum_s8(input_data_kernel_sum,                                                                     \
                            prefix##_INPUT_SIZE,                                                                       \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            suffix##_input_gate_input_weights,                                                         \
                            prefix##_INPUT_ZERO_POINT,                                                                 \
                            0,                                                                                         \
                            suffix##_input_gate_bias);                                                                 \
        riscv_vector_sum_s8(forget_data_kernel_sum,                                                                    \
                            prefix##_INPUT_SIZE,                                                                       \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            suffix##_forget_gate_input_weights,                                                        \
                            prefix##_INPUT_ZERO_POINT,                                                                 \
                            0,                                                                                         \
                            suffix##_forget_gate_bias);                                                                \
        riscv_vector_sum_s8(cell_data_kernel_sum,                                                                      \
                            prefix##_INPUT_SIZE,                                                                       \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            suffix##_cell_gate_input_weights,                                                          \
                            prefix##_INPUT_ZERO_POINT,                                                                 \
                            0,                                                                                         \
                            suffix##_cell_gate_bias);                                                                  \
        riscv_vector_sum_s8(output_data_kernel_sum,                                                                    \
                            prefix##_INPUT_SIZE,                                                                       \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            suffix##_output_gate_input_weights,                                                        \
                            prefix##_INPUT_ZERO_POINT,                                                                 \
                            0,                                                                                         \
                            suffix##_output_gate_bias);                                                                \
        riscv_vector_sum_s8(input_hidden_kernel_sum,                                                                   \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            suffix##_input_gate_hidden_weights,                                                        \
                            -prefix##_OUTPUT_ZERO_POINT,                                                               \
                            0,                                                                                         \
                            NULL);                                                                                     \
        riscv_vector_sum_s8(forget_hidden_kernel_sum,                                                                  \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            suffix##_forget_gate_hidden_weights,                                                       \
                            -prefix##_OUTPUT_ZERO_POINT,                                                               \
                            0,                                                                                         \
                            NULL);                                                                                     \
        riscv_vector_sum_s8(cell_hidden_kernel_sum,                                                                    \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            suffix##_cell_gate_hidden_weights,                                                         \
                            -prefix##_OUTPUT_ZERO_POINT,                                                               \
                            0,                                                                                         \
                            NULL);                                                                                     \
        riscv_vector_sum_s8(output_hidden_kernel_sum,                                                                  \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            prefix##_HIDDEN_SIZE,                                                                      \
                            suffix##_output_gate_hidden_weights,                                                       \
                            -prefix##_OUTPUT_ZERO_POINT,                                                               \
                            0,                                                                                         \
                            NULL);                                                                                     \
                                                                                                                       \
        const xtsis_nn_lstm_gate gate_input = {prefix##_INPUT_GATE_INPUT_MULTIPLIER,                                   \
                                               prefix##_INPUT_GATE_INPUT_SHIFT,                                        \
                                               suffix##_input_gate_input_weights,                                      \
                                               input_data_kernel_sum,                                                  \
                                               prefix##_INPUT_GATE_HIDDEN_MULTIPLIER,                                  \
                                               prefix##_INPUT_GATE_HIDDEN_SHIFT,                                       \
                                               suffix##_input_gate_hidden_weights,                                     \
                                               input_hidden_kernel_sum,                                                \
                                               suffix##_input_gate_bias,                                               \
                                               RISCV_SIGMOID};                                                         \
        const xtsis_nn_lstm_gate gate_forget = {prefix##_FORGET_GATE_INPUT_MULTIPLIER,                                 \
                                                prefix##_FORGET_GATE_INPUT_SHIFT,                                      \
                                                suffix##_forget_gate_input_weights,                                    \
                                                forget_data_kernel_sum,                                                \
                                                prefix##_FORGET_GATE_HIDDEN_MULTIPLIER,                                \
                                                prefix##_FORGET_GATE_HIDDEN_SHIFT,                                     \
                                                suffix##_forget_gate_hidden_weights,                                   \
                                                forget_hidden_kernel_sum,                                              \
                                                suffix##_forget_gate_bias,                                             \
                                                RISCV_SIGMOID};                                                        \
        const xtsis_nn_lstm_gate gate_cell = {prefix##_CELL_GATE_INPUT_MULTIPLIER,                                     \
                                              prefix##_CELL_GATE_INPUT_SHIFT,                                          \
                                              suffix##_cell_gate_input_weights,                                        \
                                              cell_data_kernel_sum,                                                    \
                                              prefix##_CELL_GATE_HIDDEN_MULTIPLIER,                                    \
                                              prefix##_CELL_GATE_HIDDEN_SHIFT,                                         \
                                              suffix##_cell_gate_hidden_weights,                                       \
                                              cell_hidden_kernel_sum,                                                  \
                                              suffix##_cell_gate_bias,                                                 \
                                              RISCV_TANH};                                                             \
        const xtsis_nn_lstm_gate gate_output = {prefix##_OUTPUT_GATE_INPUT_MULTIPLIER,                                 \
                                                prefix##_OUTPUT_GATE_INPUT_SHIFT,                                      \
                                                suffix##_output_gate_input_weights,                                    \
                                                output_data_kernel_sum,                                                \
                                                prefix##_OUTPUT_GATE_HIDDEN_MULTIPLIER,                                \
                                                prefix##_OUTPUT_GATE_HIDDEN_SHIFT,                                     \
                                                suffix##_output_gate_hidden_weights,                                   \
                                                output_hidden_kernel_sum,                                              \
                                                suffix##_output_gate_bias,                                             \
                                                RISCV_SIGMOID};                                                        \
                                                                                                                       \
        const xtsis_nn_lstm_params params = {prefix##_TIME_MAJOR,                                                      \
                                             prefix##_BATCH_SIZE,                                                      \
                                             prefix##_TIME_STEPS,                                                      \
                                             prefix##_INPUT_SIZE,                                                      \
                                             prefix##_HIDDEN_SIZE,                                                     \
                                             prefix##_INPUT_ZERO_POINT,                                                \
                                             prefix##_FORGET_TO_CELL_MULTIPLIER,                                       \
                                             prefix##_FORGET_TO_CELL_SHIFT,                                            \
                                             prefix##_INPUT_TO_CELL_MULTIPLIER,                                        \
                                             prefix##_INPUT_TO_CELL_SHIFT,                                             \
                                             prefix##_CELL_CLIP,                                                       \
                                             prefix##_CELL_SCALE_POWER,                                                \
                                             prefix##_OUTPUT_MULTIPLIER,                                               \
                                             prefix##_OUTPUT_SHIFT,                                                    \
                                             prefix##_OUTPUT_ZERO_POINT,                                               \
                                             gate_forget,                                                              \
                                             gate_input,                                                               \
                                             gate_cell,                                                                \
                                             gate_output};                                                             \
                                                                                                                       \
        xtsis_nn_lstm_context buffers;                                                                                 \
        buffers.temp1 = buffer1;                                                                                       \
        buffers.temp2 = buffer2;                                                                                       \
        buffers.cell_state = buffer3;                                                                                  \
                                                                                                                       \
        BENCH_RUN_SHAPE("lstm_unidirectional_s8_" #suffix,                                                               \
                  "in=" STR(prefix##_INPUT_SIZE) " hidden=" STR(prefix##_HIDDEN_SIZE)                                  \
                  " steps=" STR(prefix##_TIME_STEPS) " batch=" STR(prefix##_BATCH_SIZE),                               \
                  { (void)0; },                                                                                        \
                  { riscv_lstm_unidirectional_s8(suffix##_input_tensor, output, &params, &buffers); },                 \
                  { (void)0; });                                                                                       \
    }

DEFINE_LSTM_BENCH(lstm_1, LSTM_1)
DEFINE_LSTM_BENCH(lstm_2, LSTM_2)
DEFINE_LSTM_BENCH(lstm_one_time_step, LSTM_ONE_TIME_STEP)

/* Typical LSTM: input_size=32, hidden_size=32, time_steps=10, batch=1 */
#define TYP_LSTM_INPUT_SIZE  32
#define TYP_LSTM_HIDDEN_SIZE 32
#define TYP_LSTM_TIME_STEPS  10
#define TYP_LSTM_BATCH_SIZE   1

static int8_t typ_lstm_input_gate_input_w[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_INPUT_SIZE];
static int8_t typ_lstm_forget_gate_input_w[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_INPUT_SIZE];
static int8_t typ_lstm_cell_gate_input_w[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_INPUT_SIZE];
static int8_t typ_lstm_output_gate_input_w[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_INPUT_SIZE];
static int8_t typ_lstm_input_gate_hidden_w[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_HIDDEN_SIZE];
static int8_t typ_lstm_forget_gate_hidden_w[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_HIDDEN_SIZE];
static int8_t typ_lstm_cell_gate_hidden_w[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_HIDDEN_SIZE];
static int8_t typ_lstm_output_gate_hidden_w[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_HIDDEN_SIZE];
static int32_t typ_lstm_input_gate_bias[TYP_LSTM_HIDDEN_SIZE];
static int32_t typ_lstm_forget_gate_bias[TYP_LSTM_HIDDEN_SIZE];
static int32_t typ_lstm_cell_gate_bias[TYP_LSTM_HIDDEN_SIZE];
static int32_t typ_lstm_output_gate_bias[TYP_LSTM_HIDDEN_SIZE];
static int8_t typ_lstm_input_tensor[TYP_LSTM_BATCH_SIZE * TYP_LSTM_TIME_STEPS * TYP_LSTM_INPUT_SIZE];

static int8_t typ_lstm_buf1[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_BATCH_SIZE * TYP_LSTM_TIME_STEPS];
static int8_t typ_lstm_buf2[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_BATCH_SIZE * TYP_LSTM_TIME_STEPS];
static int8_t typ_lstm_buf3[TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_BATCH_SIZE * TYP_LSTM_TIME_STEPS];

static void init_typ_lstm_weights(void)
{
    int i;
    for (i = 0; i < TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_INPUT_SIZE; i++) {
        int8_t v = (int8_t)(i % 9 - 4);
        typ_lstm_input_gate_input_w[i] = v;
        typ_lstm_forget_gate_input_w[i] = v;
        typ_lstm_cell_gate_input_w[i] = v;
        typ_lstm_output_gate_input_w[i] = v;
    }
    for (i = 0; i < TYP_LSTM_HIDDEN_SIZE * TYP_LSTM_HIDDEN_SIZE; i++) {
        int8_t v = (int8_t)(i % 7 - 3);
        typ_lstm_input_gate_hidden_w[i] = v;
        typ_lstm_forget_gate_hidden_w[i] = v;
        typ_lstm_cell_gate_hidden_w[i] = v;
        typ_lstm_output_gate_hidden_w[i] = v;
    }
    memset(typ_lstm_input_gate_bias, 0, sizeof(typ_lstm_input_gate_bias));
    memset(typ_lstm_forget_gate_bias, 0, sizeof(typ_lstm_forget_gate_bias));
    memset(typ_lstm_cell_gate_bias, 0, sizeof(typ_lstm_cell_gate_bias));
    memset(typ_lstm_output_gate_bias, 0, sizeof(typ_lstm_output_gate_bias));
    for (i = 0; i < TYP_LSTM_BATCH_SIZE * TYP_LSTM_TIME_STEPS * TYP_LSTM_INPUT_SIZE; i++)
        typ_lstm_input_tensor[i] = (int8_t)(i % 9 - 4);
}

static void bench_lstm_unidirectional_s8_typical(void)
{
    init_typ_lstm_weights();

    int8_t output[TYP_LSTM_BATCH_SIZE * TYP_LSTM_TIME_STEPS * TYP_LSTM_HIDDEN_SIZE];

    int32_t input_data_ks[TYP_LSTM_HIDDEN_SIZE];
    int32_t forget_data_ks[TYP_LSTM_HIDDEN_SIZE];
    int32_t cell_data_ks[TYP_LSTM_HIDDEN_SIZE];
    int32_t output_data_ks[TYP_LSTM_HIDDEN_SIZE];
    int32_t input_hidden_ks[TYP_LSTM_HIDDEN_SIZE];
    int32_t forget_hidden_ks[TYP_LSTM_HIDDEN_SIZE];
    int32_t cell_hidden_ks[TYP_LSTM_HIDDEN_SIZE];
    int32_t output_hidden_ks[TYP_LSTM_HIDDEN_SIZE];

    riscv_vector_sum_s8(input_data_ks, TYP_LSTM_INPUT_SIZE, TYP_LSTM_HIDDEN_SIZE,
                        typ_lstm_input_gate_input_w, 128, 0, typ_lstm_input_gate_bias);
    riscv_vector_sum_s8(forget_data_ks, TYP_LSTM_INPUT_SIZE, TYP_LSTM_HIDDEN_SIZE,
                        typ_lstm_forget_gate_input_w, 128, 0, typ_lstm_forget_gate_bias);
    riscv_vector_sum_s8(cell_data_ks, TYP_LSTM_INPUT_SIZE, TYP_LSTM_HIDDEN_SIZE,
                        typ_lstm_cell_gate_input_w, 128, 0, typ_lstm_cell_gate_bias);
    riscv_vector_sum_s8(output_data_ks, TYP_LSTM_INPUT_SIZE, TYP_LSTM_HIDDEN_SIZE,
                        typ_lstm_output_gate_input_w, 128, 0, typ_lstm_output_gate_bias);
    riscv_vector_sum_s8(input_hidden_ks, TYP_LSTM_HIDDEN_SIZE, TYP_LSTM_HIDDEN_SIZE,
                        typ_lstm_input_gate_hidden_w, 0, 0, NULL);
    riscv_vector_sum_s8(forget_hidden_ks, TYP_LSTM_HIDDEN_SIZE, TYP_LSTM_HIDDEN_SIZE,
                        typ_lstm_forget_gate_hidden_w, 0, 0, NULL);
    riscv_vector_sum_s8(cell_hidden_ks, TYP_LSTM_HIDDEN_SIZE, TYP_LSTM_HIDDEN_SIZE,
                        typ_lstm_cell_gate_hidden_w, 0, 0, NULL);
    riscv_vector_sum_s8(output_hidden_ks, TYP_LSTM_HIDDEN_SIZE, TYP_LSTM_HIDDEN_SIZE,
                        typ_lstm_output_gate_hidden_w, 0, 0, NULL);

    const xtsis_nn_lstm_gate gi = {1073741824, -2, typ_lstm_input_gate_input_w, input_data_ks,
                                   1073741824, -2, typ_lstm_input_gate_hidden_w, input_hidden_ks,
                                   typ_lstm_input_gate_bias, RISCV_SIGMOID};
    const xtsis_nn_lstm_gate gf = {1073741824, -2, typ_lstm_forget_gate_input_w, forget_data_ks,
                                   1073741824, -2, typ_lstm_forget_gate_hidden_w, forget_hidden_ks,
                                   typ_lstm_forget_gate_bias, RISCV_SIGMOID};
    const xtsis_nn_lstm_gate gc = {1073741824, -2, typ_lstm_cell_gate_input_w, cell_data_ks,
                                   1073741824, -2, typ_lstm_cell_gate_hidden_w, cell_hidden_ks,
                                   typ_lstm_cell_gate_bias, RISCV_TANH};
    const xtsis_nn_lstm_gate go = {1073741824, -2, typ_lstm_output_gate_input_w, output_data_ks,
                                   1073741824, -2, typ_lstm_output_gate_hidden_w, output_hidden_ks,
                                   typ_lstm_output_gate_bias, RISCV_SIGMOID};

    const xtsis_nn_lstm_params params = {
        true, TYP_LSTM_BATCH_SIZE, TYP_LSTM_TIME_STEPS, TYP_LSTM_INPUT_SIZE, TYP_LSTM_HIDDEN_SIZE,
        128, 1073741824, -14, 1073741824, -15, 32767, -14, 1073741824, -8, 0,
        gf, gi, gc, go};

    xtsis_nn_lstm_context buffers = {typ_lstm_buf1, typ_lstm_buf2, typ_lstm_buf3};

    BENCH_RUN_SHAPE("lstm_unidirectional_s8_typical",
                    "in=" STR(TYP_LSTM_INPUT_SIZE) " hidden=" STR(TYP_LSTM_HIDDEN_SIZE)
                    " steps=" STR(TYP_LSTM_TIME_STEPS) " batch=" STR(TYP_LSTM_BATCH_SIZE),
                    { (void)0; },
                    { riscv_lstm_unidirectional_s8(typ_lstm_input_tensor, output, &params, &buffers); },
                    { (void)0; });
}

int main(void)
{
    printf("xtsis-nn Benchmark: lstm_unidirectional_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_lstm_unidirectional_s8_lstm_1();
    bench_lstm_unidirectional_s8_lstm_2();
    bench_lstm_unidirectional_s8_lstm_one_time_step();
    bench_lstm_unidirectional_s8_typical();
    return 0;
}
