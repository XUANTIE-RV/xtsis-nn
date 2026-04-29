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

#include "TestData/lstm_1_s16/test_data.h"
#include "TestData/lstm_2_s16/test_data.h"
#include "TestData/lstm_one_time_step_s16/test_data.h"

/* Shared scratch buffers (int16) sized to the largest test case. */
#define LARGEST_BUFFER_SIZE (LSTM_1_S16_HIDDEN_SIZE * LSTM_1_S16_BATCH_SIZE * LSTM_1_S16_TIME_STEPS)
static int16_t buffer1[LARGEST_BUFFER_SIZE];
static int16_t buffer2[LARGEST_BUFFER_SIZE];
static int16_t buffer3[LARGEST_BUFFER_SIZE];

/* riscv_lstm_unidirectional_s16: int16 unidirectional LSTM cell.
 * Setup phase (8 vector_sums + gate/params construction) runs once
 * outside BENCH_RUN; only the LSTM forward pass itself is measured.
 * Differences from s8 variant: int16 buffers, int64 kernel_sum arrays,
 * riscv_vector_sum_s8_s64 (no leading-offset arg). */
#define DEFINE_LSTM_S16_BENCH(suffix, prefix)                                                                          \
    static void bench_lstm_unidirectional_s16_##suffix(void)                                                           \
    {                                                                                                                  \
        int16_t output[prefix##_BATCH_SIZE * prefix##_TIME_STEPS * prefix##_HIDDEN_SIZE];                              \
                                                                                                                       \
        int64_t input_data_kernel_sum[prefix##_HIDDEN_SIZE];                                                           \
        int64_t forget_data_kernel_sum[prefix##_HIDDEN_SIZE];                                                          \
        int64_t cell_data_kernel_sum[prefix##_HIDDEN_SIZE];                                                            \
        int64_t output_data_kernel_sum[prefix##_HIDDEN_SIZE];                                                          \
        int64_t input_hidden_kernel_sum[prefix##_HIDDEN_SIZE];                                                         \
        int64_t forget_hidden_kernel_sum[prefix##_HIDDEN_SIZE];                                                        \
        int64_t cell_hidden_kernel_sum[prefix##_HIDDEN_SIZE];                                                          \
        int64_t output_hidden_kernel_sum[prefix##_HIDDEN_SIZE];                                                        \
                                                                                                                       \
        riscv_vector_sum_s8_s64(input_data_kernel_sum,                                                                 \
                                prefix##_INPUT_SIZE,                                                                   \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                suffix##_input_gate_input_weights,                                                     \
                                prefix##_INPUT_ZERO_POINT,                                                              \
                                suffix##_input_gate_bias);                                                             \
        riscv_vector_sum_s8_s64(forget_data_kernel_sum,                                                                \
                                prefix##_INPUT_SIZE,                                                                   \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                suffix##_forget_gate_input_weights,                                                    \
                                prefix##_INPUT_ZERO_POINT,                                                              \
                                suffix##_forget_gate_bias);                                                            \
        riscv_vector_sum_s8_s64(cell_data_kernel_sum,                                                                  \
                                prefix##_INPUT_SIZE,                                                                   \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                suffix##_cell_gate_input_weights,                                                      \
                                prefix##_INPUT_ZERO_POINT,                                                              \
                                suffix##_cell_gate_bias);                                                              \
        riscv_vector_sum_s8_s64(output_data_kernel_sum,                                                                \
                                prefix##_INPUT_SIZE,                                                                   \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                suffix##_output_gate_input_weights,                                                    \
                                prefix##_INPUT_ZERO_POINT,                                                              \
                                suffix##_output_gate_bias);                                                            \
        riscv_vector_sum_s8_s64(input_hidden_kernel_sum,                                                               \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                suffix##_input_gate_hidden_weights,                                                    \
                                -prefix##_OUTPUT_ZERO_POINT,                                                           \
                                NULL);                                                                                 \
        riscv_vector_sum_s8_s64(forget_hidden_kernel_sum,                                                              \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                suffix##_forget_gate_hidden_weights,                                                   \
                                -prefix##_OUTPUT_ZERO_POINT,                                                           \
                                NULL);                                                                                 \
        riscv_vector_sum_s8_s64(cell_hidden_kernel_sum,                                                                \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                suffix##_cell_gate_hidden_weights,                                                     \
                                -prefix##_OUTPUT_ZERO_POINT,                                                           \
                                NULL);                                                                                 \
        riscv_vector_sum_s8_s64(output_hidden_kernel_sum,                                                              \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                prefix##_HIDDEN_SIZE,                                                                  \
                                suffix##_output_gate_hidden_weights,                                                   \
                                -prefix##_OUTPUT_ZERO_POINT,                                                           \
                                NULL);                                                                                 \
                                                                                                                       \
        const cmsis_nn_lstm_gate gate_input = {prefix##_INPUT_GATE_INPUT_MULTIPLIER,                                   \
                                               prefix##_INPUT_GATE_INPUT_SHIFT,                                        \
                                               suffix##_input_gate_input_weights,                                      \
                                               input_data_kernel_sum,                                                  \
                                               prefix##_INPUT_GATE_HIDDEN_MULTIPLIER,                                  \
                                               prefix##_INPUT_GATE_HIDDEN_SHIFT,                                       \
                                               suffix##_input_gate_hidden_weights,                                     \
                                               input_hidden_kernel_sum,                                                \
                                               suffix##_input_gate_bias,                                               \
                                               RISCV_SIGMOID};                                                         \
        const cmsis_nn_lstm_gate gate_forget = {prefix##_FORGET_GATE_INPUT_MULTIPLIER,                                 \
                                                prefix##_FORGET_GATE_INPUT_SHIFT,                                      \
                                                suffix##_forget_gate_input_weights,                                    \
                                                forget_data_kernel_sum,                                                \
                                                prefix##_FORGET_GATE_HIDDEN_MULTIPLIER,                                \
                                                prefix##_FORGET_GATE_HIDDEN_SHIFT,                                     \
                                                suffix##_forget_gate_hidden_weights,                                   \
                                                forget_hidden_kernel_sum,                                              \
                                                suffix##_forget_gate_bias,                                             \
                                                RISCV_SIGMOID};                                                        \
        const cmsis_nn_lstm_gate gate_cell = {prefix##_CELL_GATE_INPUT_MULTIPLIER,                                     \
                                              prefix##_CELL_GATE_INPUT_SHIFT,                                          \
                                              suffix##_cell_gate_input_weights,                                        \
                                              cell_data_kernel_sum,                                                    \
                                              prefix##_CELL_GATE_HIDDEN_MULTIPLIER,                                    \
                                              prefix##_CELL_GATE_HIDDEN_SHIFT,                                         \
                                              suffix##_cell_gate_hidden_weights,                                       \
                                              cell_hidden_kernel_sum,                                                  \
                                              suffix##_cell_gate_bias,                                                 \
                                              RISCV_TANH};                                                             \
        const cmsis_nn_lstm_gate gate_output = {prefix##_OUTPUT_GATE_INPUT_MULTIPLIER,                                 \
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
        const cmsis_nn_lstm_params params = {prefix##_TIME_MAJOR,                                                      \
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
        cmsis_nn_lstm_context buffers;                                                                                 \
        buffers.temp1 = buffer1;                                                                                       \
        buffers.temp2 = buffer2;                                                                                       \
        buffers.cell_state = buffer3;                                                                                  \
                                                                                                                       \
        BENCH_RUN_SHAPE("lstm_unidirectional_s16_" #suffix,                                                              \
                  "in=" STR(prefix##_INPUT_SIZE) " hidden=" STR(prefix##_HIDDEN_SIZE)                                  \
                  " steps=" STR(prefix##_TIME_STEPS) " batch=" STR(prefix##_BATCH_SIZE),                               \
                  { (void)0; },                                                                                        \
                  { riscv_lstm_unidirectional_s16(suffix##_input_tensor, output, &params, &buffers); },                \
                  { (void)0; });                                                                                       \
    }

DEFINE_LSTM_S16_BENCH(lstm_1_s16, LSTM_1_S16)
DEFINE_LSTM_S16_BENCH(lstm_2_s16, LSTM_2_S16)
DEFINE_LSTM_S16_BENCH(lstm_one_time_step_s16, LSTM_ONE_TIME_STEP_S16)

int main(void)
{
    printf("CMSIS-NN Benchmark: lstm_unidirectional_s16\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_lstm_unidirectional_s16_lstm_1_s16();
    bench_lstm_unidirectional_s16_lstm_2_s16();
    bench_lstm_unidirectional_s16_lstm_one_time_step_s16();
    return 0;
}
