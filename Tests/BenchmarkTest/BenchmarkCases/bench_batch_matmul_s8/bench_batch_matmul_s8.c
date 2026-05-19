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

#include "TestData/batch_matmul_1_s8/test_data.h"
#include "TestData/batch_matmul_2_s8/test_data.h"
#include "TestData/batch_matmul_3_s8/test_data.h"
#include "TestData/batch_matmul_4_s8/test_data.h"
#include "TestData/batch_matmul_1_s16/test_data.h"
#include "TestData/batch_matmul_2_s16/test_data.h"

/* Typical batch matmul s8: adj_x=0, adj_y=0 */
static void bench_batch_matmul_s8_typical(void)
{
    int8_t output[BATCH_MATMUL_1_S8_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_bmm_params bmm_params = {0, 0,
                                      {BATCH_MATMUL_1_S8_LHS_OFFSET,
                                       BATCH_MATMUL_1_S8_RHS_OFFSET,
                                       BATCH_MATMUL_1_S8_OUTPUT_OFFSET,
                                       {BATCH_MATMUL_1_S8_ACTIVATION_MIN, BATCH_MATMUL_1_S8_ACTIVATION_MAX}}};
    cmsis_nn_per_tensor_quant_params quant_params = {BATCH_MATMUL_1_S8_OUTPUT_MULTIPLIER,
                                                     BATCH_MATMUL_1_S8_OUTPUT_SHIFT};
    cmsis_nn_dims lhs_shape = {BATCH_MATMUL_1_S8_LHS_BATCH, BATCH_MATMUL_1_S8_LHS_HEIGHT,
                                BATCH_MATMUL_1_S8_LHS_ROWS,  BATCH_MATMUL_1_S8_LHS_COLS};
    cmsis_nn_dims rhs_shape = {BATCH_MATMUL_1_S8_RHS_BATCH, BATCH_MATMUL_1_S8_RHS_HEIGHT,
                                BATCH_MATMUL_1_S8_RHS_COLS,  BATCH_MATMUL_1_S8_RHS_ROWS};
    cmsis_nn_dims output_shape = {BATCH_MATMUL_1_S8_OUTPUT_BATCH, BATCH_MATMUL_1_S8_OUTPUT_HEIGHT,
                                   BATCH_MATMUL_1_S8_OUTPUT_ROWS,  BATCH_MATMUL_1_S8_OUTPUT_COLS};

    int32_t buf_size = riscv_fully_connected_s8_get_buffer_size(&output_shape);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("batch_matmul_s8_typical",
              "lhs=" STR(BATCH_MATMUL_1_S8_LHS_ROWS) "x" STR(BATCH_MATMUL_1_S8_LHS_COLS)
              " rhs=" STR(BATCH_MATMUL_1_S8_RHS_ROWS) "x" STR(BATCH_MATMUL_1_S8_RHS_COLS)
              " out=" STR(BATCH_MATMUL_1_S8_OUTPUT_ROWS) "x" STR(BATCH_MATMUL_1_S8_OUTPUT_COLS),
              { (void)0; },
              {
                  riscv_batch_matmul_s8(&ctx, &bmm_params, &quant_params,
                                        &lhs_shape, batch_matmul_1_s8_lhs_input_tensor,
                                        &rhs_shape, batch_matmul_1_s8_rhs_transposed_tensor,
                                        &output_shape, output);
              },
              {
                  if (ctx.buf) { memset(ctx.buf, 0, buf_size); free(ctx.buf); }
              });
}

/* riscv_batch_matmul_s8: adj_x=0, adj_y=1 */
static void bench_batch_matmul_s8_2(void)
{
    int8_t output[BATCH_MATMUL_2_S8_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_bmm_params bmm_params = {0, 1,
                                      {BATCH_MATMUL_2_S8_LHS_OFFSET,
                                       BATCH_MATMUL_2_S8_RHS_OFFSET,
                                       BATCH_MATMUL_2_S8_OUTPUT_OFFSET,
                                       {BATCH_MATMUL_2_S8_ACTIVATION_MIN, BATCH_MATMUL_2_S8_ACTIVATION_MAX}}};
    cmsis_nn_per_tensor_quant_params quant_params = {BATCH_MATMUL_2_S8_OUTPUT_MULTIPLIER,
                                                     BATCH_MATMUL_2_S8_OUTPUT_SHIFT};
    cmsis_nn_dims lhs_shape = {BATCH_MATMUL_2_S8_LHS_BATCH, BATCH_MATMUL_2_S8_LHS_HEIGHT,
                                BATCH_MATMUL_2_S8_LHS_ROWS,  BATCH_MATMUL_2_S8_LHS_COLS};
    cmsis_nn_dims rhs_shape = {BATCH_MATMUL_2_S8_RHS_BATCH, BATCH_MATMUL_2_S8_RHS_HEIGHT,
                                BATCH_MATMUL_2_S8_RHS_ROWS,  BATCH_MATMUL_2_S8_RHS_COLS};
    cmsis_nn_dims output_shape = {BATCH_MATMUL_2_S8_OUTPUT_BATCH, BATCH_MATMUL_2_S8_OUTPUT_HEIGHT,
                                   BATCH_MATMUL_2_S8_OUTPUT_ROWS,  BATCH_MATMUL_2_S8_OUTPUT_COLS};

    int32_t buf_size = riscv_fully_connected_s8_get_buffer_size(&output_shape);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("batch_matmul_s8_2_adj01",
              "lhs=" STR(BATCH_MATMUL_2_S8_LHS_ROWS) "x" STR(BATCH_MATMUL_2_S8_LHS_COLS)
              " rhs=" STR(BATCH_MATMUL_2_S8_RHS_ROWS) "x" STR(BATCH_MATMUL_2_S8_RHS_COLS)
              " out=" STR(BATCH_MATMUL_2_S8_OUTPUT_ROWS) "x" STR(BATCH_MATMUL_2_S8_OUTPUT_COLS),
              { (void)0; },
              {
                  riscv_batch_matmul_s8(&ctx, &bmm_params, &quant_params,
                                        &lhs_shape, batch_matmul_2_s8_lhs_input_tensor,
                                        &rhs_shape, batch_matmul_2_s8_rhs_input_tensor,
                                        &output_shape, output);
              },
              {
                  if (ctx.buf) { memset(ctx.buf, 0, buf_size); free(ctx.buf); }
              });
}

/* riscv_batch_matmul_s8: adj_x=1, adj_y=0 */
static void bench_batch_matmul_s8_3(void)
{
    int8_t output[BATCH_MATMUL_3_S8_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_bmm_params bmm_params = {1, 0,
                                      {BATCH_MATMUL_3_S8_LHS_OFFSET,
                                       BATCH_MATMUL_3_S8_RHS_OFFSET,
                                       BATCH_MATMUL_3_S8_OUTPUT_OFFSET,
                                       {BATCH_MATMUL_3_S8_ACTIVATION_MIN, BATCH_MATMUL_3_S8_ACTIVATION_MAX}}};
    cmsis_nn_per_tensor_quant_params quant_params = {BATCH_MATMUL_3_S8_OUTPUT_MULTIPLIER,
                                                     BATCH_MATMUL_3_S8_OUTPUT_SHIFT};
    cmsis_nn_dims lhs_shape = {BATCH_MATMUL_3_S8_LHS_BATCH, BATCH_MATMUL_3_S8_LHS_HEIGHT,
                                BATCH_MATMUL_3_S8_LHS_COLS,  BATCH_MATMUL_3_S8_LHS_ROWS};
    cmsis_nn_dims rhs_shape = {BATCH_MATMUL_3_S8_RHS_BATCH, BATCH_MATMUL_3_S8_RHS_HEIGHT,
                                BATCH_MATMUL_3_S8_RHS_COLS,  BATCH_MATMUL_3_S8_RHS_ROWS};
    cmsis_nn_dims output_shape = {BATCH_MATMUL_3_S8_OUTPUT_BATCH, BATCH_MATMUL_3_S8_OUTPUT_HEIGHT,
                                   BATCH_MATMUL_3_S8_OUTPUT_ROWS,  BATCH_MATMUL_3_S8_OUTPUT_COLS};

    int32_t buf_size = riscv_fully_connected_s8_get_buffer_size(&output_shape);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("batch_matmul_s8_3_adj10",
              "lhs=" STR(BATCH_MATMUL_3_S8_LHS_ROWS) "x" STR(BATCH_MATMUL_3_S8_LHS_COLS)
              " rhs=" STR(BATCH_MATMUL_3_S8_RHS_ROWS) "x" STR(BATCH_MATMUL_3_S8_RHS_COLS)
              " out=" STR(BATCH_MATMUL_3_S8_OUTPUT_ROWS) "x" STR(BATCH_MATMUL_3_S8_OUTPUT_COLS),
              { (void)0; },
              {
                  riscv_batch_matmul_s8(&ctx, &bmm_params, &quant_params,
                                        &lhs_shape, batch_matmul_3_s8_lhs_transposed_tensor,
                                        &rhs_shape, batch_matmul_3_s8_rhs_transposed_tensor,
                                        &output_shape, output);
              },
              {
                  if (ctx.buf) { memset(ctx.buf, 0, buf_size); free(ctx.buf); }
              });
}

/* riscv_batch_matmul_s8: adj_x=1, adj_y=1 */
static void bench_batch_matmul_s8_4(void)
{
    int8_t output[BATCH_MATMUL_4_S8_DST_SIZE];

    cmsis_nn_context ctx;
    cmsis_nn_bmm_params bmm_params = {1, 1,
                                      {BATCH_MATMUL_4_S8_LHS_OFFSET,
                                       BATCH_MATMUL_4_S8_RHS_OFFSET,
                                       BATCH_MATMUL_4_S8_OUTPUT_OFFSET,
                                       {BATCH_MATMUL_4_S8_ACTIVATION_MIN, BATCH_MATMUL_4_S8_ACTIVATION_MAX}}};
    cmsis_nn_per_tensor_quant_params quant_params = {BATCH_MATMUL_4_S8_OUTPUT_MULTIPLIER,
                                                     BATCH_MATMUL_4_S8_OUTPUT_SHIFT};
    cmsis_nn_dims lhs_shape = {BATCH_MATMUL_4_S8_LHS_BATCH, BATCH_MATMUL_4_S8_LHS_HEIGHT,
                                BATCH_MATMUL_4_S8_LHS_COLS,  BATCH_MATMUL_4_S8_LHS_ROWS};
    cmsis_nn_dims rhs_shape = {BATCH_MATMUL_4_S8_RHS_BATCH, BATCH_MATMUL_4_S8_RHS_HEIGHT,
                                BATCH_MATMUL_4_S8_RHS_ROWS,  BATCH_MATMUL_4_S8_RHS_COLS};
    cmsis_nn_dims output_shape = {BATCH_MATMUL_4_S8_OUTPUT_BATCH, BATCH_MATMUL_4_S8_OUTPUT_HEIGHT,
                                   BATCH_MATMUL_4_S8_OUTPUT_ROWS,  BATCH_MATMUL_4_S8_OUTPUT_COLS};

    int32_t buf_size = riscv_fully_connected_s8_get_buffer_size(&output_shape);
    ctx.buf = malloc(buf_size);
    ctx.size = 0;

    BENCH_RUN_SHAPE("batch_matmul_s8_4_adj11",
              "lhs=" STR(BATCH_MATMUL_4_S8_LHS_ROWS) "x" STR(BATCH_MATMUL_4_S8_LHS_COLS)
              " rhs=" STR(BATCH_MATMUL_4_S8_RHS_ROWS) "x" STR(BATCH_MATMUL_4_S8_RHS_COLS)
              " out=" STR(BATCH_MATMUL_4_S8_OUTPUT_ROWS) "x" STR(BATCH_MATMUL_4_S8_OUTPUT_COLS),
              { (void)0; },
              {
                  riscv_batch_matmul_s8(&ctx, &bmm_params, &quant_params,
                                        &lhs_shape, batch_matmul_4_s8_lhs_transposed_tensor,
                                        &rhs_shape, batch_matmul_4_s8_rhs_input_tensor,
                                        &output_shape, output);
              },
              {
                  if (ctx.buf) { memset(ctx.buf, 0, buf_size); free(ctx.buf); }
              });
}

/* riscv_batch_matmul_s16: adj_x=0, adj_y=0 */
static void bench_batch_matmul_s16_1(void)
{
    int16_t output[BATCH_MATMUL_1_S16_DST_SIZE];

    cmsis_nn_context ctx = {.buf = NULL, .size = 0};
    cmsis_nn_bmm_params bmm_params = {0, 0,
                                      {BATCH_MATMUL_1_S16_LHS_OFFSET,
                                       BATCH_MATMUL_1_S16_RHS_OFFSET,
                                       BATCH_MATMUL_1_S16_OUTPUT_OFFSET,
                                       {BATCH_MATMUL_1_S16_ACTIVATION_MIN, BATCH_MATMUL_1_S16_ACTIVATION_MAX}}};
    cmsis_nn_per_tensor_quant_params quant_params = {BATCH_MATMUL_1_S16_OUTPUT_MULTIPLIER,
                                                     BATCH_MATMUL_1_S16_OUTPUT_SHIFT};
    cmsis_nn_dims lhs_shape = {BATCH_MATMUL_1_S16_LHS_BATCH, BATCH_MATMUL_1_S16_LHS_HEIGHT,
                                BATCH_MATMUL_1_S16_LHS_ROWS,  BATCH_MATMUL_1_S16_LHS_COLS};
    cmsis_nn_dims rhs_shape = {BATCH_MATMUL_1_S16_RHS_BATCH, BATCH_MATMUL_1_S16_RHS_HEIGHT,
                                BATCH_MATMUL_1_S16_RHS_COLS,  BATCH_MATMUL_1_S16_RHS_ROWS};
    cmsis_nn_dims output_shape = {BATCH_MATMUL_1_S16_OUTPUT_BATCH, BATCH_MATMUL_1_S16_OUTPUT_HEIGHT,
                                   BATCH_MATMUL_1_S16_OUTPUT_ROWS,  BATCH_MATMUL_1_S16_OUTPUT_COLS};

    BENCH_RUN_SHAPE("batch_matmul_s16_1_adj00",
              "lhs=" STR(BATCH_MATMUL_1_S16_LHS_ROWS) "x" STR(BATCH_MATMUL_1_S16_LHS_COLS)
              " rhs=" STR(BATCH_MATMUL_1_S16_RHS_ROWS) "x" STR(BATCH_MATMUL_1_S16_RHS_COLS)
              " out=" STR(BATCH_MATMUL_1_S16_OUTPUT_ROWS) "x" STR(BATCH_MATMUL_1_S16_OUTPUT_COLS),
              { (void)0; },
              {
                  riscv_batch_matmul_s16(&ctx, &bmm_params, &quant_params,
                                         &lhs_shape, batch_matmul_1_s16_lhs_input_tensor,
                                         &rhs_shape, batch_matmul_1_s16_rhs_transposed_tensor,
                                         &output_shape, output);
              },
              { (void)0; });
}

/* riscv_batch_matmul_s16: adj_x=0, adj_y=1 */
static void bench_batch_matmul_s16_2(void)
{
    int16_t output[BATCH_MATMUL_2_S16_DST_SIZE];

    cmsis_nn_context ctx = {.buf = NULL, .size = 0};
    cmsis_nn_bmm_params bmm_params = {0, 1,
                                      {BATCH_MATMUL_2_S16_LHS_OFFSET,
                                       BATCH_MATMUL_2_S16_RHS_OFFSET,
                                       BATCH_MATMUL_2_S16_OUTPUT_OFFSET,
                                       {BATCH_MATMUL_2_S16_ACTIVATION_MIN, BATCH_MATMUL_2_S16_ACTIVATION_MAX}}};
    cmsis_nn_per_tensor_quant_params quant_params = {BATCH_MATMUL_2_S16_OUTPUT_MULTIPLIER,
                                                     BATCH_MATMUL_2_S16_OUTPUT_SHIFT};
    cmsis_nn_dims lhs_shape = {BATCH_MATMUL_2_S16_LHS_BATCH, BATCH_MATMUL_2_S16_LHS_HEIGHT,
                                BATCH_MATMUL_2_S16_LHS_ROWS,  BATCH_MATMUL_2_S16_LHS_COLS};
    cmsis_nn_dims rhs_shape = {BATCH_MATMUL_2_S16_RHS_BATCH, BATCH_MATMUL_2_S16_RHS_HEIGHT,
                                BATCH_MATMUL_2_S16_RHS_ROWS,  BATCH_MATMUL_2_S16_RHS_COLS};
    cmsis_nn_dims output_shape = {BATCH_MATMUL_2_S16_OUTPUT_BATCH, BATCH_MATMUL_2_S16_OUTPUT_HEIGHT,
                                   BATCH_MATMUL_2_S16_OUTPUT_ROWS,  BATCH_MATMUL_2_S16_OUTPUT_COLS};

    BENCH_RUN_SHAPE("batch_matmul_s16_2_adj01",
              "lhs=" STR(BATCH_MATMUL_2_S16_LHS_ROWS) "x" STR(BATCH_MATMUL_2_S16_LHS_COLS)
              " rhs=" STR(BATCH_MATMUL_2_S16_RHS_ROWS) "x" STR(BATCH_MATMUL_2_S16_RHS_COLS)
              " out=" STR(BATCH_MATMUL_2_S16_OUTPUT_ROWS) "x" STR(BATCH_MATMUL_2_S16_OUTPUT_COLS),
              { (void)0; },
              {
                  riscv_batch_matmul_s16(&ctx, &bmm_params, &quant_params,
                                         &lhs_shape, batch_matmul_2_s16_lhs_input_tensor,
                                         &rhs_shape, batch_matmul_2_s16_rhs_input_tensor,
                                         &output_shape, output);
              },
              { (void)0; });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: batch_matmul_s8 and s16\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_batch_matmul_s8_typical();
    bench_batch_matmul_s8_2();
    bench_batch_matmul_s8_3();
    bench_batch_matmul_s8_4();
    bench_batch_matmul_s16_1();
    bench_batch_matmul_s16_2();
    return 0;
}
