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
#include <riscv_nnsupportfunctions.h>

#include "bench_framework.h"

#include "TestData/mul_s16/test_data.h"
#include "TestData/mul_s16_spill/test_data.h"
#include "TestData/mul_acc_s16/test_data.h"
#include "TestData/mul_acc_s16_spill/test_data.h"

/* Tiny inline data for s16_s8 and batch_offset variants (no TestData/ files). */
static const int16_t mul_s16_s8_input1[] = {1, -2, 30, -40, 100};
static const int16_t mul_s16_s8_input2[] = {3, 4, -5, -4, 2};

static const int16_t mul_s16_batch_input1[] = {1, 3, -2, 5, 2, -3, 4, -3};
static const int16_t mul_s16_batch_input2[] = {2, -1, -2, -1, 3, 2, -2, 3};

/* riscv_elementwise_mul_s16 */
#define DEFINE_MUL_S16_BENCH(suffix, prefix)                                                                           \
    static void bench_elementwise_mul_s16_##suffix(void)                                                               \
    {                                                                                                                  \
        int16_t output[prefix##_DST_SIZE];                                                                             \
                                                                                                                       \
        BENCH_RUN_SHAPE("elementwise_mul_s16_" #suffix,                                                                  \
                  "size=" STR(prefix##_DST_SIZE),                                                                      \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_elementwise_mul_s16(suffix##_input1,                                                       \
                                                suffix##_input2,                                                       \
                                                prefix##_INPUT1_OFFSET,                                                \
                                                prefix##_INPUT2_OFFSET,                                                \
                                                output,                                                                \
                                                prefix##_OUTPUT_OFFSET,                                                \
                                                prefix##_OUTPUT_MULT,                                                  \
                                                prefix##_OUTPUT_SHIFT,                                                 \
                                                prefix##_OUT_ACTIVATION_MIN,                                           \
                                                prefix##_OUT_ACTIVATION_MAX,                                           \
                                                prefix##_DST_SIZE);                                                    \
                  },                                                                                                   \
                  { (void)0; });                                                                                       \
    }

DEFINE_MUL_S16_BENCH(mul_s16, MUL_S16)
DEFINE_MUL_S16_BENCH(mul_s16_spill, MUL_S16_SPILL)

/* riscv_elementwise_mul_acc_s16: accumulating mul (output += in1*in2). */
#define DEFINE_MUL_ACC_S16_BENCH(suffix, prefix)                                                                       \
    static void bench_elementwise_mul_acc_s16_##suffix(void)                                                           \
    {                                                                                                                  \
        int16_t output[prefix##_DST_SIZE];                                                                             \
        for (int i = 0; i < prefix##_DST_SIZE; i++)                                                                    \
            output[i] = suffix##_output_init[i];                                                                       \
                                                                                                                       \
        BENCH_RUN_SHAPE("elementwise_mul_acc_s16_" #suffix,                                                              \
                  "size=" STR(prefix##_DST_SIZE),                                                                      \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_elementwise_mul_acc_s16(suffix##_input1,                                                   \
                                                    suffix##_input2,                                                   \
                                                    prefix##_INPUT1_OFFSET,                                            \
                                                    prefix##_INPUT2_OFFSET,                                            \
                                                    output,                                                            \
                                                    prefix##_OUTPUT_OFFSET,                                            \
                                                    prefix##_OUTPUT_MULT,                                              \
                                                    prefix##_OUTPUT_SHIFT,                                             \
                                                    prefix##_OUT_ACTIVATION_MIN,                                       \
                                                    prefix##_OUT_ACTIVATION_MAX,                                       \
                                                    prefix##_DST_SIZE);                                                \
                  },                                                                                                   \
                  { (void)0; });                                                                                       \
    }

DEFINE_MUL_ACC_S16_BENCH(mul_acc_s16, MUL_ACC_S16)
DEFINE_MUL_ACC_S16_BENCH(mul_acc_s16_spill, MUL_ACC_S16_SPILL)

/* riscv_elementwise_mul_s16_s8: int16 inputs -> int8 output. Tiny inline data. */
static void bench_elementwise_mul_s16_s8_basic(void)
{
    int8_t output[5];

    BENCH_RUN_SHAPE("elementwise_mul_s16_s8_basic",
              "size=5",
              { (void)0; },
              {
                  riscv_elementwise_mul_s16_s8(mul_s16_s8_input1,
                                               mul_s16_s8_input2,
                                               output,
                                               0,
                                               0x7fffffff,
                                               0,
                                               5,
                                               1,
                                               1);
              },
              { (void)0; });
}

/* riscv_elementwise_mul_s16_batch_offset: int16 inputs/output with batch
 * stride. Tiny inline data. */
static void bench_elementwise_mul_s16_batch_offset_strided(void)
{
    int16_t output[16];

    BENCH_RUN_SHAPE("elementwise_mul_s16_batch_offset_strided",
              "size=4 batches=2",
              { (void)0; },
              {
                  riscv_elementwise_mul_s16_batch_offset(mul_s16_batch_input1,
                                                         mul_s16_batch_input2,
                                                         output,
                                                         0,
                                                         0x7fffffff,
                                                         0,
                                                         4,
                                                         2,
                                                         2);
              },
              { (void)0; });
}

#define TYPICAL_MUL_S16_SIZE 8000

static int16_t typical_mul_s16_in1[TYPICAL_MUL_S16_SIZE];
static int16_t typical_mul_s16_in2[TYPICAL_MUL_S16_SIZE];
static int16_t typical_mul_s16_out[TYPICAL_MUL_S16_SIZE];

static void bench_elementwise_mul_s16_typical(void)
{
    for (int i = 0; i < TYPICAL_MUL_S16_SIZE; i++)
    {
        typical_mul_s16_in1[i] = (int16_t)(i % 9 - 4);
        typical_mul_s16_in2[i] = (int16_t)(i % 7 - 3);
    }

    BENCH_RUN_SHAPE("elementwise_mul_s16_typical",
                    "size=" STR(TYPICAL_MUL_S16_SIZE),
                    { (void)0; },
                    {
                        riscv_elementwise_mul_s16(typical_mul_s16_in1,
                                                  typical_mul_s16_in2,
                                                  0, 0,
                                                  typical_mul_s16_out,
                                                  0, 1073741824, -8,
                                                  -32768, 32767,
                                                  TYPICAL_MUL_S16_SIZE);
                    },
                    { (void)0; });
}

int main(void)
{
    printf("xtsis-nn Benchmark: elementwise_mul_s16 (and variants)\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_elementwise_mul_s16_mul_s16();
    bench_elementwise_mul_s16_mul_s16_spill();
    bench_elementwise_mul_acc_s16_mul_acc_s16();
    bench_elementwise_mul_acc_s16_mul_acc_s16_spill();
    bench_elementwise_mul_s16_s8_basic();
    bench_elementwise_mul_s16_batch_offset_strided();
    bench_elementwise_mul_s16_typical();
    return 0;
}
