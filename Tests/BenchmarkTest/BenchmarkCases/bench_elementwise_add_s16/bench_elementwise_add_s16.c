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

#include "TestData/add_s16/test_data.h"
#include "TestData/add_s16_spill/test_data.h"

/* riscv_elementwise_add_s16: per-element saturating add of two int16 tensors. */
#define DEFINE_ADD_S16_BENCH(suffix, prefix)                                                                           \
    static void bench_elementwise_add_s16_##suffix(void)                                                               \
    {                                                                                                                  \
        int16_t output[prefix##_DST_SIZE];                                                                             \
                                                                                                                       \
        BENCH_RUN_SHAPE("elementwise_add_s16_" #suffix,                                                                  \
                  "size=" STR(prefix##_DST_SIZE),                                                                      \
                  { (void)0; },                                                                                        \
                  {                                                                                                    \
                      riscv_elementwise_add_s16(suffix##_input1,                                                       \
                                                suffix##_input2,                                                       \
                                                prefix##_INPUT1_OFFSET,                                                \
                                                prefix##_INPUT1_MULT,                                                  \
                                                prefix##_INPUT1_SHIFT,                                                 \
                                                prefix##_INPUT2_OFFSET,                                                \
                                                prefix##_INPUT2_MULT,                                                  \
                                                prefix##_INPUT2_SHIFT,                                                 \
                                                prefix##_LEFT_SHIFT,                                                   \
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

DEFINE_ADD_S16_BENCH(add_s16, ADD_S16)
DEFINE_ADD_S16_BENCH(add_s16_spill, ADD_S16_SPILL)

#define TYPICAL_ADD_S16_SIZE 8000

static int16_t typical_add_s16_in1[TYPICAL_ADD_S16_SIZE];
static int16_t typical_add_s16_in2[TYPICAL_ADD_S16_SIZE];
static int16_t typical_add_s16_out[TYPICAL_ADD_S16_SIZE];

static void bench_elementwise_add_s16_typical(void)
{
    for (int i = 0; i < TYPICAL_ADD_S16_SIZE; i++)
    {
        typical_add_s16_in1[i] = (int16_t)(i % 9 - 4);
        typical_add_s16_in2[i] = (int16_t)(i % 7 - 3);
    }

    BENCH_RUN_SHAPE("elementwise_add_s16_typical",
                    "size=" STR(TYPICAL_ADD_S16_SIZE),
                    { (void)0; },
                    {
                        riscv_elementwise_add_s16(typical_add_s16_in1,
                                                  typical_add_s16_in2,
                                                  0, 1073741824, -8,
                                                  0, 1073741824, -8,
                                                  15,
                                                  typical_add_s16_out,
                                                  0, 1073741824, -8,
                                                  -32768, 32767,
                                                  TYPICAL_ADD_S16_SIZE);
                    },
                    { (void)0; });
}

int main(void)
{
    printf("xtsis-nn Benchmark: elementwise_add_s16\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_elementwise_add_s16_add_s16();
    bench_elementwise_add_s16_add_s16_spill();
    bench_elementwise_add_s16_typical();
    return 0;
}
