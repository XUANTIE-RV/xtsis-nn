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

#include "TestData/transpose_default/test_data.h"
#include "TestData/transpose_wchn/test_data.h"
#include "TestData/transpose_nchw/test_data.h"
#include "TestData/transpose_chwn/test_data.h"
#include "TestData/transpose_matrix/test_data.h"
#include "TestData/transpose_ncwh/test_data.h"
#include "TestData/transpose_nwhc/test_data.h"
#include "TestData/transpose_3dim/test_data.h"
#include "TestData/transpose_3dim2/test_data.h"

/* transpose_nhcw skipped: 16 KB rodata per tensor would risk ISRAM overflow */

/* UP: uppercase define prefix, LO: lowercase variable prefix */
#define BENCH_TRANSPOSE(label, UP, LO)                                                         \
    static void bench_transpose_s8_##label(void)                                               \
    {                                                                                          \
        int8_t output[UP##_SIZE];                                                              \
        const xtsis_nn_dims input_dims = UP##_IN_DIM;                                         \
        const xtsis_nn_dims output_dims = UP##_OUT_DIM;                                       \
        const uint32_t perm[UP##_PERM_SIZE] = UP##_PERM;                                      \
        const xtsis_nn_transpose_params tp = {UP##_PERM_SIZE, perm};                          \
        BENCH_RUN_SHAPE(#label,                                                                    \
                  "size=" STR(UP##_SIZE) " ndim=" STR(UP##_PERM_SIZE),                             \
                  { (void)0; },                                                                \
                  { riscv_transpose_s8(LO##_input_tensor, output, &input_dims,                \
                                       &output_dims, &tp); },                                  \
                  { (void)0; });                                                               \
    }

BENCH_TRANSPOSE(default,  TRANSPOSE_DEFAULT,  transpose_default)
BENCH_TRANSPOSE(wchn,     TRANSPOSE_WCHN,     transpose_wchn)
BENCH_TRANSPOSE(nchw,     TRANSPOSE_NCHW,     transpose_nchw)
BENCH_TRANSPOSE(chwn,     TRANSPOSE_CHWN,     transpose_chwn)
BENCH_TRANSPOSE(matrix,   TRANSPOSE_MATRIX,   transpose_matrix)
BENCH_TRANSPOSE(ncwh,     TRANSPOSE_NCWH,     transpose_ncwh)
BENCH_TRANSPOSE(nwhc,     TRANSPOSE_NWHC,     transpose_nwhc)
BENCH_TRANSPOSE(3dim,     TRANSPOSE_3DIM,     transpose_3dim)
BENCH_TRANSPOSE(3dim2,    TRANSPOSE_3DIM2,    transpose_3dim2)

/* Typical: NHWC -> NCHW on 1x5x25x64 feature map (8000 elements) */
#define TYPICAL_TRANSPOSE_SIZE 8000

static int8_t typical_transpose_input[TYPICAL_TRANSPOSE_SIZE];
static int8_t typical_transpose_output[TYPICAL_TRANSPOSE_SIZE];

static void bench_transpose_s8_typical(void)
{
    for (int i = 0; i < TYPICAL_TRANSPOSE_SIZE; i++)
        typical_transpose_input[i] = (int8_t)(i % 9 - 4);

    const xtsis_nn_dims input_dims  = {1, 5, 25, 64};
    const xtsis_nn_dims output_dims = {1, 64, 5, 25};
    const uint32_t perm[4] = {0, 3, 1, 2};
    const xtsis_nn_transpose_params tp = {4, perm};

    BENCH_RUN_SHAPE("transpose_s8_typical",
                    "size=" STR(TYPICAL_TRANSPOSE_SIZE) " NHWC->NCHW 1x5x25x64",
                    { (void)0; },
                    { riscv_transpose_s8(typical_transpose_input, typical_transpose_output,
                                         &input_dims, &output_dims, &tp); },
                    { (void)0; });
}

int main(void)
{
    printf("xtsis-nn Benchmark: transpose_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_transpose_s8_default();
    bench_transpose_s8_wchn();
    bench_transpose_s8_nchw();
    bench_transpose_s8_chwn();
    bench_transpose_s8_matrix();
    bench_transpose_s8_ncwh();
    bench_transpose_s8_nwhc();
    bench_transpose_s8_3dim();
    bench_transpose_s8_3dim2();
    bench_transpose_s8_typical();
    return 0;
}
