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

#include "TestData/softmax/test_data.h"
#include "TestData/softmax_classifier/test_data.h"

static void bench_softmax_s8_basic(void)
{
    const int32_t num_rows = SOFTMAX_NUM_ROWS;
    const int32_t row_size = SOFTMAX_ROW_SIZE;
    const int32_t mult = SOFTMAX_INPUT_MULT;
    const int32_t shift = SOFTMAX_INPUT_LEFT_SHIFT;
    const int32_t diff_min = SOFTMAX_DIFF_MIN;
    const int8_t *input_data = softmax_input;
    int8_t output[SOFTMAX_DST_SIZE];

    BENCH_RUN_SHAPE("softmax_s8",
              "rows=" STR(SOFTMAX_NUM_ROWS) " cols=" STR(SOFTMAX_ROW_SIZE),
              { (void)0; },
              { riscv_softmax_s8(input_data, num_rows, row_size, mult, shift, diff_min, output); },
              { (void)0; });
}

/* 1000-class classifier softmax: a single row with row_size=1000.
 * Representative of the final softmax layer in image-classification networks. */
static void bench_softmax_s8_classifier(void)
{
    const int32_t num_rows = SOFTMAX_CLASSIFIER_NUM_ROWS;
    const int32_t row_size = SOFTMAX_CLASSIFIER_ROW_SIZE;
    const int32_t mult = SOFTMAX_CLASSIFIER_INPUT_MULT;
    const int32_t shift = SOFTMAX_CLASSIFIER_INPUT_LEFT_SHIFT;
    const int32_t diff_min = SOFTMAX_CLASSIFIER_DIFF_MIN;
    const int8_t *input_data = softmax_classifier_input;
    int8_t output[SOFTMAX_CLASSIFIER_DST_SIZE];

    BENCH_RUN_SHAPE("softmax_s8_classifier",
              "rows=" STR(SOFTMAX_CLASSIFIER_NUM_ROWS) " cols=" STR(SOFTMAX_CLASSIFIER_ROW_SIZE),
              { (void)0; },
              { riscv_softmax_s8(input_data, num_rows, row_size, mult, shift, diff_min, output); },
              { (void)0; });
}

int main(void)
{
    printf("CMSIS-NN Benchmark: softmax_s8\n");
#if defined(RISCV_MATH_DSP)
    printf("DSP: enabled\n");
#else
    printf("DSP: disabled\n");
#endif
    bench_softmax_s8_basic();
    bench_softmax_s8_classifier();
    return 0;
}
