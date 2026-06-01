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

#include <string.h>

#include "riscv_nnsupportfunctions.h"
#include "unity.h"

/* Reference implementation for verification */
static void reference_mat_mult_nt_t_s8_s32(const int8_t *lhs,
                                           const int8_t *rhs,
                                           int32_t *dst,
                                           const int32_t lhs_rows,
                                           const int32_t rhs_rows,
                                           const int32_t rhs_cols,
                                           const int32_t lhs_offset,
                                           const int32_t dst_idx_offset)
{
    const int32_t dst_idx_col_offset = dst_idx_offset * rhs_cols;

    for (int32_t lhs_row = 0; lhs_row < lhs_rows; lhs_row++)
    {
        for (int32_t rhs_col = 0; rhs_col < rhs_cols; rhs_col++)
        {
            int32_t sum = 0;
            for (int32_t k = 0; k < rhs_rows; k++)
            {
                sum += ((int32_t)lhs[lhs_row * rhs_rows + k] + lhs_offset) * (int32_t)rhs[rhs_col * rhs_rows + k];
            }
            dst[lhs_row * dst_idx_col_offset + rhs_col * dst_idx_offset] += sum;
        }
    }
}

void mat_mult_nt_t_s8_s32_basic_riscv(void)
{
    /* lhs: 2x4, rhs: 3x4 (transposed), dst: 2x3 */
    const int8_t lhs[] = {
        1, -2, 3, -4,
        5, -6, 7, -8,
    };
    const int8_t rhs[] = {
        2, -1, 3, -2,
        -3, 4, -5, 6,
        1, 1, 1, 1,
    };
    const int32_t lhs_rows = 2;
    const int32_t rhs_rows = 4;
    const int32_t rhs_cols = 3;
    const int32_t lhs_offset = 0;
    const int32_t dst_idx_offset = 1;

    int32_t expected[6] = {0};
    int32_t output[6] = {0};

    reference_mat_mult_nt_t_s8_s32(lhs, rhs, expected, lhs_rows, rhs_rows, rhs_cols, lhs_offset, dst_idx_offset);

    riscv_xtsis_nn_status result =
        riscv_nn_mat_mult_nt_t_s8_s32(lhs, rhs, output, lhs_rows, rhs_rows, rhs_cols, lhs_offset, dst_idx_offset);

    TEST_ASSERT_EQUAL(RISCV_XTSIS_NN_SUCCESS, result);
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, output, 6);
}

void mat_mult_nt_t_s8_s32_with_offset_riscv(void)
{
    /* lhs: 2x8, rhs: 2x8 (transposed), dst: 2x2, with lhs_offset */
    const int8_t lhs[] = {
        10, -20, 30, -40, 50, -60, 70, -80,
        -10, 20, -30, 40, -50, 60, -70, 80,
    };
    const int8_t rhs[] = {
        1, 2, 3, 4, 5, 6, 7, 8,
        -1, -2, -3, -4, -5, -6, -7, -8,
    };
    const int32_t lhs_rows = 2;
    const int32_t rhs_rows = 8;
    const int32_t rhs_cols = 2;
    const int32_t lhs_offset = 10;
    const int32_t dst_idx_offset = 1;

    int32_t expected[4] = {0};
    int32_t output[4] = {0};

    reference_mat_mult_nt_t_s8_s32(lhs, rhs, expected, lhs_rows, rhs_rows, rhs_cols, lhs_offset, dst_idx_offset);

    riscv_xtsis_nn_status result =
        riscv_nn_mat_mult_nt_t_s8_s32(lhs, rhs, output, lhs_rows, rhs_rows, rhs_cols, lhs_offset, dst_idx_offset);

    TEST_ASSERT_EQUAL(RISCV_XTSIS_NN_SUCCESS, result);
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, output, 4);
}

void mat_mult_nt_t_s8_s32_odd_rows_riscv(void)
{
    /* lhs: 3x5, rhs: 2x5 (transposed), dst: 3x2, odd dimensions to test tail handling */
    const int8_t lhs[] = {
        1, 2, 3, 4, 5,
        -1, -2, -3, -4, -5,
        10, 20, 30, 40, 50,
    };
    const int8_t rhs[] = {
        5, 4, 3, 2, 1,
        -5, -4, -3, -2, -1,
    };
    const int32_t lhs_rows = 3;
    const int32_t rhs_rows = 5;
    const int32_t rhs_cols = 2;
    const int32_t lhs_offset = 5;
    const int32_t dst_idx_offset = 1;

    int32_t expected[6] = {0};
    int32_t output[6] = {0};

    reference_mat_mult_nt_t_s8_s32(lhs, rhs, expected, lhs_rows, rhs_rows, rhs_cols, lhs_offset, dst_idx_offset);

    riscv_xtsis_nn_status result =
        riscv_nn_mat_mult_nt_t_s8_s32(lhs, rhs, output, lhs_rows, rhs_rows, rhs_cols, lhs_offset, dst_idx_offset);

    TEST_ASSERT_EQUAL(RISCV_XTSIS_NN_SUCCESS, result);
    TEST_ASSERT_EQUAL_INT32_ARRAY(expected, output, 6);
}
