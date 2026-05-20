/*
 * SPDX-FileCopyrightText: Copyright 2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

/* ----------------------------------------------------------------------
 * Project:      Embedded Neural Network Library
 * Title:        riscv_elementwise_mul_s16_batch_offset
 * Description:  Element wise multiplication
 *
 * $Date:        26 March 2026
 * $Revision:    V.1.1.0
 *
 * Target :  RISC-V Architecture
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"

/**
 *  @ingroup Public
 */

/**
 * @addtogroup groupElementwise
 * @{
 */

/**
 * @brief s16 element wise multiplication of batches of two vectors
 *
 * @note   Refer header file for details.
 *
 */
riscv_ennl_status riscv_elementwise_mul_s16_batch_offset(const int16_t *input_1_vect,
                                                         const int16_t *input_2_vect,
                                                         int16_t *output,
                                                         const int32_t out_offset,
                                                         const int32_t out_mult,
                                                         const int32_t out_shift,
                                                         const int32_t block_size,
                                                         const int32_t batch_size,
                                                         const int32_t batch_offset)
{

    int32_t loop_count;

    for (int i = 0; i < batch_size; i++)
    {

        int32_t input_1;
        int32_t input_2;
        int32_t mul_res;
        int32_t two_halfword_1, two_halfword_2;
        int16_t mul_1, mul_2;
        loop_count = block_size / 2;

        while (loop_count > 0)
        {
            two_halfword_1 = riscv_nn_read_q15x2_ia(&input_1_vect);
            two_halfword_2 = riscv_nn_read_q15x2_ia(&input_2_vect);

    #if defined(RISCV_MATH_DSP)
            mul_res = SMULBB(two_halfword_1, two_halfword_2);
    #else
            input_1 = (int16_t)(two_halfword_1 & 0xFFFF);
            input_2 = (int16_t)(two_halfword_2 & 0xFFFF);
            mul_res = input_1 * input_2;
    #endif
            mul_res = riscv_nn_requantize(mul_res, out_mult, out_shift) + out_offset;
            mul_res = MAX(mul_res, NN_Q15_MIN);
            mul_res = MIN(mul_res, NN_Q15_MAX);
            mul_1 = (int16_t)mul_res;

    #if defined(RISCV_MATH_DSP)
            mul_res = SMULTT(two_halfword_1, two_halfword_2);
    #else
            input_1 = (int16_t)(two_halfword_1 >> 16);
            input_2 = (int16_t)(two_halfword_2 >> 16);
            mul_res = input_1 * input_2;
    #endif
            mul_res = riscv_nn_requantize(mul_res, out_mult, out_shift) + out_offset;
            mul_res = MAX(mul_res, NN_Q15_MIN);
            mul_res = MIN(mul_res, NN_Q15_MAX);
            mul_2 = (int16_t)mul_res;

            riscv_nn_write_q15x2_ia(&output, PACK_Q15x2_32x1(mul_1, mul_2));

            loop_count--;
        }

        if (block_size & 0x1)
        {
            /* C = A * B */

            input_1 = *input_1_vect++;
            input_2 = *input_2_vect++;

            mul_res = input_1 * input_2;
            mul_res = riscv_nn_requantize(mul_res, out_mult, out_shift) + out_offset;

            mul_res = MAX(mul_res, NN_Q15_MIN);
            mul_res = MIN(mul_res, NN_Q15_MAX);

            *output++ = (int16_t)mul_res;
        }

        output += (batch_offset - 1) * block_size;
    }
    return RISCV_ENNL_SUCCESS;
}

/**
 * @} end of Doxygen group
 */
