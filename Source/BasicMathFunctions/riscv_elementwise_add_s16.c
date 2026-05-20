/*
 * SPDX-FileCopyrightText: Copyright 2022 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        riscv_elementwise_add_s16
 * Description:  Elementwise add
 *
 * $Date:        26 March 2026
 * $Revision:    V.2.3.0
 *
 * Target Processor:  RISC-V Architecture
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"

#if defined(RISCV_MATH_DSP)
__STATIC_FORCEINLINE int32_t riscv_nn_clamp_and_pack_s16x2(const int32_t value_0,
                                                           const int32_t value_1,
                                                           const int32_t activation_min_packed,
                                                           const int32_t activation_max_packed)
{
    int32_t packed_value = PACK_Q15x2_32x1((int16_t)MAX(MIN(value_0, NN_Q15_MAX), NN_Q15_MIN),
                                           (int16_t)MAX(MIN(value_1, NN_Q15_MAX), NN_Q15_MIN));

    packed_value = (int32_t)SMAX16((uint32_t)packed_value, (uint32_t)activation_min_packed);
    packed_value = (int32_t)SMIN16((uint32_t)packed_value, (uint32_t)activation_max_packed);

    return packed_value;
}
#endif

/**
 *  @ingroup Public
 */

/**
 * @addtogroup groupElementwise
 * @{
 */

/*
 * s16 elementwise add
 *
 * Refer header file for details.
 *
 */

/* Note: __SHIFT is expected to be <=0 */

riscv_ennl_status riscv_elementwise_add_s16(const int16_t *input_1_vect,
                                            const int16_t *input_2_vect,
                                            const int32_t input_1_offset,
                                            const int32_t input_1_mult,
                                            const int32_t input_1_shift,
                                            const int32_t input_2_offset,
                                            const int32_t input_2_mult,
                                            const int32_t input_2_shift,
                                            const int32_t left_shift,
                                            int16_t *output,
                                            const int32_t out_offset,
                                            const int32_t out_mult,
                                            const int32_t out_shift,
                                            const int32_t out_activation_min,
                                            const int32_t out_activation_max,
                                            const int32_t block_size)
{
    (void)input_1_offset;
    (void)input_2_offset;
    (void)out_offset;

    int32_t input_1;
    int32_t input_2;
    int32_t sum;
#if defined(RISCV_MATH_DSP)
    const int32_t activation_min_packed =
        PACK_Q15x2_32x1((int16_t)out_activation_min, (int16_t)out_activation_min);
    const int32_t activation_max_packed =
        PACK_Q15x2_32x1((int16_t)out_activation_max, (int16_t)out_activation_max);
    int32_t sum_1;
    int32_t sum_2;
    int32_t two_halfword_1, two_halfword_2;

    int32_t loop_count = block_size >> 1;
    while (loop_count > 0)
    {
        two_halfword_1 = riscv_nn_read_q15x2_ia(&input_1_vect);
        two_halfword_2 = riscv_nn_read_q15x2_ia(&input_2_vect);

        input_1 = (int16_t)(two_halfword_1 & 0xFFFF) << left_shift;
        input_1 = riscv_nn_requantize(input_1, input_1_mult, input_1_shift);
        input_2 = (int16_t)(two_halfword_2 & 0xFFFF) << left_shift;
        input_2 = riscv_nn_requantize(input_2, input_2_mult, input_2_shift);
        sum_1 = input_1 + input_2;
        sum_1 = riscv_nn_requantize(sum_1, out_mult, out_shift);

        input_1 = (int16_t)(two_halfword_1 >> 16) << left_shift;
        input_1 = riscv_nn_requantize(input_1, input_1_mult, input_1_shift);
        input_2 = (int16_t)(two_halfword_2 >> 16) << left_shift;
        input_2 = riscv_nn_requantize(input_2, input_2_mult, input_2_shift);
        sum_2 = input_1 + input_2;
        sum_2 = riscv_nn_requantize(sum_2, out_mult, out_shift);

        riscv_nn_write_q15x2_ia(
            &output, riscv_nn_clamp_and_pack_s16x2(sum_1, sum_2, activation_min_packed, activation_max_packed));

        loop_count--;
    }
    loop_count = block_size & 0x1;
#else
    int32_t two_halfword_1, two_halfword_2;
    int16_t sum_1, sum_2;
    int32_t loop_count = block_size / 2;
    while (loop_count > 0)
    {
        two_halfword_1 = riscv_nn_read_q15x2_ia(&input_1_vect);
        two_halfword_2 = riscv_nn_read_q15x2_ia(&input_2_vect);

        input_1 = (int16_t)(two_halfword_1 & 0xFFFF) << left_shift;
        input_1 = riscv_nn_requantize(input_1, input_1_mult, input_1_shift);
        input_2 = (int16_t)(two_halfword_2 & 0xFFFF) << left_shift;
        input_2 = riscv_nn_requantize(input_2, input_2_mult, input_2_shift);
        sum = input_1 + input_2;
        sum = riscv_nn_requantize(sum, out_mult, out_shift);
        sum = MAX(sum, out_activation_min);
        sum = MIN(sum, out_activation_max);
        sum_1 = (int16_t)sum;

        input_1 = (int16_t)(two_halfword_1 >> 16) << left_shift;
        input_1 = riscv_nn_requantize(input_1, input_1_mult, input_1_shift);
        input_2 = (int16_t)(two_halfword_2 >> 16) << left_shift;
        input_2 = riscv_nn_requantize(input_2, input_2_mult, input_2_shift);
        sum = input_1 + input_2;
        sum = riscv_nn_requantize(sum, out_mult, out_shift);
        sum = MAX(sum, out_activation_min);
        sum = MIN(sum, out_activation_max);
        sum_2 = (int16_t)sum;

        riscv_nn_write_q15x2_ia(&output, PACK_Q15x2_32x1(sum_1, sum_2));

        loop_count--;
    }
    loop_count = block_size & 0x1;
#endif

    while (loop_count > 0)
    {
        /* C = A + B */
        input_1 = *input_1_vect++ << left_shift;
        input_2 = *input_2_vect++ << left_shift;

        input_1 = riscv_nn_requantize(input_1, input_1_mult, input_1_shift);
        input_2 = riscv_nn_requantize(input_2, input_2_mult, input_2_shift);

        sum = input_1 + input_2;
        sum = riscv_nn_requantize(sum, out_mult, out_shift);

        sum = MAX(sum, out_activation_min);
        sum = MIN(sum, out_activation_max);

        *output++ = (int16_t)sum;

        /* Decrement loop counter */
        loop_count--;
    }
    return (RISCV_ENNL_SUCCESS);
}

/**
 * @} end of Doxygen group
 */
