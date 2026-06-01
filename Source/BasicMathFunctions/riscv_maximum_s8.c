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
 * Project:      xtsis nn library
 * Title:        riscv_maximum_s8
 * Description:  Minimum and Maximum
 *
 * $Date:        30 April 2026
 * $Revision:    V.1.2.0
 *
 * Target :  RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"

/**
 *  @ingroup Public
 */

/**
 * @addtogroup minimumMaximum
 * @{
 */

static riscv_xtsis_nn_status
riscv_max_no_broadcast_s8(const int8_t *input_1, const int8_t *input_2, int8_t *output, int32_t flat_size)
{
#if defined(RISCV_MATH_DSP)
    int32_t cnt = flat_size >> 2;
    while (cnt > 0)
    {
        uint32_t a = riscv_nn_read_s8x4(input_1);
        uint32_t b = riscv_nn_read_s8x4(input_2);
        riscv_nn_write_s8x4_ia(&output, SMAX8(a, b));
        input_1 += 4;
        input_2 += 4;
        cnt--;
    }
    flat_size &= 3;
#endif
    while (flat_size > 0)
    {
        int8_t in1 = *input_1++;
        int8_t in2 = *input_2++;
        *output++ = in1 >= in2 ? in1 : in2;
        --flat_size;
    }

    return RISCV_XTSIS_NN_SUCCESS;
}

static riscv_xtsis_nn_status
riscv_max_scalar_s8(const int8_t *input_1, const int8_t *input_2, int8_t *output, int32_t flat_size)
{
    int8_t in1 = *input_1;
#if defined(RISCV_MATH_DSP)
    uint32_t scalar_packed = (uint8_t)in1;
    scalar_packed |= scalar_packed << 8;
    scalar_packed |= scalar_packed << 16;
    int32_t cnt = flat_size >> 2;
    while (cnt > 0)
    {
        uint32_t a = riscv_nn_read_s8x4(input_2);
        riscv_nn_write_s8x4_ia(&output, SMAX8(a, scalar_packed));
        input_2 += 4;
        cnt--;
    }
    flat_size &= 3;
#endif
    while (flat_size > 0)
    {
        int8_t in2 = *input_2++;
        *output++ = in1 >= in2 ? in1 : in2;
        --flat_size;
    }
    return RISCV_XTSIS_NN_SUCCESS;
}

/*
 * s8 maximum
 *
 * Refer header file for details.
 *
 */
riscv_xtsis_nn_status riscv_maximum_s8(const xtsis_nn_context *ctx,
                                   const int8_t *input_1_data,
                                   const xtsis_nn_dims *input_1_dims,
                                   const int8_t *input_2_data,
                                   const xtsis_nn_dims *input_2_dims,
                                   int8_t *output_data,
                                   const xtsis_nn_dims *output_dims)
{
    (void)ctx;
    const int32_t output_batch = output_dims->n;
    const int32_t output_height = output_dims->h;
    const int32_t output_width = output_dims->w;

    const int32_t input_1_batch = input_1_dims->n;
    const int32_t input_1_height = input_1_dims->h;
    const int32_t input_1_width = input_1_dims->w;
    const int32_t input_1_channels = input_1_dims->c;

    const int32_t input_2_batch = input_2_dims->n;
    const int32_t input_2_height = input_2_dims->h;
    const int32_t input_2_width = input_2_dims->w;
    const int32_t input_2_channels = input_2_dims->c;

    int32_t flat_size_1 = input_1_batch * input_1_height * input_1_width * input_1_channels;
    int32_t flat_size_2 = input_2_batch * input_2_height * input_2_width * input_2_channels;

    if (riscv_check_broadcast_required(input_1_dims, input_2_dims))
    {
        if (flat_size_1 == 1)
        {
            // riscv_max_scalar expects the tensor with the scalar value to be provided first
            riscv_max_scalar_s8(input_1_data, input_2_data, output_data, flat_size_2);
        }
        else if (flat_size_2 == 1)
        {
            // riscv_max_scalar expects the tensor with the scalar value to be provided first
            riscv_max_scalar_s8(input_2_data, input_1_data, output_data, flat_size_1);
        }
        else
        {
            int32_t width_1_diff = input_1_width >= input_2_width ? 0 : input_1_channels;
            int32_t width_2_diff = input_2_width >= input_1_width ? 0 : input_2_channels;

            int32_t height_1_diff =
                input_1_height >= input_2_height ? width_1_diff : -input_1_width * (input_1_channels - width_1_diff);
            int32_t height_2_diff =
                input_2_height >= input_1_height ? width_2_diff : -input_2_width * (input_2_channels - width_2_diff);

            int32_t batch_1_diff =
                input_1_batch >= input_2_batch ? input_1_channels * input_1_width * input_1_height : 0;
            int32_t batch_2_diff =
                input_2_batch >= input_1_batch ? input_2_channels * input_2_width * input_2_height : 0;

            for (int32_t i_out_batch = 0; i_out_batch < output_batch; i_out_batch++)
            {
                const int8_t *input_1_ptr = input_1_data;
                const int8_t *input_2_ptr = input_2_data;
                flat_size_1 = input_1_height * input_1_width * input_1_channels;
                flat_size_2 = input_2_height * input_2_width * input_2_channels;
                if (input_1_height == input_2_height && input_1_width == input_2_width &&
                    input_1_channels == input_2_channels)
                {
                    riscv_max_no_broadcast_s8(input_1_ptr, input_2_ptr, output_data, flat_size_1);
                    output_data += flat_size_1;
                }
                else if (flat_size_1 == 1)
                {
                    // riscv_max_scalar expects the tensor with the scalar value to be provided first
                    riscv_max_scalar_s8(input_1_ptr, input_2_ptr, output_data, flat_size_2);
                    output_data += flat_size_2;
                }
                else if (flat_size_2 == 1)
                {
                    // riscv_max_scalar expects the tensor with the scalar value to be provided first
                    riscv_max_scalar_s8(input_2_ptr, input_1_ptr, output_data, flat_size_1);
                    output_data += flat_size_1;
                }
                else
                {
                    flat_size_1 = input_1_width * input_1_channels;
                    flat_size_2 = input_2_width * input_2_channels;
                    for (int32_t i_out_height = 0; i_out_height < output_height; i_out_height++)
                    {
                        if (input_1_width == input_2_width && input_1_channels == input_2_channels)
                        {
                            riscv_max_no_broadcast_s8(input_1_ptr, input_2_ptr, output_data, flat_size_1);
                            output_data += flat_size_1;
                            input_1_ptr += flat_size_1;
                            input_2_ptr += flat_size_1;
                        }
                        else if (flat_size_1 == 1)
                        {
                            // riscv_max_scalar expects the tensor with the scalar value to be provided first
                            riscv_max_scalar_s8(input_1_ptr, input_2_ptr, output_data, flat_size_2);
                            output_data += flat_size_2;
                            ++input_1_ptr;
                            input_2_ptr += flat_size_2;
                        }
                        else if (flat_size_2 == 1)
                        {
                            // riscv_max_scalar expects the tensor with the scalar value to be provided first
                            riscv_max_scalar_s8(input_2_ptr, input_1_ptr, output_data, flat_size_1);
                            output_data += flat_size_1;
                            ++input_2_ptr;
                            input_1_ptr += flat_size_1;
                        }
                        else
                        {
                            for (int32_t i_out_width = 0; i_out_width < output_width; i_out_width++)
                            {
                                if (input_1_channels == input_2_channels)
                                {
                                    riscv_max_no_broadcast_s8(input_1_ptr, input_2_ptr, output_data, input_1_channels);
                                    output_data += input_1_channels;
                                    input_1_ptr += input_1_channels;
                                    input_2_ptr += input_1_channels;
                                }
                                else if (input_1_channels == 1)
                                {
                                    // riscv_max_scalar expects the tensor with the scalar value to be provided first
                                    riscv_max_scalar_s8(input_1_ptr, input_2_ptr, output_data, input_2_channels);
                                    output_data += input_2_channels;
                                    input_1_ptr++;
                                    input_2_ptr += input_2_channels;
                                }
                                else if (input_2_channels == 1)
                                {
                                    // riscv_max_scalar expects the tensor with the scalar value to be provided first
                                    riscv_max_scalar_s8(input_2_ptr, input_1_ptr, output_data, input_1_channels);
                                    output_data += input_1_channels;
                                    input_1_ptr += input_1_channels;
                                    input_2_ptr++;
                                }
                                input_1_ptr -= width_1_diff;
                                input_2_ptr -= width_2_diff;
                            }
                        }
                        input_1_ptr += height_1_diff;
                        input_2_ptr += height_2_diff;
                    }
                }
                input_1_data += batch_1_diff;
                input_2_data += batch_2_diff;
            }
        }
    }
    else
    {
        riscv_max_no_broadcast_s8(input_1_data, input_2_data, output_data, flat_size_1);
    }

    return (RISCV_XTSIS_NN_SUCCESS);
}

/**
 * @} end of Doxygen group
 */
