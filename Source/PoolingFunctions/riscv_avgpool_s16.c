/*
 * SPDX-FileCopyrightText: Copyright 2022-2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Project:      CMSIS NN Library
 * Title:        riscv_avgpool_s16.c
 * Description:  Pooling function implementations
 *
 * $Date:        30 April 2026
 * $Revision:    V.2.7.0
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
 * @addtogroup Pooling
 * @{
 */

/*
 * s16 average pooling function
 *
 * Refer to header file for details.
 *
 */
riscv_cmsis_nn_status riscv_avgpool_s16(const cmsis_nn_context *ctx,
                                    const cmsis_nn_pool_params *pool_params,
                                    const cmsis_nn_dims *input_dims,
                                    const int16_t *src,
                                    const cmsis_nn_dims *filter_dims,
                                    const cmsis_nn_dims *output_dims,
                                    int16_t *dst)
{
    const int32_t input_y = input_dims->h;
    const int32_t input_x = input_dims->w;
    const int32_t output_y = output_dims->h;
    const int32_t output_x = output_dims->w;
    const int32_t stride_y = pool_params->stride.h;
    const int32_t stride_x = pool_params->stride.w;
    const int32_t kernel_y = filter_dims->h;
    const int32_t kernel_x = filter_dims->w;
    const int32_t pad_y = pool_params->padding.h;
    const int32_t pad_x = pool_params->padding.w;
    const int32_t act_min = pool_params->activation.min;
    const int32_t act_max = pool_params->activation.max;
    const int32_t ch_src = input_dims->c;
    const int32_t batch_input = input_x * input_y * ch_src;
    int32_t batch_cnt = input_dims->n;

    if (batch_cnt < 1)
    {
        return RISCV_CMSIS_NN_ARG_ERROR;
    }

#if defined(RISCV_MATH_DSP)
    (void)ctx;
    const uint32_t ones = 0x00010001u;

    while (batch_cnt)
    {
        for (int i_y = 0, idx_y = -pad_y; i_y < output_y; idx_y += stride_y, i_y++)
        {
            for (int i_x = 0, idx_x = -pad_x; i_x < output_x; idx_x += stride_x, i_x++)
            {
                const int32_t kernel_y_start = MAX(0, -idx_y);
                const int32_t kernel_x_start = MAX(0, -idx_x);
                const int32_t kernel_y_end = MIN(kernel_y, input_y - idx_y);
                const int32_t kernel_x_end = MIN(kernel_x, input_x - idx_x);
                const int32_t ky_count = kernel_y_end - kernel_y_start;
                const int32_t kx_count = kernel_x_end - kernel_x_start;
                const int32_t count = ky_count * kx_count;

                if (count == 0)
                {
                    return RISCV_CMSIS_NN_ARG_ERROR;
                }

                const int32_t half_count = count / 2;
                const int16_t *base =
                    src + ch_src * ((kernel_y_start + idx_y) * input_x + (kernel_x_start + idx_x));
                const int32_t row_step = ch_src * input_x;

                int ch = 0;

                for (; ch + 3 < ch_src; ch += 4)
                {
                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    const int16_t *row = base + ch;

                    for (int k_y = 0; k_y < ky_count; k_y++)
                    {
                        const int16_t *p = row;
                        for (int k_x = 0; k_x < kx_count; k_x++)
                        {
                            int32_t p01 = riscv_nn_read_s16x2(p);
                            int32_t p23 = riscv_nn_read_s16x2(p + 2);
                            s0 = SMLABB((uint32_t)p01, ones, s0);
                            s1 = SMLATT((uint32_t)p01, ones, s1);
                            s2 = SMLABB((uint32_t)p23, ones, s2);
                            s3 = SMLATT((uint32_t)p23, ones, s3);
                            p += ch_src;
                        }
                        row += row_step;
                    }

                    s0 = s0 > 0 ? (s0 + half_count) / count : (s0 - half_count) / count;
                    s0 = MAX(s0, act_min);
                    s0 = MIN(s0, act_max);
                    dst[ch] = (int16_t)s0;

                    s1 = s1 > 0 ? (s1 + half_count) / count : (s1 - half_count) / count;
                    s1 = MAX(s1, act_min);
                    s1 = MIN(s1, act_max);
                    dst[ch + 1] = (int16_t)s1;

                    s2 = s2 > 0 ? (s2 + half_count) / count : (s2 - half_count) / count;
                    s2 = MAX(s2, act_min);
                    s2 = MIN(s2, act_max);
                    dst[ch + 2] = (int16_t)s2;

                    s3 = s3 > 0 ? (s3 + half_count) / count : (s3 - half_count) / count;
                    s3 = MAX(s3, act_min);
                    s3 = MIN(s3, act_max);
                    dst[ch + 3] = (int16_t)s3;
                }

                for (; ch + 1 < ch_src; ch += 2)
                {
                    int32_t s0 = 0, s1 = 0;
                    const int16_t *row = base + ch;

                    for (int k_y = 0; k_y < ky_count; k_y++)
                    {
                        const int16_t *p = row;
                        for (int k_x = 0; k_x < kx_count; k_x++)
                        {
                            int32_t p01 = riscv_nn_read_s16x2(p);
                            s0 = SMLABB((uint32_t)p01, ones, s0);
                            s1 = SMLATT((uint32_t)p01, ones, s1);
                            p += ch_src;
                        }
                        row += row_step;
                    }

                    s0 = s0 > 0 ? (s0 + half_count) / count : (s0 - half_count) / count;
                    s0 = MAX(s0, act_min);
                    s0 = MIN(s0, act_max);
                    dst[ch] = (int16_t)s0;

                    s1 = s1 > 0 ? (s1 + half_count) / count : (s1 - half_count) / count;
                    s1 = MAX(s1, act_min);
                    s1 = MIN(s1, act_max);
                    dst[ch + 1] = (int16_t)s1;
                }

                for (; ch < ch_src; ch++)
                {
                    int32_t sum = 0;
                    const int16_t *row = base + ch;

                    for (int k_y = 0; k_y < ky_count; k_y++)
                    {
                        const int16_t *p = row;
                        for (int k_x = 0; k_x < kx_count; k_x++)
                        {
                            sum += *p;
                            p += ch_src;
                        }
                        row += row_step;
                    }

                    sum = sum > 0 ? (sum + half_count) / count : (sum - half_count) / count;
                    sum = MAX(sum, act_min);
                    sum = MIN(sum, act_max);
                    dst[ch] = (int16_t)sum;
                }

                dst += ch_src;
            }
        }
        src += batch_input;
        batch_cnt--;
    }

#else
    /* Reference C code adapted from CMSIS-NN riscv_avgpool_s8.c.
     */
    const int32_t batch_output = output_x * output_y * ch_src;
    (void)ctx;

    while (batch_cnt)
    {
        for (int i_y = 0, base_idx_y = -pad_y; i_y < output_y; base_idx_y += stride_y, i_y++)
        {
            for (int i_x = 0, base_idx_x = -pad_x; i_x < output_x; base_idx_x += stride_x, i_x++)
            {
                /* Condition for kernel start dimension: (base_idx_<x,y> + kernel_<x,y>_start) >= 0 */
                const int32_t ker_y_start = MAX(0, -base_idx_y);
                const int32_t ker_x_start = MAX(0, -base_idx_x);

                /* Condition for kernel end dimension: (base_idx_<x,y> + kernel_<x,y>_end) < dim_src_<width,height> */
                const int32_t kernel_y_end = MIN(kernel_y, input_y - base_idx_y);
                const int32_t kernel_x_end = MIN(kernel_x, input_x - base_idx_x);

                for (int i_ch_in = 0; i_ch_in < ch_src; i_ch_in++)
                {
                    int sum = 0;
                    int count = 0;

                    for (int k_y = ker_y_start; k_y < kernel_y_end; k_y++)
                    {
                        for (int k_x = ker_x_start; k_x < kernel_x_end; k_x++)
                        {
                            sum += src[i_ch_in + ch_src * (k_x + base_idx_x + (k_y + base_idx_y) * input_x)];
                            count++;
                        }
                    }

                    // Prevent static code issue DIVIDE_BY_ZERO.
                    if (count == 0)
                    {
                        return RISCV_CMSIS_NN_ARG_ERROR;
                    }

                    sum = sum > 0 ? (sum + count / 2) / count : (sum - count / 2) / count;
                    sum = MAX(sum, act_min);
                    sum = MIN(sum, act_max);

                    dst[i_ch_in + ch_src * (i_x + i_y * output_x)] = sum;
                }
            }
        }
        src += batch_input;
        dst += batch_output;

        batch_cnt--;
    }
#endif

    return RISCV_CMSIS_NN_SUCCESS;
}

/**
 * @} end of Pooling group
 */
