/*
 * SPDX-FileCopyrightText: Copyright 2010-2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        riscv_avgpool_s8.c
 * Description:  Pooling function implementations
 *
 * $Date:        01 April 2026
 * $Revision:    V.3.4.0
 *
 * Target :  RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"

#if defined(RISCV_MATH_DSP)
/* Scale int16 channel sums to int8 output with round-half-away-from-zero division. */
static void scale_s16_to_s8_and_clamp(const int16_t *buffer,
                                      int8_t *target,
                                      int32_t length,
                                      const int32_t count,
                                      const int act_min,
                                      const int act_max)
{
    const int half_count = count / 2;

    for (int i = 0; i < length; i++)
    {
        int32_t sum = buffer[i];
        sum = sum > 0 ? (sum + half_count) : (sum - half_count);
        sum = sum / count;
        sum = MAX(sum, act_min);
        sum = MIN(sum, act_max);

        target[i] = (int8_t)sum;
    }
}
#endif

/**
 *  @ingroup Public
 */

/**
 * @addtogroup Pooling
 * @{
 */

/*
 * s8 average pooling function
 *
 * Refer to header file for details.
 *
 */

riscv_xtsis_nn_status riscv_avgpool_s8(const xtsis_nn_context *ctx,
                                   const xtsis_nn_pool_params *pool_params,
                                   const xtsis_nn_dims *input_dims,
                                   const int8_t *src,
                                   const xtsis_nn_dims *filter_dims,
                                   const xtsis_nn_dims *output_dims,
                                   int8_t *dst)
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
    int32_t batch_cnt = input_dims->n;

    if (batch_cnt < 1)
    {
        return RISCV_XTSIS_NN_ARG_ERROR;
    }

    if (ctx->buf == NULL && riscv_avgpool_s8_get_buffer_size(output_dims->w, input_dims->c))
    {
        return RISCV_XTSIS_NN_ARG_ERROR;
    }

    #if defined(RISCV_MATH_DSP)
    /* Path A: ch_src >= 4 — true SIMD path with int16 channel buffer.
     * Per inner iter: 1 lw + sunpkd810/832 (no ROR) + 2 add16 = 4 channels accumulated.
     * Safe when kernel sums fit in int16: kernel_x * kernel_y * 127 <= 32767. */
    if (ch_src >= 4 && (kernel_x * kernel_y) <= 256)
    {
        const int32_t batch_size = input_x * input_y * ch_src;
        int16_t *buffer = (int16_t *)ctx->buf;

        while (batch_cnt)
        {
            for (int i_y = 0, idx_y = -pad_y; i_y < output_y; idx_y += stride_y, i_y++)
            {
                for (int i_x = 0, idx_x = -pad_x; i_x < output_x; idx_x += stride_x, i_x++)
                {
                    /* Condition for kernel start dimension:
                       (base_idx_<x,y> + kernel_<x,y>_start) >= 0 */
                    const int32_t kernel_y_start = MAX(0, -idx_y);
                    const int32_t kernel_x_start = MAX(0, -idx_x);

                    /* Condition for kernel end dimension:
                       (base_idx_<x,y> + kernel_<x,y>_end) < dim_src_<width,height> */
                    const int32_t kernel_y_end = MIN(kernel_y, input_y - idx_y);
                    const int32_t kernel_x_end = MIN(kernel_x, input_x - idx_x);

                    int count = 0;

                    for (int k_y = kernel_y_start; k_y < kernel_y_end; k_y++)
                    {
                        for (int k_x = kernel_x_start; k_x < kernel_x_end; k_x++)
                        {
                            const int8_t *start = src + ch_src * (k_x + idx_x + (k_y + idx_y) * input_x);
                            int32_t i = 0;

                            if (count == 0)
                            {
                                for (; i + 4 <= ch_src; i += 4)
                                {
                                    int32_t v = riscv_nn_read_s8x4(start + i);
                                    *(int32_t *)(buffer + i)     = SUNPKD810((uint32_t)v);
                                    *(int32_t *)(buffer + i + 2) = SUNPKD832((uint32_t)v);
                                }
                                for (; i < ch_src; i++)
                                {
                                    buffer[i] = (int16_t)start[i];
                                }
                            }
                            else
                            {
                                for (; i + 4 <= ch_src; i += 4)
                                {
                                    int32_t v = riscv_nn_read_s8x4(start + i);
                                    int32_t v01 = SUNPKD810((uint32_t)v);
                                    int32_t v23 = SUNPKD832((uint32_t)v);
                                    int32_t b01 = *(int32_t *)(buffer + i);
                                    int32_t b23 = *(int32_t *)(buffer + i + 2);
                                    *(int32_t *)(buffer + i)     = SADD16(b01, v01);
                                    *(int32_t *)(buffer + i + 2) = SADD16(b23, v23);
                                }
                                for (; i < ch_src; i++)
                                {
                                    buffer[i] = (int16_t)(buffer[i] + start[i]);
                                }
                            }
                            count++;
                        }
                    }

                    // Prevent static code issue DIVIDE_BY_ZERO.
                    if (count == 0)
                    {
                        return RISCV_XTSIS_NN_ARG_ERROR;
                    }

                    scale_s16_to_s8_and_clamp(buffer, dst, ch_src, count, act_min, act_max);
                    dst += ch_src;
                }
            }
            src += batch_size;

            batch_cnt--;
        }
    }
    else
    #endif
    {
        /* Path B (DSP fallback for ch_src < 4 or huge kernel; non-DSP reference):
         * kernel-outermost with register accumulators for ch_src in {1, 2, 3}.
         * Explicit dispatch lets the compiler eliminate the `* ch_src` multiply
         * in the inner loop and keep accumulators in registers.
         * For ch_src >= 4 (only reachable in non-DSP build or huge kernel):
         * channel-outermost scalar with pointer-based inner loop. */
        const int32_t batch_input = input_x * input_y * ch_src;

        while (batch_cnt)
        {
            for (int i_y = 0, idx_y = -pad_y; i_y < output_y; idx_y += stride_y, i_y++)
            {
                for (int i_x = 0, idx_x = -pad_x; i_x < output_x; idx_x += stride_x, i_x++)
                {
                    const int32_t ky_start = MAX(0, -idx_y);
                    const int32_t kx_start = MAX(0, -idx_x);
                    const int32_t ky_end = MIN(kernel_y, input_y - idx_y);
                    const int32_t kx_end = MIN(kernel_x, input_x - idx_x);
                    const int32_t kx_count = kx_end - kx_start;
                    const int32_t ky_count = ky_end - ky_start;
                    const int32_t count = ky_count * kx_count;

                    // Prevent static code issue DIVIDE_BY_ZERO.
                    if (count == 0)
                    {
                        return RISCV_XTSIS_NN_ARG_ERROR;
                    }

                    const int8_t *row = src + ch_src * ((ky_start + idx_y) * input_x + (kx_start + idx_x));
                    const int32_t row_stride = ch_src * input_x;
                    const int32_t half_count = count / 2;

                    if (ch_src == 1)
                    {
                        int32_t a0 = 0;
                        for (int ky = 0; ky < ky_count; ky++)
                        {
                            for (int kx = 0; kx < kx_count; kx++)
                            {
                                a0 += row[kx];
                            }
                            row += row_stride;
                        }
                        a0 = a0 > 0 ? (a0 + half_count) / count : (a0 - half_count) / count;
                        a0 = MAX(a0, act_min); a0 = MIN(a0, act_max);
                        *dst++ = (int8_t)a0;
                    }
                    else if (ch_src == 2)
                    {
                        int32_t a0 = 0, a1 = 0;
                        for (int ky = 0; ky < ky_count; ky++)
                        {
                            const int8_t *p = row;
                            for (int kx = 0; kx < kx_count; kx++)
                            {
                                a0 += p[0]; a1 += p[1];
                                p += 2;
                            }
                            row += row_stride;
                        }
                        a0 = a0 > 0 ? (a0 + half_count) / count : (a0 - half_count) / count;
                        a0 = MAX(a0, act_min); a0 = MIN(a0, act_max);
                        *dst++ = (int8_t)a0;
                        a1 = a1 > 0 ? (a1 + half_count) / count : (a1 - half_count) / count;
                        a1 = MAX(a1, act_min); a1 = MIN(a1, act_max);
                        *dst++ = (int8_t)a1;
                    }
                    else if (ch_src == 3)
                    {
                        int32_t a0 = 0, a1 = 0, a2 = 0;
                        for (int ky = 0; ky < ky_count; ky++)
                        {
                            const int8_t *p = row;
                            for (int kx = 0; kx < kx_count; kx++)
                            {
                                a0 += p[0]; a1 += p[1]; a2 += p[2];
                                p += 3;
                            }
                            row += row_stride;
                        }
                        a0 = a0 > 0 ? (a0 + half_count) / count : (a0 - half_count) / count;
                        a0 = MAX(a0, act_min); a0 = MIN(a0, act_max);
                        *dst++ = (int8_t)a0;
                        a1 = a1 > 0 ? (a1 + half_count) / count : (a1 - half_count) / count;
                        a1 = MAX(a1, act_min); a1 = MIN(a1, act_max);
                        *dst++ = (int8_t)a1;
                        a2 = a2 > 0 ? (a2 + half_count) / count : (a2 - half_count) / count;
                        a2 = MAX(a2, act_min); a2 = MIN(a2, act_max);
                        *dst++ = (int8_t)a2;
                    }
                    else
                    {
                        /* Generic for ch_src >= 4 (non-DSP build, or DSP huge-kernel fallback) */
                        for (int ch = 0; ch < ch_src; ch++)
                        {
                            int32_t sum = 0;
                            const int8_t *p = row + ch;
                            for (int ky = 0; ky < ky_count; ky++)
                            {
                                const int8_t *q = p;
                                for (int kx = 0; kx < kx_count; kx++)
                                {
                                    sum += *q;
                                    q += ch_src;
                                }
                                p += row_stride;
                            }
                            sum = sum > 0 ? (sum + half_count) / count : (sum - half_count) / count;
                            sum = MAX(sum, act_min); sum = MIN(sum, act_max);
                            *dst++ = (int8_t)sum;
                        }
                    }
                }
            }
            src += batch_input;

            batch_cnt--;
        }
    }
    return RISCV_XTSIS_NN_SUCCESS;
}


/**
 * @} end of Pooling group
 */
