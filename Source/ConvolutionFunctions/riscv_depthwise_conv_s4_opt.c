/*
 * SPDX-FileCopyrightText: Copyright 2023-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        riscv_depthwise_conv_s4_opt.c
 * Description:  Optimized s4 depthwise separable convolution function for
 *               channel multiplier of 1.
 *
 * $Date:        23 April 2026
 * $Revision:    V.1.3.0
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
 * @addtogroup NNConv
 * @{
 */

/*
 * Optimized s4 depthwise convolution function with constraint that in_channel equals out_channel
 *
 *  Refer prototype header file for details.
 *
 */

riscv_xtsis_nn_status riscv_depthwise_conv_s4_opt(const xtsis_nn_context *ctx,
                                              const xtsis_nn_dw_conv_params *dw_conv_params,
                                              const xtsis_nn_per_channel_quant_params *quant_params,
                                              const xtsis_nn_dims *input_dims,
                                              const int8_t *input,
                                              const xtsis_nn_dims *filter_dims,
                                              const int8_t *kernel,
                                              const xtsis_nn_dims *bias_dims,
                                              const int32_t *bias,
                                              const xtsis_nn_dims *output_dims,
                                              int8_t *output)
{
    (void)bias_dims;

    const int32_t input_ch = input_dims->c;
    const int32_t output_ch = output_dims->c;

    /* Check depth multiplier is 1 */
    if (input_ch != output_ch)
    {
        return RISCV_XTSIS_NN_ARG_ERROR;
    }

    if (ctx->buf == NULL)
    {
        return RISCV_XTSIS_NN_ARG_ERROR;
    }

    const int32_t input_x = input_dims->w;
    const int32_t input_y = input_dims->h;
    const int32_t kernel_x = filter_dims->w;
    const int32_t kernel_y = filter_dims->h;
    const int32_t pad_x = dw_conv_params->padding.w;
    const int32_t pad_y = dw_conv_params->padding.h;
    const int32_t stride_x = dw_conv_params->stride.w;
    const int32_t stride_y = dw_conv_params->stride.h;
    const int32_t *output_shift = quant_params->shift;
    const int32_t *output_mult = quant_params->multiplier;
    const int32_t output_x = output_dims->w;
    const int32_t output_y = output_dims->h;
    const int32_t output_offset = dw_conv_params->output_offset;
    const int32_t input_offset = dw_conv_params->input_offset;
    const int32_t output_activation_min = dw_conv_params->activation.min;
    const int32_t output_activation_max = dw_conv_params->activation.max;
    const uint16_t num_cols = kernel_x * kernel_y;
    const int32_t *const bias_start_pos = bias;
    const int32_t *const out_mult_start_pos = output_mult;
    const int32_t *const out_shift_start_pos = output_shift;

#if defined(RISCV_MATH_DSP)
    /* ================================================================
     * Round 9 SMAQA path -- channel-major layout, no runtime transpose.
     *
     * ctx->buf layout (from riscv_depthwise_conv_s4_opt_get_buffer_size):
     *   col_cm     : num_cols * output_ch                  bytes (int8, channel-major im2col)
     *   kernel_cm  : ((num_cols * output_ch) + 3) & ~3     bytes (int8, channel-major pre-expanded,
     *                                                             rounded up for weight_sum alignment)
     *   weight_sum : output_ch * 4                         bytes (int32 per-channel kernel sum)
     *
     * Offset externalisation:
     *   result[c] = sum_r (input[r][c] * weight[r][c]) + input_offset * sum_r weight[r][c]
     * Padding positions fill (int8_t)(-input_offset) so that
     *   raw_val + input_offset = -input_offset + input_offset = 0.
     * ================================================================ */
    int8_t *const col_cm = (int8_t *)ctx->buf;
    int8_t *const kernel_cm = col_cm + (int32_t)num_cols * input_ch;
    /* Align weight_sum to 4 bytes so int32_t access is safe even when
     * num_cols * output_ch is odd (e.g. 1x1 kernel with 1 channel). */
    const int32_t cm_tail = (int32_t)num_cols * output_ch;
    const int32_t cm_tail_aligned = (cm_tail + 3) & ~3;
    int32_t *const weight_sum = (int32_t *)(kernel_cm + cm_tail_aligned);
    const int8_t pad_value = (int8_t)(-input_offset);

    /* --- Kernel pre-expand: packed s4 nibble stream -> channel-major int8. ---
     * The packed kernel is a contiguous nibble stream of num_cols * output_ch
     * weights in row-major order (row r, channel c -> linear nibble index
     * r*output_ch + c). Low nibble first within each byte.
     * Output: kernel_cm[c * num_cols + r] = sign-extended weight[r][c].
     * Also accumulates weight_sum[c] = sum_r weight[r][c]. */
    {
        for (int32_t c = 0; c < output_ch; c++)
        {
            weight_sum[c] = 0;
        }

        const int8_t *src = kernel;
        int8_t cur_byte = (num_cols * output_ch > 0) ? *src : 0;
        int get_low = 1;

        for (int32_t r = 0; r < num_cols; r++)
        {
            for (int32_t c = 0; c < output_ch; c++)
            {
                int8_t w;
                if (get_low)
                {
                    w = (int8_t)(cur_byte << 4) >> 4;
                    get_low = 0;
                }
                else
                {
                    w = cur_byte >> 4;
                    get_low = 1;
                    src++;
                    if (!(r == num_cols - 1 && c == output_ch - 1))
                    {
                        cur_byte = *src;
                    }
                }
                kernel_cm[c * num_cols + r] = w;
                weight_sum[c] += w;
            }
        }
    }

    /* --- Per output position: channel-major im2col + SMAQA reduction. --- */
    const int32_t col_loop_cnt = num_cols >> 2;
    const int32_t tail_cnt = num_cols & 0x3;

    for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
    {
        const int16_t base_idx_y = (i_out_y * stride_y) - pad_y;
        for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
        {
            const int16_t base_idx_x = (i_out_x * stride_x) - pad_x;
            const int ker_y_start = MAX(0, -base_idx_y);
            const int ker_y_end = MIN(kernel_y, input_y - base_idx_y);

            /* Channel-major im2col: col_cm[c * num_cols + r] = input at
             * kernel position r for channel c, or pad_value if OOB. */
            {
                int32_t r = 0;

                /* Top y-padding. */
                if (ker_y_start != 0)
                {
                    const int32_t pad_count = kernel_x * ker_y_start;
                    for (int32_t rr = 0; rr < pad_count; rr++, r++)
                    {
                        for (int32_t c = 0; c < input_ch; c++)
                        {
                            col_cm[c * num_cols + r] = pad_value;
                        }
                    }
                }

                /* Valid kernel rows. */
                for (int i_ker_y = ker_y_start; i_ker_y < ker_y_end; i_ker_y++)
                {
                    const int32_t idx_y = base_idx_y + i_ker_y;
                    const int8_t *const row_base = input + idx_y * input_x * input_ch;
                    for (int i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++, r++)
                    {
                        const int32_t idx_x = base_idx_x + i_ker_x;
                        if (idx_x < 0 || idx_x >= input_x)
                        {
                            for (int32_t c = 0; c < input_ch; c++)
                            {
                                col_cm[c * num_cols + r] = pad_value;
                            }
                        }
                        else
                        {
                            const int8_t *const ip = row_base + idx_x * input_ch;
                            for (int32_t c = 0; c < input_ch; c++)
                            {
                                col_cm[c * num_cols + r] = ip[c];
                            }
                        }
                    }
                }

                /* Bottom y-padding. */
                {
                    const int32_t diff = kernel_y - ker_y_end;
                    if (diff != 0)
                    {
                        const int32_t pad_count = kernel_x * diff;
                        for (int32_t rr = 0; rr < pad_count; rr++, r++)
                        {
                            for (int32_t c = 0; c < input_ch; c++)
                            {
                                col_cm[c * num_cols + r] = pad_value;
                            }
                        }
                    }
                }
            }

            /* SMAQA inner loop: 4 channels at a time, each channel does
             * num_cols/4 SMAQA + scalar tail. */
            bias = bias_start_pos;
            output_mult = out_mult_start_pos;
            output_shift = out_shift_start_pos;

            int32_t ch = 0;
            for (; ch + 3 < output_ch; ch += 4)
            {
                int32_t sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
                if (bias)
                {
                    sum0 = *bias++;
                    sum1 = *bias++;
                    sum2 = *bias++;
                    sum3 = *bias++;
                }

                const int8_t *l0 = col_cm + (ch + 0) * num_cols;
                const int8_t *l1 = col_cm + (ch + 1) * num_cols;
                const int8_t *l2 = col_cm + (ch + 2) * num_cols;
                const int8_t *l3 = col_cm + (ch + 3) * num_cols;
                const int8_t *kp0 = kernel_cm + (ch + 0) * num_cols;
                const int8_t *kp1 = kernel_cm + (ch + 1) * num_cols;
                const int8_t *kp2 = kernel_cm + (ch + 2) * num_cols;
                const int8_t *kp3 = kernel_cm + (ch + 3) * num_cols;

                for (int32_t i = 0; i < col_loop_cnt; i++)
                {
                    sum0 = SMAQA(sum0, riscv_nn_read_s8x4(l0), riscv_nn_read_s8x4(kp0));
                    sum1 = SMAQA(sum1, riscv_nn_read_s8x4(l1), riscv_nn_read_s8x4(kp1));
                    sum2 = SMAQA(sum2, riscv_nn_read_s8x4(l2), riscv_nn_read_s8x4(kp2));
                    sum3 = SMAQA(sum3, riscv_nn_read_s8x4(l3), riscv_nn_read_s8x4(kp3));
                    l0 += 4; l1 += 4; l2 += 4; l3 += 4;
                    kp0 += 4; kp1 += 4; kp2 += 4; kp3 += 4;
                }
                for (int32_t i = 0; i < tail_cnt; i++)
                {
                    sum0 += (int32_t)l0[i] * (int32_t)kp0[i];
                    sum1 += (int32_t)l1[i] * (int32_t)kp1[i];
                    sum2 += (int32_t)l2[i] * (int32_t)kp2[i];
                    sum3 += (int32_t)l3[i] * (int32_t)kp3[i];
                }

                sum0 += input_offset * weight_sum[ch + 0];
                sum1 += input_offset * weight_sum[ch + 1];
                sum2 += input_offset * weight_sum[ch + 2];
                sum3 += input_offset * weight_sum[ch + 3];

                sum0 = riscv_nn_requantize(sum0, *output_mult++, *output_shift++);
                sum0 += output_offset;
                sum0 = MAX(sum0, output_activation_min);
                sum0 = MIN(sum0, output_activation_max);
                *output++ = (int8_t)sum0;

                sum1 = riscv_nn_requantize(sum1, *output_mult++, *output_shift++);
                sum1 += output_offset;
                sum1 = MAX(sum1, output_activation_min);
                sum1 = MIN(sum1, output_activation_max);
                *output++ = (int8_t)sum1;

                sum2 = riscv_nn_requantize(sum2, *output_mult++, *output_shift++);
                sum2 += output_offset;
                sum2 = MAX(sum2, output_activation_min);
                sum2 = MIN(sum2, output_activation_max);
                *output++ = (int8_t)sum2;

                sum3 = riscv_nn_requantize(sum3, *output_mult++, *output_shift++);
                sum3 += output_offset;
                sum3 = MAX(sum3, output_activation_min);
                sum3 = MIN(sum3, output_activation_max);
                *output++ = (int8_t)sum3;
            }

            /* Tail channels (1..3 remaining). */
            for (; ch < output_ch; ch++)
            {
                int32_t sum = bias ? *bias++ : 0;
                const int8_t *l = col_cm + ch * num_cols;
                const int8_t *kp = kernel_cm + ch * num_cols;

                for (int32_t i = 0; i < col_loop_cnt; i++)
                {
                    sum = SMAQA(sum, riscv_nn_read_s8x4(l), riscv_nn_read_s8x4(kp));
                    l += 4;
                    kp += 4;
                }
                for (int32_t i = 0; i < tail_cnt; i++)
                {
                    sum += (int32_t)l[i] * (int32_t)kp[i];
                }
                sum += input_offset * weight_sum[ch];
                sum = riscv_nn_requantize(sum, *output_mult++, *output_shift++);
                sum += output_offset;
                sum = MAX(sum, output_activation_min);
                sum = MIN(sum, output_activation_max);
                *output++ = (int8_t)sum;
            }
        }
    }

#else

    int16_t *const col_buffer_start = (int16_t *)ctx->buf;
    int16_t *col_buffer = col_buffer_start;
    uint16_t row_count;
    uint16_t row_shift = 0;
    uint16_t col_shift = 0;

    for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
    {
        const int16_t base_idx_y = (i_out_y * stride_y) - pad_y;
        for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
        {
            const int16_t base_idx_x = (i_out_x * stride_x) - pad_x;
            const int ker_y_start = MAX(0, -base_idx_y);
            const int ker_y_end = MIN(kernel_y, input_y - base_idx_y);

            int32_t index = 0;
            if (ker_y_start != 0)
            {
                memset(&col_buffer[index], 0, (kernel_x * input_ch) * ker_y_start * sizeof(int16_t));
                index += (kernel_x * input_ch) * ker_y_start;
            }

            for (int i_ker_y = ker_y_start; i_ker_y < ker_y_end; i_ker_y++)
            {
                const int32_t idx_y = base_idx_y + i_ker_y;
                for (int i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
                {
                    const int32_t idx_x = base_idx_x + i_ker_x;
                    if (idx_x < 0 || idx_x >= input_x)
                    {
                        memset(&col_buffer[index], 0, input_ch * sizeof(int16_t));
                    }
                    else
                    {
                        riscv_q7_to_q15_with_offset((int8_t *)input + (idx_y * input_x + idx_x) * input_ch,
                                                  &col_buffer[index],
                                                  input_ch,
                                                  (int16_t)input_offset);
                    }
                    index += input_ch;
                }
            }

            const int diff = kernel_y - ker_y_end;
            if (diff != 0)
            {
                memset(&col_buffer[index], 0, (kernel_x * input_ch) * diff * sizeof(int16_t));
            }

            row_count = output_ch / 4;
            row_shift = 0;
            col_shift = 0;
            bias = bias_start_pos;
            output_mult = out_mult_start_pos;
            output_shift = out_shift_start_pos;

            if (output_ch % 2) /* Uneven number of channels */
            {
                int get_low_nibble = 1;

                while (row_count)
                {
                    int32_t sum = 0;
                    int32_t sum_2 = 0;
                    int32_t sum_3 = 0;
                    int32_t sum_4 = 0;
                    if (bias)
                    {
                        sum = *bias++;
                        sum_2 = *bias++;
                        sum_3 = *bias++;
                        sum_4 = *bias++;
                    }

                    uint16_t col_count = num_cols / 2;
                    int16_t *col_pos = col_buffer_start + col_shift;
                    const int8_t *row_pos = kernel + row_shift;

                    row_shift += 2;
                    col_shift += 4;

                    while (col_count)
                    {
                        int8_t ker0, ker1, ker2, ker3, ker00, ker11;

                        ker00 = row_pos[0];
                        ker11 = row_pos[1];
                        ker0 = (int8_t)(ker00 << 4) >> 4;
                        ker1 = ker00 >> 4;
                        ker2 = (int8_t)(ker11 << 4) >> 4;
                        ker3 = ker11 >> 4;

                        sum += ker0 * col_pos[0];
                        sum_2 += ker1 * col_pos[1];
                        sum_3 += ker2 * col_pos[2];
                        sum_4 += ker3 * col_pos[3];

                        ker11 = row_pos[1 + (input_ch >> 1)];
                        ker0 = row_pos[0 + (input_ch >> 1)] >> 4;
                        ker1 = (int8_t)(ker11 << 4) >> 4;
                        ker2 = ker11 >> 4;
                        ker3 = (int8_t)(row_pos[2 + (input_ch >> 1)] << 4) >> 4;

                        sum += ker0 * col_pos[0 + input_ch];
                        sum_2 += ker1 * col_pos[1 + input_ch];
                        sum_3 += ker2 * col_pos[2 + input_ch];
                        sum_4 += ker3 * col_pos[3 + input_ch];

                        row_pos += (input_ch);
                        col_pos += input_ch << 1;

                        col_count--;
                    }

                    col_count = num_cols & 0x1;

                    while (col_count)
                    {
                        int8_t ker0, ker1, ker2, ker3, ker00, ker11;

                        ker00 = row_pos[0];
                        ker11 = row_pos[1];

                        ker0 = (int8_t)(ker00 << 4) >> 4;
                        ker1 = ker00 >> 4;

                        ker2 = (int8_t)(ker11 << 4) >> 4;
                        ker3 = ker11 >> 4;

                        sum += ker0 * col_pos[0];
                        sum_2 += ker1 * col_pos[1];
                        sum_3 += ker2 * col_pos[2];
                        sum_4 += ker3 * col_pos[3];

                        row_pos += input_ch >> 1;
                        col_pos += input_ch;

                        col_count--;
                    }

                    sum = riscv_nn_requantize(sum, *output_mult++, *output_shift++);
                    sum += output_offset;
                    sum = MAX(sum, output_activation_min);
                    sum = MIN(sum, output_activation_max);
                    *output++ = (int8_t)sum;

                    sum_2 = riscv_nn_requantize(sum_2, *output_mult++, *output_shift++);
                    sum_2 += output_offset;
                    sum_2 = MAX(sum_2, output_activation_min);
                    sum_2 = MIN(sum_2, output_activation_max);
                    *output++ = (int8_t)sum_2;

                    sum_3 = riscv_nn_requantize(sum_3, *output_mult++, *output_shift++);
                    sum_3 += output_offset;
                    sum_3 = MAX(sum_3, output_activation_min);
                    sum_3 = MIN(sum_3, output_activation_max);
                    *output++ = (int8_t)sum_3;

                    sum_4 = riscv_nn_requantize(sum_4, *output_mult++, *output_shift++);
                    sum_4 += output_offset;
                    sum_4 = MAX(sum_4, output_activation_min);
                    sum_4 = MIN(sum_4, output_activation_max);
                    *output++ = (int8_t)sum_4;

                    row_count--;
                }

                row_count = output_ch & 0x3;

                while (row_count)
                {
                    const int16_t *col_pos = col_buffer_start + col_shift;
                    const int8_t *row_pos = kernel + row_shift;
                    int32_t sum = 0;
                    int col_index = 0;

                    if (bias)
                    {
                        sum = *bias++;
                    }

                    col_shift += 1;

                    for (int i = 0; i < num_cols; i++)
                    {
                        int8_t rhs = row_pos[i * (input_ch >> 1) + col_index];
                        int8_t rhs0;
                        int16_t lhs0 = col_pos[i * input_ch];

                        if (get_low_nibble)
                        {
                            rhs0 = (int8_t)(rhs << 4) >> 4;
                            get_low_nibble = 0;
                        }
                        else
                        {
                            rhs0 = rhs >> 4;
                            get_low_nibble = 1;
                            col_index++;
                        }

                        sum += rhs0 * lhs0;
                    }

                    if (num_cols % 2 == 0)
                    {
                        get_low_nibble = !get_low_nibble;
                    }

                    sum = riscv_nn_requantize(sum, *output_mult++, *output_shift++);
                    sum += output_offset;
                    sum = MAX(sum, output_activation_min);
                    sum = MIN(sum, output_activation_max);
                    *output++ = (int8_t)sum;

                    row_count--;

                    /* Last row */
                    if (row_count == 1)
                    {
                        row_shift += 1;
                    }
                }
            }
            else /* Even number of channels */
            {
                while (row_count)
                {
                    int32_t sum = 0;
                    int32_t sum_2 = 0;
                    int32_t sum_3 = 0;
                    int32_t sum_4 = 0;
                    if (bias)
                    {
                        sum = *bias++;
                        sum_2 = *bias++;
                        sum_3 = *bias++;
                        sum_4 = *bias++;
                    }

                    uint16_t col_count = num_cols;
                    int16_t *col_pos = col_buffer_start + col_shift;
                    const int8_t *row_pos = kernel + row_shift;

                    row_shift += 2;
                    col_shift += 4;

                    while (col_count)
                    {
                        int8_t ker0, ker1, ker2, ker3, ker00, ker11;

                        ker00 = row_pos[0];
                        ker11 = row_pos[1];

                        ker0 = (int8_t)(ker00 << 4) >> 4;
                        ker1 = ker00 >> 4;

                        ker2 = (int8_t)(ker11 << 4) >> 4;
                        ker3 = ker11 >> 4;

                        sum += ker0 * col_pos[0];
                        sum_2 += ker1 * col_pos[1];
                        sum_3 += ker2 * col_pos[2];
                        sum_4 += ker3 * col_pos[3];

                        row_pos += input_ch >> 1;
                        col_pos += input_ch;

                        col_count--;
                    }

                    sum = riscv_nn_requantize(sum, *output_mult++, *output_shift++);
                    sum += output_offset;
                    sum = MAX(sum, output_activation_min);
                    sum = MIN(sum, output_activation_max);
                    *output++ = (int8_t)sum;

                    sum_2 = riscv_nn_requantize(sum_2, *output_mult++, *output_shift++);
                    sum_2 += output_offset;
                    sum_2 = MAX(sum_2, output_activation_min);
                    sum_2 = MIN(sum_2, output_activation_max);
                    *output++ = (int8_t)sum_2;

                    sum_3 = riscv_nn_requantize(sum_3, *output_mult++, *output_shift++);
                    sum_3 += output_offset;
                    sum_3 = MAX(sum_3, output_activation_min);
                    sum_3 = MIN(sum_3, output_activation_max);
                    *output++ = (int8_t)sum_3;

                    sum_4 = riscv_nn_requantize(sum_4, *output_mult++, *output_shift++);
                    sum_4 += output_offset;
                    sum_4 = MAX(sum_4, output_activation_min);
                    sum_4 = MIN(sum_4, output_activation_max);
                    *output++ = (int8_t)sum_4;

                    row_count--;
                }

                if (output_ch & 0x2)
                {
                    const int16_t *col_pos = col_buffer_start + col_shift;
                    const int16_t *col_pos_2 = col_buffer_start + col_shift + 1;
                    const int8_t *row_pos = kernel + row_shift;
                    int32_t sum = 0;
                    int32_t sum2 = 0;

                    if (bias)
                    {
                        sum = *bias++;
                        sum2 = *bias++;
                    }

                    for (int i = 0; i < num_cols; i++)
                    {
                        int8_t rhs = row_pos[i * (input_ch >> 1)];

                        int8_t rhs_low = (int8_t)(rhs << 4) >> 4;
                        int8_t rhs_high = rhs >> 4;

                        int16_t lhs0 = col_pos[i * input_ch];
                        int16_t lhs1 = col_pos_2[i * input_ch];

                        sum += rhs_low * lhs0;
                        sum2 += rhs_high * lhs1;
                    }

                    sum = riscv_nn_requantize(sum, *output_mult++, *output_shift++);
                    sum += output_offset;
                    sum = MAX(sum, output_activation_min);
                    sum = MIN(sum, output_activation_max);
                    *output++ = (int8_t)sum;

                    sum2 = riscv_nn_requantize(sum2, *output_mult++, *output_shift++);
                    sum2 += output_offset;
                    sum2 = MAX(sum2, output_activation_min);
                    sum2 = MIN(sum2, output_activation_max);
                    *output++ = (int8_t)sum2;
                }
            }

            /* Clear counter and pointers */
            col_buffer = col_buffer_start;
        }
    }
#endif /* RISCV_MATH_DSP */

    /* Return to application */
    return RISCV_XTSIS_NN_SUCCESS;
}

/**
 * @} end of NNConv group
 */
