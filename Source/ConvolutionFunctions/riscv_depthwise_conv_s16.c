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
 * Project:      xtsis nn library
 * Title:        riscv_depthwise_conv_s16.c
 * Description:  s16 version of depthwise convolution.
 *
 * $Date:        23 April 2026
 * $Revision:    V.2.2.0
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

static void __attribute__((unused)) depthwise_conv_s16_mult_4_s16(const int16_t *input,
                                                                  const int32_t input_x,
                                                                  const int32_t input_y,
                                                                  const int32_t input_ch,
                                                                  const int8_t *kernel,
                                                                  const int32_t output_ch,
                                                                  const int32_t ch_mult,
                                                                  const int32_t kernel_x,
                                                                  const int32_t kernel_y,
                                                                  const int32_t pad_x,
                                                                  const int32_t pad_y,
                                                                  const int32_t stride_x,
                                                                  const int32_t stride_y,
                                                                  const int64_t *bias,
                                                                  int16_t *output,
                                                                  const int32_t *output_shift,
                                                                  const int32_t *output_mult,
                                                                  const int32_t output_x,
                                                                  const int32_t output_y,
                                                                  const int32_t output_activation_min,
                                                                  const int32_t output_activation_max)
{
    for (int32_t in_h = -pad_y, out_h = 0, out_idx = 0; out_h < output_y; in_h += stride_y, ++out_h)
    {
        for (int32_t in_w = -pad_x, out_w = 0, ker_h_start = MAX(0, -in_h); out_w < output_x; in_w += stride_x, ++out_w)
        {
            for (int32_t in_ch = 0, out_ch = 0, ker_w_start = MAX(0, -in_w); out_ch < output_ch;
                 ++in_ch, out_ch += ch_mult)
            {
                for (int mult_tile = 0; mult_tile < ch_mult; mult_tile += 4)
                {
                    int32_t out_buff32[4] = {REDUCE_MULTIPLIER(output_mult[out_ch + 0 + mult_tile]),
                                             REDUCE_MULTIPLIER(output_mult[out_ch + 1 + mult_tile]),
                                             REDUCE_MULTIPLIER(output_mult[out_ch + 2 + mult_tile]),
                                             REDUCE_MULTIPLIER(output_mult[out_ch + 3 + mult_tile])};

                    int64_t out_buff[4] = {0, 0, 0, 0};

                    if (bias)
                    {
                        out_buff[0] = bias[out_ch + 0 + mult_tile];
                        out_buff[1] = bias[out_ch + 1 + mult_tile];
                        out_buff[2] = bias[out_ch + 2 + mult_tile];
                        out_buff[3] = bias[out_ch + 3 + mult_tile];
                    }

                    for (int32_t ker_h = ker_h_start; ker_h < MIN(kernel_y, input_y - in_h); ++ker_h)
                    {
                        int32_t ker_idx = ker_h * (output_ch * kernel_x) + ker_w_start * output_ch + out_ch;
                        int32_t in_idx = (in_h + ker_h) * (input_ch * input_x) + in_w * input_ch + in_ch;
                        for (int32_t ker_w = ker_w_start; ker_w < MIN(kernel_x, input_x - in_w);
                             ++ker_w, ker_idx += output_ch)
                        {
                            // TODO: Unroll of 4 with 64 bit accumulator will probably result in too much register
                            // spills. Try with unroll of 2 when enabling this.
                            int32_t in_val = input[in_idx + ker_w * input_ch];
                            out_buff[0] += in_val * kernel[ker_idx + 0 + mult_tile];
                            out_buff[1] += in_val * kernel[ker_idx + 1 + mult_tile];
                            out_buff[2] += in_val * kernel[ker_idx + 2 + mult_tile];
                            out_buff[3] += in_val * kernel[ker_idx + 3 + mult_tile];
                        }
                    }

                    out_buff32[0] =
                        riscv_nn_requantize_s64(out_buff[0], out_buff32[0], output_shift[out_ch + 0 + mult_tile]);
                    out_buff32[1] =
                        riscv_nn_requantize_s64(out_buff[1], out_buff32[1], output_shift[out_ch + 1 + mult_tile]);
                    out_buff32[2] =
                        riscv_nn_requantize_s64(out_buff[2], out_buff32[2], output_shift[out_ch + 2 + mult_tile]);
                    out_buff32[3] =
                        riscv_nn_requantize_s64(out_buff[3], out_buff32[3], output_shift[out_ch + 3 + mult_tile]);

                    out_buff32[0] = MIN(MAX(out_buff32[0], output_activation_min), output_activation_max);
                    out_buff32[1] = MIN(MAX(out_buff32[1], output_activation_min), output_activation_max);
                    out_buff32[2] = MIN(MAX(out_buff32[2], output_activation_min), output_activation_max);
                    out_buff32[3] = MIN(MAX(out_buff32[3], output_activation_min), output_activation_max);

                    output[out_idx++] = (int16_t)out_buff32[0];
                    output[out_idx++] = (int16_t)out_buff32[1];
                    output[out_idx++] = (int16_t)out_buff32[2];
                    output[out_idx++] = (int16_t)out_buff32[3];
                }
            }
        }
    }
}

static void depthwise_conv_s16_generic_s16(const int16_t *input,
                                           const uint16_t input_batches,
                                           const uint16_t input_x,
                                           const uint16_t input_y,
                                           const uint16_t input_ch,
                                           const int8_t *kernel,
                                           const uint16_t ch_mult,
                                           const uint16_t kernel_x,
                                           const uint16_t kernel_y,
                                           const uint16_t pad_x,
                                           const uint16_t pad_y,
                                           const uint16_t stride_x,
                                           const uint16_t stride_y,
                                           const int64_t *bias,
                                           int16_t *output,
                                           const int32_t *output_shift,
                                           const int32_t *output_mult,
                                           const uint16_t output_x,
                                           const uint16_t output_y,
                                           const int32_t output_activation_min,
                                           const int32_t output_activation_max,
                                           const uint16_t dilation_x,
                                           const uint16_t dilation_y)

{
    for (int i_batch = 0; i_batch < input_batches; i_batch++)
    {
        for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
        {
            const int16_t base_idx_y = (i_out_y * stride_y) - pad_y;
            for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
            {
                const int16_t base_idx_x = (i_out_x * stride_x) - pad_x;
                for (int i_input_ch = 0; i_input_ch < input_ch; i_input_ch++)
                {
                    for (int i_ch_mult = 0; i_ch_mult < ch_mult; i_ch_mult++)
                    {
                        const int idx_out_ch = i_ch_mult + i_input_ch * ch_mult;

                        const int32_t reduced_multiplier = REDUCE_MULTIPLIER(output_mult[idx_out_ch]);
                        int64_t acc_0 = 0;

                        int ker_y_start;
                        int ker_x_start;
                        int ker_y_end;
                        int ker_x_end;

                        if (dilation_x > 1)
                        {
                            const int32_t start_x_max = (-base_idx_x + dilation_x - 1) / dilation_x;
                            ker_x_start = MAX(0, start_x_max);
                            const int32_t end_min_x = (input_x - base_idx_x + dilation_x - 1) / dilation_x;
                            ker_x_end = MIN(kernel_x, end_min_x);
                        }
                        else
                        {
                            ker_x_start = MAX(0, -base_idx_x);
                            ker_x_end = MIN(kernel_x, input_x - base_idx_x);
                        }

                        if (dilation_y > 1)
                        {
                            const int32_t start_y_max = (-base_idx_y + dilation_y - 1) / dilation_y;
                            ker_y_start = MAX(0, start_y_max);
                            const int32_t end_min_y = (input_y - base_idx_y + dilation_y - 1) / dilation_y;
                            ker_y_end = MIN(kernel_y, end_min_y);
                        }
                        else
                        {
                            ker_y_start = MAX(0, -base_idx_y);
                            ker_y_end = MIN(kernel_y, input_y - base_idx_y);
                        }

                        if (bias)
                        {
                            acc_0 = bias[idx_out_ch];
                        }

                        for (int i_ker_y = ker_y_start; i_ker_y < ker_y_end; i_ker_y++)
                        {
                            const int32_t idx_y = base_idx_y + dilation_y * i_ker_y;
                            for (int i_ker_x = ker_x_start; i_ker_x < ker_x_end; i_ker_x++)
                            {
                                const int32_t idx_x = base_idx_x + dilation_x * i_ker_x;
                                int32_t idx_0 = (idx_y * input_x + idx_x) * input_ch + i_input_ch;
                                int32_t ker_idx_0 = (i_ker_y * kernel_x + i_ker_x) * (input_ch * ch_mult) + idx_out_ch;

                                acc_0 += input[idx_0] * kernel[ker_idx_0];
                            }
                        }

                        /* Requantize and clamp output to provided range */
                        int32_t result = riscv_nn_requantize_s64(acc_0, reduced_multiplier, output_shift[idx_out_ch]);
                        result = MAX(result, output_activation_min);
                        result = MIN(result, output_activation_max);
                        *output++ = (int16_t)result;
                    }
                }
            }
        }
        /* Advance to the next batch */
        input += (input_x * input_y * input_ch);
    }
}

/*
 *  Basic s16 depthwise convolution function.
 *
 *  Refer header file for details.
 *
 */
riscv_xtsis_nn_status riscv_depthwise_conv_s16(const xtsis_nn_context *ctx,
                                           const xtsis_nn_dw_conv_params *dw_conv_params,
                                           const xtsis_nn_per_channel_quant_params *quant_params,
                                           const xtsis_nn_dims *input_dims,
                                           const int16_t *input,
                                           const xtsis_nn_dims *filter_dims,
                                           const int8_t *kernel,
                                           const xtsis_nn_dims *bias_dims,
                                           const int64_t *bias,
                                           const xtsis_nn_dims *output_dims,
                                           int16_t *output)
{
    const uint16_t dilation_x = dw_conv_params->dilation.w;
    const uint16_t dilation_y = dw_conv_params->dilation.h;

    (void)bias_dims;

#if defined(RISCV_MATH_DSP)
    /* DSP path: only engaged when caller provides the scratch buffer (via the
     * wrapper or an explicit size query). Falls back to the generic scalar path
     * below when ctx->buf is NULL, so direct callers that pre-date the DSP
     * path keep working unchanged. */
    if (ctx != NULL && ctx->buf != NULL)
    {
        const int32_t input_x = input_dims->w;
        const int32_t input_y = input_dims->h;
        const int32_t input_ch = input_dims->c;
        const int32_t input_batches = input_dims->n;
        const int32_t kernel_x = filter_dims->w;
        const int32_t kernel_y = filter_dims->h;
        const int32_t pad_x = dw_conv_params->padding.w;
        const int32_t pad_y = dw_conv_params->padding.h;
        const int32_t stride_x = dw_conv_params->stride.w;
        const int32_t stride_y = dw_conv_params->stride.h;
        const int32_t ch_mult = dw_conv_params->ch_mult;
        const int32_t output_ch = output_dims->c; /* == input_ch * ch_mult */
        const int32_t output_x = output_dims->w;
        const int32_t output_y = output_dims->h;
        const int32_t output_activation_min = dw_conv_params->activation.min;
        const int32_t output_activation_max = dw_conv_params->activation.max;
        const int32_t *output_shift = quant_params->shift;
        const int32_t *output_mult = quant_params->multiplier;

        int16_t *const col_buffer_start = (int16_t *)ctx->buf;
        const int64_t *const bias_start_pos = bias;
        const int32_t *const out_mult_start_pos = output_mult;
        const int32_t *const out_shift_start_pos = output_shift;
        const int32_t num_cols = kernel_x * kernel_y;

        for (int i_batch = 0; i_batch < input_batches; i_batch++)
        {
            for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
            {
                const int32_t base_idx_y = (i_out_y * stride_y) - pad_y;
                for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
                {
                    const int32_t base_idx_x = (i_out_x * stride_x) - pad_x;

                    int ker_y_start;
                    int ker_y_end;
                    int ker_x_start;
                    int ker_x_end;
                    if (dilation_x > 1)
                    {
                        const int32_t start_x = (-base_idx_x + dilation_x - 1) / (int32_t)dilation_x;
                        ker_x_start = MAX(0, start_x);
                        const int32_t end_x = (input_x - base_idx_x + dilation_x - 1) / (int32_t)dilation_x;
                        ker_x_end = MIN(kernel_x, end_x);
                    }
                    else
                    {
                        ker_x_start = MAX(0, -base_idx_x);
                        ker_x_end = MIN(kernel_x, input_x - base_idx_x);
                    }
                    if (dilation_y > 1)
                    {
                        const int32_t start_y = (-base_idx_y + dilation_y - 1) / (int32_t)dilation_y;
                        ker_y_start = MAX(0, start_y);
                        const int32_t end_y = (input_y - base_idx_y + dilation_y - 1) / (int32_t)dilation_y;
                        ker_y_end = MIN(kernel_y, end_y);
                    }
                    else
                    {
                        ker_y_start = MAX(0, -base_idx_y);
                        ker_y_end = MIN(kernel_y, input_y - base_idx_y);
                    }

                    /* Phase 1: build col_buffer in output-channel-major layout.
                     *   col_buffer[kernel_pos * output_ch + oc] =
                     *       (valid) input[spatial_idx * input_ch + oc / ch_mult]
                     *       (OOB)   0
                     * The ch_mult expansion lets the SMLAD inner loop below use
                     * the same 4-output-channel tile as depthwise_conv_fast_s16
                     * without any ch_mult-specific indexing. */
                    int16_t *col_buffer = col_buffer_start;
                    for (int i_ker_y = 0; i_ker_y < kernel_y; i_ker_y++)
                    {
                        if (i_ker_y < ker_y_start || i_ker_y >= ker_y_end)
                        {
                            (void)memset(col_buffer, 0, (size_t)(kernel_x * output_ch) * sizeof(int16_t));
                            col_buffer += kernel_x * output_ch;
                            continue;
                        }
                        const int32_t idx_y = base_idx_y + (int32_t)dilation_y * i_ker_y;
                        for (int i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
                        {
                            const int32_t idx_x = base_idx_x + (int32_t)dilation_x * i_ker_x;
                            if (idx_x < 0 || idx_x >= input_x)
                            {
                                (void)memset(col_buffer, 0, (size_t)output_ch * sizeof(int16_t));
                            }
                            else
                            {
                                const int16_t *src = input + (idx_y * input_x + idx_x) * input_ch;
                                if (ch_mult == 1)
                                {
                                    (void)memcpy(col_buffer, src, (size_t)input_ch * sizeof(int16_t));
                                }
                                else
                                {
                                    /* Expand input to output-channel-major with duplication. */
                                    int16_t *dst = col_buffer;
                                    for (int c = 0; c < input_ch; c++)
                                    {
                                        const int16_t v = src[c];
                                        for (int m = 0; m < ch_mult; m++)
                                        {
                                            *dst++ = v;
                                        }
                                    }
                                }
                            }
                            col_buffer += output_ch;
                        }
                    }

                    /* Phase 2: SMLAD inner loop — 4 output channels × 2 kernel positions per iter.
                     * Pattern adapted from riscv_depthwise_conv_fast_s16 (ch_mult=1) — identical
                     * SMLAD template works because the expanded col_buffer stride is output_ch. */
                    int32_t row_count = output_ch >> 2;
                    int32_t row_shift = 0;
                    bias = bias_start_pos;
                    output_mult = out_mult_start_pos;
                    output_shift = out_shift_start_pos;

                    while (row_count)
                    {
                        int32_t sum_1 = 0;
                        int32_t sum_2 = 0;
                        int32_t sum_3 = 0;
                        int32_t sum_4 = 0;

                        const int32_t output_mult_1 = REDUCE_MULTIPLIER(output_mult[0]);
                        const int32_t output_mult_2 = REDUCE_MULTIPLIER(output_mult[1]);
                        const int32_t output_mult_3 = REDUCE_MULTIPLIER(output_mult[2]);
                        const int32_t output_mult_4 = REDUCE_MULTIPLIER(output_mult[3]);
                        output_mult += 4;

                        int32_t col_count = num_cols >> 1;
                        int16_t *col_pos = col_buffer_start + row_shift;
                        const int8_t *row_pos = kernel + row_shift;
                        row_shift += 4;

                        while (col_count)
                        {
                            int32_t row_a1, row_a2, row_b1, row_b2, col_a, row_c, col_b, col_c;

                            row_b1 = riscv_nn_read_s8x4(row_pos);
                            row_a1 = riscv_nn_read_s8x4(row_pos + output_ch);
                            col_a = riscv_nn_read_s16x2(col_pos);
                            col_b = riscv_nn_read_s16x2(col_pos + output_ch);

                            row_a2 = SXTB16(row_b1);
                            row_b1 = SXTB16(ROR(row_b1, 8));
                            row_b2 = SXTB16(row_a1);
                            row_a1 = SXTB16(ROR(row_a1, 8));

                            col_c = PKHBT(col_b, col_a, 16);
                            col_a = PKHTB(col_b, col_a, 16);
                            row_c = PKHBT(row_b2, row_a2, 16);
                            sum_1 = SMLAD(col_c, row_c, sum_1);

                            row_c = PKHBT(row_b1, row_a1, 16);
                            sum_2 = SMLAD(col_a, row_c, sum_2);

                            col_a = riscv_nn_read_s16x2(col_pos + 2);
                            col_b = riscv_nn_read_s16x2(col_pos + output_ch + 2);

                            col_c = PKHBT(col_b, col_a, 16);
                            col_a = PKHTB(col_b, col_a, 16);
                            row_c = PKHTB(row_a2, row_b2, 16);
                            sum_3 = SMLAD(col_c, row_c, sum_3);

                            row_c = PKHTB(row_a1, row_b1, 16);
                            sum_4 = SMLAD(col_a, row_c, sum_4);

                            row_pos += output_ch << 1;
                            col_pos += output_ch << 1;
                            col_count--;
                        }

                        col_count = num_cols & 0x1;
                        while (col_count)
                        {
                            sum_1 += row_pos[0] * col_pos[0];
                            sum_2 += row_pos[1] * col_pos[1];
                            sum_3 += row_pos[2] * col_pos[2];
                            sum_4 += row_pos[3] * col_pos[3];
                            row_pos += output_ch;
                            col_pos += output_ch;
                            col_count--;
                        }

                        int64_t acc_1 = sum_1;
                        int64_t acc_2 = sum_2;
                        int64_t acc_3 = sum_3;
                        int64_t acc_4 = sum_4;
                        if (bias)
                        {
                            acc_1 += *bias++;
                            acc_2 += *bias++;
                            acc_3 += *bias++;
                            acc_4 += *bias++;
                        }

                        int32_t result;
                        result = riscv_nn_requantize_s64(acc_1, output_mult_1, *output_shift++);
                        result = MAX(result, output_activation_min);
                        result = MIN(result, output_activation_max);
                        *output++ = (int16_t)result;

                        result = riscv_nn_requantize_s64(acc_2, output_mult_2, *output_shift++);
                        result = MAX(result, output_activation_min);
                        result = MIN(result, output_activation_max);
                        *output++ = (int16_t)result;

                        result = riscv_nn_requantize_s64(acc_3, output_mult_3, *output_shift++);
                        result = MAX(result, output_activation_min);
                        result = MIN(result, output_activation_max);
                        *output++ = (int16_t)result;

                        result = riscv_nn_requantize_s64(acc_4, output_mult_4, *output_shift++);
                        result = MAX(result, output_activation_min);
                        result = MIN(result, output_activation_max);
                        *output++ = (int16_t)result;

                        row_count--;
                    }

                    /* output_ch % 4 leftover: per-channel scalar (up to 3 iterations) */
                    row_count = output_ch & 0x3;
                    while (row_count)
                    {
                        int16_t *col_pos = col_buffer_start + row_shift;
                        const int8_t *row_pos = kernel + row_shift;
                        int32_t sum = 0;
                        for (int i = 0; i < num_cols; i++)
                        {
                            sum += row_pos[i * output_ch] * col_pos[i * output_ch];
                        }
                        int64_t acc = sum;
                        if (bias)
                        {
                            acc += *bias++;
                        }
                        int32_t result = riscv_nn_requantize_s64(acc, REDUCE_MULTIPLIER(*output_mult), *output_shift++);
                        output_mult++;
                        result = MAX(result, output_activation_min);
                        result = MIN(result, output_activation_max);
                        *output++ = (int16_t)result;
                        row_shift += 1;
                        row_count--;
                    }
                }
            }
            input += input_x * input_y * input_ch;
        }

        return RISCV_XTSIS_NN_SUCCESS;
    }
#else
    (void)ctx;
#endif

    depthwise_conv_s16_generic_s16(input,
                                   input_dims->n,
                                   input_dims->w,
                                   input_dims->h,
                                   input_dims->c,
                                   kernel,
                                   dw_conv_params->ch_mult,
                                   filter_dims->w,
                                   filter_dims->h,
                                   dw_conv_params->padding.w,
                                   dw_conv_params->padding.h,
                                   dw_conv_params->stride.w,
                                   dw_conv_params->stride.h,
                                   bias,
                                   output,
                                   quant_params->shift,
                                   quant_params->multiplier,
                                   output_dims->w,
                                   output_dims->h,
                                   dw_conv_params->activation.min,
                                   dw_conv_params->activation.max,
                                   dilation_x,
                                   dilation_y);

    /* Return to application */
    return RISCV_XTSIS_NN_SUCCESS;
}

/**
 * @} end of NNConv group
 */
