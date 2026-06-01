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
 * Title:        riscv_convolve_s4.c
 * Description:  s8 version of convolution using symmetric quantization with 4 bit weights.
 *
 * $Date:               22 April 2026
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
 * Basic s8 convolution function with int4 weights.
 *
 * Refer header file for details. Optimal use case for the DSP implementation is when input and output channels
 * are multiples of 4 or at least greater than 4.
 *
 */
riscv_xtsis_nn_status riscv_convolve_s4(const xtsis_nn_context *ctx,
                                    const xtsis_nn_conv_params *conv_params,
                                    const xtsis_nn_per_channel_quant_params *quant_params,
                                    const xtsis_nn_dims *input_dims,
                                    const int8_t *input_data,
                                    const xtsis_nn_dims *filter_dims,
                                    const int8_t *packed_filter_data,
                                    const xtsis_nn_dims *bias_dims,
                                    const int32_t *bias_data,
                                    const xtsis_nn_dims *output_dims,
                                    int8_t *output_data)
{
    (void)bias_dims;

    if (ctx->buf == NULL)
    {
        return RISCV_XTSIS_NN_ARG_ERROR;
    }
    int16_t *buffer_a = (int16_t *)ctx->buf;

    const int32_t input_batches = input_dims->n;
    const uint16_t input_x = input_dims->w;
    const uint16_t input_y = input_dims->h;
    const uint16_t input_ch = input_dims->c;
    const uint16_t kernel_x = filter_dims->w;
    const uint16_t kernel_y = filter_dims->h;
    const uint16_t output_x = output_dims->w;
    const uint16_t output_y = output_dims->h;
    const uint16_t output_ch = output_dims->c;

    const uint16_t pad_x = conv_params->padding.w;
    const uint16_t pad_y = conv_params->padding.h;
    const uint16_t stride_x = conv_params->stride.w;
    const uint16_t stride_y = conv_params->stride.h;
    const int32_t dilation_x = conv_params->dilation.w;
    const int32_t dilation_y = conv_params->dilation.h;
    const int32_t out_offset = conv_params->output_offset;
    const int32_t out_activation_min = conv_params->activation.min;
    const int32_t out_activation_max = conv_params->activation.max;
    const int32_t rhs_cols = kernel_x * kernel_y * input_ch;
    const int32_t input_offset = conv_params->input_offset;

    int32_t *output_mult = quant_params->multiplier;
    int32_t *output_shift = quant_params->shift;

#if defined(RISCV_MATH_DSP)
    /* SMAQA inline path.
     * Cloned from riscv_convolve_s8.c but with s4 weight reads via
     * read_s4x4_to_s8x4_packed (2 packed bytes → int8x4) and weight-ptr stride
     * rhs_cols/2 between output channels.
     *
     * Coverage:
     *   rhs_cols % 4 == 0 : pure SMAQA, no tail
     *   rhs_cols % 4 == 2 : SMAQA main + 2-col scalar tail (handled below)
     *   rhs_cols % 2 == 1 : odd rhs_cols, ch 2k LNS + ch 2k+1 HNS via
     *                       read_s4x4_to_s8x4_packed_hi_start (separate branch)
     *
     * Buffer reuse: ctx->buf was sized for int16 (= 4*rhs_cols bytes). We reuse
     * it as int8 (= 2*rhs_cols bytes needed), so the allocation is already
     * large enough; no API change.
     *
     * Padding convention: out-of-bounds pixels fill (int8_t)-input_offset so
     * offset externalization works: (input + input_offset) = 0 at padded
     * positions, hence SMAQA dot + input_offset*wsum gives the correct result. */
    if ((rhs_cols & 3) == 0)
    {
        int8_t *const im2col_buf_start = (int8_t *)buffer_a;
        const int32_t ones = 0x01010101;
        const int32_t col_loop_cnt = rhs_cols >> 2;

        for (int i_batch = 0; i_batch < input_batches; i_batch++)
        {
            int8_t *im2col_buf = im2col_buf_start;
            int8_t *out = output_data;
            int32_t lhs_rows = 0;

            for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
            {
                for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
                {
                    const int32_t base_idx_x = stride_x * i_out_x - pad_x;
                    const int32_t base_idx_y = stride_y * i_out_y - pad_y;

                    for (int32_t i_ker_y = 0; i_ker_y < kernel_y; i_ker_y++)
                    {
                        for (int32_t i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
                        {
                            const int32_t k_y = base_idx_y + dilation_y * i_ker_y;
                            const int32_t k_x = base_idx_x + dilation_x * i_ker_x;

                            if (k_y < 0 || k_y >= input_y || k_x < 0 || k_x >= input_x)
                            {
                                riscv_memset_s8(im2col_buf, (int8_t)-input_offset, input_ch);
                            }
                            else
                            {
                                riscv_memcpy_s8(im2col_buf,
                                              input_data + (k_y * input_x + k_x) * input_ch,
                                              input_ch);
                            }
                            im2col_buf += input_ch;
                        }
                    }
                    lhs_rows++;

                    if (lhs_rows == 2)
                    {
                        /* Inline SMAQA kernel: 2 output positions × 2 output channels per iter.
                         * Math: output = sum(w[k] * (input[k] + input_offset))
                         *              = sum(w[k] * input[k]) + input_offset * sum(w[k])
                         * sum(w[k]) tracked via SMAQA(wsum, w, 0x01010101). */
                        const int8_t *filter_ptr = packed_filter_data;
                        int8_t *out_0 = out;
                        int8_t *out_1 = out + output_ch;
                        const int32_t *bias = bias_data;
                        const int32_t *mult = output_mult;
                        const int32_t *shift = output_shift;

                        uint16_t row_count = output_ch >> 1;
                        while (row_count)
                        {
                            const int8_t *ip_a0 = filter_ptr;
                            const int8_t *ip_a1 = filter_ptr + (rhs_cols >> 1);
                            const int8_t *ip_b0 = im2col_buf_start;
                            const int8_t *ip_b1 = im2col_buf_start + rhs_cols;

                            int32_t ch_0_out_0 = 0;
                            int32_t ch_0_out_1 = 0;
                            int32_t ch_1_out_0 = 0;
                            int32_t ch_1_out_1 = 0;
                            int32_t wsum_0 = 0;
                            int32_t wsum_1 = 0;

                            if (bias)
                            {
                                ch_0_out_0 = *bias;
                                ch_0_out_1 = *bias++;
                                ch_1_out_0 = *bias;
                                ch_1_out_1 = *bias++;
                            }

                            int32_t col_count = col_loop_cnt;
                            while (col_count)
                            {
                                int32_t a0 = read_s4x4_to_s8x4_packed(ip_a0);
                                int32_t a1 = read_s4x4_to_s8x4_packed(ip_a1);
                                ip_a0 += 2;
                                ip_a1 += 2;
                                int32_t b0 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b0);
                                int32_t b1 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b1);

                                ch_0_out_0 = SMAQA(ch_0_out_0, a0, b0);
                                ch_0_out_1 = SMAQA(ch_0_out_1, a0, b1);
                                ch_1_out_0 = SMAQA(ch_1_out_0, a1, b0);
                                ch_1_out_1 = SMAQA(ch_1_out_1, a1, b1);
                                wsum_0 = SMAQA(wsum_0, a0, ones);
                                wsum_1 = SMAQA(wsum_1, a1, ones);
                                col_count--;
                            }

                            ch_0_out_0 += input_offset * wsum_0;
                            ch_0_out_1 += input_offset * wsum_0;
                            ch_1_out_0 += input_offset * wsum_1;
                            ch_1_out_1 += input_offset * wsum_1;

                            ch_0_out_0 = riscv_nn_requantize(ch_0_out_0, *mult, *shift);
                            ch_0_out_0 += out_offset;
                            ch_0_out_0 = MAX(ch_0_out_0, out_activation_min);
                            ch_0_out_0 = MIN(ch_0_out_0, out_activation_max);
                            *out_0++ = (int8_t)ch_0_out_0;

                            ch_0_out_1 = riscv_nn_requantize(ch_0_out_1, *mult, *shift);
                            ch_0_out_1 += out_offset;
                            ch_0_out_1 = MAX(ch_0_out_1, out_activation_min);
                            ch_0_out_1 = MIN(ch_0_out_1, out_activation_max);
                            *out_1++ = (int8_t)ch_0_out_1;
                            mult++;
                            shift++;

                            ch_1_out_0 = riscv_nn_requantize(ch_1_out_0, *mult, *shift);
                            ch_1_out_0 += out_offset;
                            ch_1_out_0 = MAX(ch_1_out_0, out_activation_min);
                            ch_1_out_0 = MIN(ch_1_out_0, out_activation_max);
                            *out_0++ = (int8_t)ch_1_out_0;

                            ch_1_out_1 = riscv_nn_requantize(ch_1_out_1, *mult, *shift);
                            ch_1_out_1 += out_offset;
                            ch_1_out_1 = MAX(ch_1_out_1, out_activation_min);
                            ch_1_out_1 = MIN(ch_1_out_1, out_activation_max);
                            *out_1++ = (int8_t)ch_1_out_1;
                            mult++;
                            shift++;

                            filter_ptr += rhs_cols;  /* 2 channels = rhs_cols bytes */
                            row_count--;
                        }

                        /* Odd output_ch: last single channel */
                        if (output_ch & 1)
                        {
                            const int8_t *ip_a0 = filter_ptr;
                            const int8_t *ip_b0 = im2col_buf_start;
                            const int8_t *ip_b1 = im2col_buf_start + rhs_cols;

                            int32_t ch_0_out_0 = 0;
                            int32_t ch_0_out_1 = 0;
                            int32_t wsum_0 = 0;

                            if (bias)
                            {
                                ch_0_out_0 = *bias;
                                ch_0_out_1 = *bias++;
                            }

                            int32_t col_count = col_loop_cnt;
                            while (col_count)
                            {
                                int32_t a0 = read_s4x4_to_s8x4_packed(ip_a0);
                                ip_a0 += 2;
                                int32_t b0 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b0);
                                int32_t b1 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b1);

                                ch_0_out_0 = SMAQA(ch_0_out_0, a0, b0);
                                ch_0_out_1 = SMAQA(ch_0_out_1, a0, b1);
                                wsum_0 = SMAQA(wsum_0, a0, ones);
                                col_count--;
                            }

                            ch_0_out_0 += input_offset * wsum_0;
                            ch_0_out_1 += input_offset * wsum_0;

                            ch_0_out_0 = riscv_nn_requantize(ch_0_out_0, *mult, *shift);
                            ch_0_out_0 += out_offset;
                            ch_0_out_0 = MAX(ch_0_out_0, out_activation_min);
                            ch_0_out_0 = MIN(ch_0_out_0, out_activation_max);
                            *out_0++ = (int8_t)ch_0_out_0;

                            ch_0_out_1 = riscv_nn_requantize(ch_0_out_1, *mult, *shift);
                            ch_0_out_1 += out_offset;
                            ch_0_out_1 = MAX(ch_0_out_1, out_activation_min);
                            ch_0_out_1 = MIN(ch_0_out_1, out_activation_max);
                            *out_1++ = (int8_t)ch_0_out_1;
                        }

                        out += 2 * output_ch;
                        im2col_buf = im2col_buf_start;
                        lhs_rows = 0;
                    }
                }
            }

            /* Leftover single output position */
            if (lhs_rows != 0)
            {
                const int8_t *ip_a0 = packed_filter_data;
                const int32_t *bias = bias_data;
                const int32_t *mult = output_mult;
                const int32_t *shift = output_shift;

                for (int i = 0; i < output_ch; i++)
                {
                    int32_t sum = bias ? *bias++ : 0;
                    int32_t wsum = 0;
                    const int8_t *ip_b0 = im2col_buf_start;

                    int32_t col_count = col_loop_cnt;
                    while (col_count)
                    {
                        int32_t a0 = read_s4x4_to_s8x4_packed(ip_a0);
                        ip_a0 += 2;
                        int32_t b0 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b0);

                        sum = SMAQA(sum, a0, b0);
                        wsum = SMAQA(wsum, a0, ones);
                        col_count--;
                    }

                    sum += input_offset * wsum;
                    sum = riscv_nn_requantize(sum, *mult++, *shift++);
                    sum += out_offset;
                    sum = MAX(sum, out_activation_min);
                    sum = MIN(sum, out_activation_max);
                    *out++ = (int8_t)sum;
                }
            }

            input_data += (input_x * input_y * input_ch);
            output_data += (output_x * output_y * output_ch);
        }

        return RISCV_XTSIS_NN_SUCCESS;
    }
    else if ((rhs_cols & 1) == 0)
    {
        /* rhs_cols % 4 == 2: SMAQA main loop + unconditional 2-col scalar tail.
         * Tail is always executed here (no branch), avoiding overhead in the
         * %4==0 fast path above. */
        int8_t *const im2col_buf_start = (int8_t *)buffer_a;
        const int32_t ones = 0x01010101;
        const int32_t col_loop_cnt = rhs_cols >> 2;

        for (int i_batch = 0; i_batch < input_batches; i_batch++)
        {
            int8_t *im2col_buf = im2col_buf_start;
            int8_t *out = output_data;
            int32_t lhs_rows = 0;

            for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
            {
                for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
                {
                    const int32_t base_idx_x = stride_x * i_out_x - pad_x;
                    const int32_t base_idx_y = stride_y * i_out_y - pad_y;

                    for (int32_t i_ker_y = 0; i_ker_y < kernel_y; i_ker_y++)
                    {
                        for (int32_t i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
                        {
                            const int32_t k_y = base_idx_y + dilation_y * i_ker_y;
                            const int32_t k_x = base_idx_x + dilation_x * i_ker_x;

                            if (k_y < 0 || k_y >= input_y || k_x < 0 || k_x >= input_x)
                            {
                                riscv_memset_s8(im2col_buf, (int8_t)-input_offset, input_ch);
                            }
                            else
                            {
                                riscv_memcpy_s8(im2col_buf,
                                              input_data + (k_y * input_x + k_x) * input_ch,
                                              input_ch);
                            }
                            im2col_buf += input_ch;
                        }
                    }
                    lhs_rows++;

                    if (lhs_rows == 2)
                    {
                        const int8_t *filter_ptr = packed_filter_data;
                        int8_t *out_0 = out;
                        int8_t *out_1 = out + output_ch;
                        const int32_t *bias = bias_data;
                        const int32_t *mult = output_mult;
                        const int32_t *shift = output_shift;

                        uint16_t row_count = output_ch >> 1;
                        while (row_count)
                        {
                            const int8_t *ip_a0 = filter_ptr;
                            const int8_t *ip_a1 = filter_ptr + (rhs_cols >> 1);
                            const int8_t *ip_b0 = im2col_buf_start;
                            const int8_t *ip_b1 = im2col_buf_start + rhs_cols;

                            int32_t ch_0_out_0 = 0;
                            int32_t ch_0_out_1 = 0;
                            int32_t ch_1_out_0 = 0;
                            int32_t ch_1_out_1 = 0;
                            int32_t wsum_0 = 0;
                            int32_t wsum_1 = 0;

                            if (bias)
                            {
                                ch_0_out_0 = *bias;
                                ch_0_out_1 = *bias++;
                                ch_1_out_0 = *bias;
                                ch_1_out_1 = *bias++;
                            }

                            int32_t col_count = col_loop_cnt;
                            while (col_count)
                            {
                                int32_t a0 = read_s4x4_to_s8x4_packed(ip_a0);
                                int32_t a1 = read_s4x4_to_s8x4_packed(ip_a1);
                                ip_a0 += 2;
                                ip_a1 += 2;
                                int32_t b0 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b0);
                                int32_t b1 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b1);

                                ch_0_out_0 = SMAQA(ch_0_out_0, a0, b0);
                                ch_0_out_1 = SMAQA(ch_0_out_1, a0, b1);
                                ch_1_out_0 = SMAQA(ch_1_out_0, a1, b0);
                                ch_1_out_1 = SMAQA(ch_1_out_1, a1, b1);
                                wsum_0 = SMAQA(wsum_0, a0, ones);
                                wsum_1 = SMAQA(wsum_1, a1, ones);
                                col_count--;
                            }

                            /* Unconditional 2-col tail */
                            {
                                int32_t a0_0 = (int8_t)(ip_a0[0] << 4) >> 4;
                                int32_t a0_1 = ip_a0[0] >> 4;
                                int32_t a1_0 = (int8_t)(ip_a1[0] << 4) >> 4;
                                int32_t a1_1 = ip_a1[0] >> 4;
                                int32_t b0_0 = (int8_t)ip_b0[0];
                                int32_t b0_1 = (int8_t)ip_b0[1];
                                int32_t b1_0 = (int8_t)ip_b1[0];
                                int32_t b1_1 = (int8_t)ip_b1[1];

                                ch_0_out_0 += a0_0 * b0_0 + a0_1 * b0_1;
                                ch_0_out_1 += a0_0 * b1_0 + a0_1 * b1_1;
                                ch_1_out_0 += a1_0 * b0_0 + a1_1 * b0_1;
                                ch_1_out_1 += a1_0 * b1_0 + a1_1 * b1_1;
                                wsum_0 += a0_0 + a0_1;
                                wsum_1 += a1_0 + a1_1;
                            }

                            ch_0_out_0 += input_offset * wsum_0;
                            ch_0_out_1 += input_offset * wsum_0;
                            ch_1_out_0 += input_offset * wsum_1;
                            ch_1_out_1 += input_offset * wsum_1;

                            ch_0_out_0 = riscv_nn_requantize(ch_0_out_0, *mult, *shift);
                            ch_0_out_0 += out_offset;
                            ch_0_out_0 = MAX(ch_0_out_0, out_activation_min);
                            ch_0_out_0 = MIN(ch_0_out_0, out_activation_max);
                            *out_0++ = (int8_t)ch_0_out_0;

                            ch_0_out_1 = riscv_nn_requantize(ch_0_out_1, *mult, *shift);
                            ch_0_out_1 += out_offset;
                            ch_0_out_1 = MAX(ch_0_out_1, out_activation_min);
                            ch_0_out_1 = MIN(ch_0_out_1, out_activation_max);
                            *out_1++ = (int8_t)ch_0_out_1;
                            mult++;
                            shift++;

                            ch_1_out_0 = riscv_nn_requantize(ch_1_out_0, *mult, *shift);
                            ch_1_out_0 += out_offset;
                            ch_1_out_0 = MAX(ch_1_out_0, out_activation_min);
                            ch_1_out_0 = MIN(ch_1_out_0, out_activation_max);
                            *out_0++ = (int8_t)ch_1_out_0;

                            ch_1_out_1 = riscv_nn_requantize(ch_1_out_1, *mult, *shift);
                            ch_1_out_1 += out_offset;
                            ch_1_out_1 = MAX(ch_1_out_1, out_activation_min);
                            ch_1_out_1 = MIN(ch_1_out_1, out_activation_max);
                            *out_1++ = (int8_t)ch_1_out_1;
                            mult++;
                            shift++;

                            filter_ptr += rhs_cols;
                            row_count--;
                        }

                        if (output_ch & 1)
                        {
                            const int8_t *ip_a0 = filter_ptr;
                            const int8_t *ip_b0 = im2col_buf_start;
                            const int8_t *ip_b1 = im2col_buf_start + rhs_cols;

                            int32_t ch_0_out_0 = 0;
                            int32_t ch_0_out_1 = 0;
                            int32_t wsum_0 = 0;

                            if (bias)
                            {
                                ch_0_out_0 = *bias;
                                ch_0_out_1 = *bias++;
                            }

                            int32_t col_count = col_loop_cnt;
                            while (col_count)
                            {
                                int32_t a0 = read_s4x4_to_s8x4_packed(ip_a0);
                                ip_a0 += 2;
                                int32_t b0 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b0);
                                int32_t b1 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b1);

                                ch_0_out_0 = SMAQA(ch_0_out_0, a0, b0);
                                ch_0_out_1 = SMAQA(ch_0_out_1, a0, b1);
                                wsum_0 = SMAQA(wsum_0, a0, ones);
                                col_count--;
                            }

                            {
                                int32_t a0_0 = (int8_t)(ip_a0[0] << 4) >> 4;
                                int32_t a0_1 = ip_a0[0] >> 4;
                                int32_t b0_0 = (int8_t)ip_b0[0];
                                int32_t b0_1 = (int8_t)ip_b0[1];
                                int32_t b1_0 = (int8_t)ip_b1[0];
                                int32_t b1_1 = (int8_t)ip_b1[1];

                                ch_0_out_0 += a0_0 * b0_0 + a0_1 * b0_1;
                                ch_0_out_1 += a0_0 * b1_0 + a0_1 * b1_1;
                                wsum_0 += a0_0 + a0_1;
                            }

                            ch_0_out_0 += input_offset * wsum_0;
                            ch_0_out_1 += input_offset * wsum_0;

                            ch_0_out_0 = riscv_nn_requantize(ch_0_out_0, *mult, *shift);
                            ch_0_out_0 += out_offset;
                            ch_0_out_0 = MAX(ch_0_out_0, out_activation_min);
                            ch_0_out_0 = MIN(ch_0_out_0, out_activation_max);
                            *out_0++ = (int8_t)ch_0_out_0;

                            ch_0_out_1 = riscv_nn_requantize(ch_0_out_1, *mult, *shift);
                            ch_0_out_1 += out_offset;
                            ch_0_out_1 = MAX(ch_0_out_1, out_activation_min);
                            ch_0_out_1 = MIN(ch_0_out_1, out_activation_max);
                            *out_1++ = (int8_t)ch_0_out_1;
                        }

                        out += 2 * output_ch;
                        im2col_buf = im2col_buf_start;
                        lhs_rows = 0;
                    }
                }
            }

            if (lhs_rows != 0)
            {
                const int8_t *ip_a0 = packed_filter_data;
                const int32_t *bias = bias_data;
                const int32_t *mult = output_mult;
                const int32_t *shift = output_shift;

                for (int i = 0; i < output_ch; i++)
                {
                    int32_t sum = bias ? *bias++ : 0;
                    int32_t wsum = 0;
                    const int8_t *ip_b0 = im2col_buf_start;

                    int32_t col_count = col_loop_cnt;
                    while (col_count)
                    {
                        int32_t a0 = read_s4x4_to_s8x4_packed(ip_a0);
                        ip_a0 += 2;
                        int32_t b0 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b0);

                        sum = SMAQA(sum, a0, b0);
                        wsum = SMAQA(wsum, a0, ones);
                        col_count--;
                    }

                    {
                        int32_t a0_0 = (int8_t)(ip_a0[0] << 4) >> 4;
                        int32_t a0_1 = ip_a0[0] >> 4;
                        int32_t b0_0 = (int8_t)ip_b0[0];
                        int32_t b0_1 = (int8_t)ip_b0[1];
                        sum += a0_0 * b0_0 + a0_1 * b0_1;
                        wsum += a0_0 + a0_1;
                        ip_a0 += 1;
                    }

                    sum += input_offset * wsum;
                    sum = riscv_nn_requantize(sum, *mult++, *shift++);
                    sum += out_offset;
                    sum = MAX(sum, out_activation_min);
                    sum = MIN(sum, out_activation_max);
                    *out++ = (int8_t)sum;
                }
            }

            input_data += (input_x * input_y * input_ch);
            output_data += (output_x * output_y * output_ch);
        }

        return RISCV_XTSIS_NN_SUCCESS;
    }
    else
    {
        /* Odd rhs_cols: LNS/HNS alternation between output channels.
         * Pair (ch 2k, ch 2k+1) share boundary byte; ch 2k LNS, ch 2k+1 HNS.
         * Pair occupies rhs_cols bytes total. filter_ptr += rhs_cols per pair. */
        int8_t *const im2col_buf_start = (int8_t *)buffer_a;
        const int32_t ones = 0x01010101;
        const int32_t hns_byte_offset = rhs_cols >> 1;
        const int32_t col_loop_cnt = rhs_cols >> 2;
        const int32_t col_tail = rhs_cols & 3;  /* 1 or 3 */

        for (int i_batch = 0; i_batch < input_batches; i_batch++)
        {
            int8_t *im2col_buf = im2col_buf_start;
            int8_t *out = output_data;
            int32_t lhs_rows = 0;

            for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
            {
                for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
                {
                    const int32_t base_idx_x = stride_x * i_out_x - pad_x;
                    const int32_t base_idx_y = stride_y * i_out_y - pad_y;

                    for (int32_t i_ker_y = 0; i_ker_y < kernel_y; i_ker_y++)
                    {
                        for (int32_t i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
                        {
                            const int32_t k_y = base_idx_y + dilation_y * i_ker_y;
                            const int32_t k_x = base_idx_x + dilation_x * i_ker_x;

                            if (k_y < 0 || k_y >= input_y || k_x < 0 || k_x >= input_x)
                            {
                                riscv_memset_s8(im2col_buf, (int8_t)-input_offset, input_ch);
                            }
                            else
                            {
                                riscv_memcpy_s8(im2col_buf,
                                              input_data + (k_y * input_x + k_x) * input_ch,
                                              input_ch);
                            }
                            im2col_buf += input_ch;
                        }
                    }
                    lhs_rows++;

                    if (lhs_rows == 2)
                    {
                        const int8_t *filter_ptr = packed_filter_data;
                        int8_t *out_0 = out;
                        int8_t *out_1 = out + output_ch;
                        const int32_t *bias = bias_data;
                        const int32_t *mult = output_mult;
                        const int32_t *shift = output_shift;

                        uint16_t row_count = output_ch >> 1;
                        while (row_count)
                        {
                            const int8_t *ip_a0 = filter_ptr;                      /* LNS */
                            const int8_t *ip_a1 = filter_ptr + hns_byte_offset;    /* HNS */
                            const int8_t *ip_b0 = im2col_buf_start;
                            const int8_t *ip_b1 = im2col_buf_start + rhs_cols;

                            int32_t ch_0_out_0 = 0;
                            int32_t ch_0_out_1 = 0;
                            int32_t ch_1_out_0 = 0;
                            int32_t ch_1_out_1 = 0;
                            int32_t wsum_0 = 0;
                            int32_t wsum_1 = 0;

                            if (bias)
                            {
                                ch_0_out_0 = *bias;
                                ch_0_out_1 = *bias++;
                                ch_1_out_0 = *bias;
                                ch_1_out_1 = *bias++;
                            }

                            int32_t col_count = col_loop_cnt;
                            while (col_count)
                            {
                                int32_t a0 = read_s4x4_to_s8x4_packed(ip_a0);
                                int32_t a1 = read_s4x4_to_s8x4_packed_hi_start(ip_a1);
                                ip_a0 += 2;
                                ip_a1 += 2;
                                int32_t b0 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b0);
                                int32_t b1 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b1);

                                ch_0_out_0 = SMAQA(ch_0_out_0, a0, b0);
                                ch_0_out_1 = SMAQA(ch_0_out_1, a0, b1);
                                ch_1_out_0 = SMAQA(ch_1_out_0, a1, b0);
                                ch_1_out_1 = SMAQA(ch_1_out_1, a1, b1);
                                wsum_0 = SMAQA(wsum_0, a0, ones);
                                wsum_1 = SMAQA(wsum_1, a1, ones);
                                col_count--;
                            }

                            if (col_tail == 1)
                            {
                                /* LNS: 1 weight at ip_a0[0] low; HNS: 1 weight at ip_a1[0] high */
                                int32_t a0 = (int8_t)(ip_a0[0] << 4) >> 4;
                                int32_t a1 = ip_a1[0] >> 4;
                                int32_t b0 = (int8_t)ip_b0[0];
                                int32_t b1 = (int8_t)ip_b1[0];

                                ch_0_out_0 += a0 * b0;
                                ch_0_out_1 += a0 * b1;
                                ch_1_out_0 += a1 * b0;
                                ch_1_out_1 += a1 * b1;
                                wsum_0 += a0;
                                wsum_1 += a1;
                            }
                            else  /* col_tail == 3 */
                            {
                                int32_t a0_0 = (int8_t)(ip_a0[0] << 4) >> 4;
                                int32_t a0_1 = ip_a0[0] >> 4;
                                int32_t a0_2 = (int8_t)(ip_a0[1] << 4) >> 4;
                                int32_t a1_0 = ip_a1[0] >> 4;
                                int32_t a1_1 = (int8_t)(ip_a1[1] << 4) >> 4;
                                int32_t a1_2 = ip_a1[1] >> 4;

                                int32_t b0_0 = (int8_t)ip_b0[0];
                                int32_t b0_1 = (int8_t)ip_b0[1];
                                int32_t b0_2 = (int8_t)ip_b0[2];
                                int32_t b1_0 = (int8_t)ip_b1[0];
                                int32_t b1_1 = (int8_t)ip_b1[1];
                                int32_t b1_2 = (int8_t)ip_b1[2];

                                ch_0_out_0 += a0_0 * b0_0 + a0_1 * b0_1 + a0_2 * b0_2;
                                ch_0_out_1 += a0_0 * b1_0 + a0_1 * b1_1 + a0_2 * b1_2;
                                ch_1_out_0 += a1_0 * b0_0 + a1_1 * b0_1 + a1_2 * b0_2;
                                ch_1_out_1 += a1_0 * b1_0 + a1_1 * b1_1 + a1_2 * b1_2;
                                wsum_0 += a0_0 + a0_1 + a0_2;
                                wsum_1 += a1_0 + a1_1 + a1_2;
                            }

                            ch_0_out_0 += input_offset * wsum_0;
                            ch_0_out_1 += input_offset * wsum_0;
                            ch_1_out_0 += input_offset * wsum_1;
                            ch_1_out_1 += input_offset * wsum_1;

                            ch_0_out_0 = riscv_nn_requantize(ch_0_out_0, *mult, *shift);
                            ch_0_out_0 += out_offset;
                            ch_0_out_0 = MAX(ch_0_out_0, out_activation_min);
                            ch_0_out_0 = MIN(ch_0_out_0, out_activation_max);
                            *out_0++ = (int8_t)ch_0_out_0;

                            ch_0_out_1 = riscv_nn_requantize(ch_0_out_1, *mult, *shift);
                            ch_0_out_1 += out_offset;
                            ch_0_out_1 = MAX(ch_0_out_1, out_activation_min);
                            ch_0_out_1 = MIN(ch_0_out_1, out_activation_max);
                            *out_1++ = (int8_t)ch_0_out_1;
                            mult++;
                            shift++;

                            ch_1_out_0 = riscv_nn_requantize(ch_1_out_0, *mult, *shift);
                            ch_1_out_0 += out_offset;
                            ch_1_out_0 = MAX(ch_1_out_0, out_activation_min);
                            ch_1_out_0 = MIN(ch_1_out_0, out_activation_max);
                            *out_0++ = (int8_t)ch_1_out_0;

                            ch_1_out_1 = riscv_nn_requantize(ch_1_out_1, *mult, *shift);
                            ch_1_out_1 += out_offset;
                            ch_1_out_1 = MAX(ch_1_out_1, out_activation_min);
                            ch_1_out_1 = MIN(ch_1_out_1, out_activation_max);
                            *out_1++ = (int8_t)ch_1_out_1;
                            mult++;
                            shift++;

                            filter_ptr += rhs_cols;  /* pair occupies rhs_cols bytes */
                            row_count--;
                        }

                        /* Odd output_ch: last single channel is always LNS */
                        if (output_ch & 1)
                        {
                            const int8_t *ip_a0 = filter_ptr;
                            const int8_t *ip_b0 = im2col_buf_start;
                            const int8_t *ip_b1 = im2col_buf_start + rhs_cols;

                            int32_t ch_0_out_0 = 0;
                            int32_t ch_0_out_1 = 0;
                            int32_t wsum_0 = 0;

                            if (bias)
                            {
                                ch_0_out_0 = *bias;
                                ch_0_out_1 = *bias++;
                            }

                            int32_t col_count = col_loop_cnt;
                            while (col_count)
                            {
                                int32_t a0 = read_s4x4_to_s8x4_packed(ip_a0);
                                ip_a0 += 2;
                                int32_t b0 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b0);
                                int32_t b1 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b1);

                                ch_0_out_0 = SMAQA(ch_0_out_0, a0, b0);
                                ch_0_out_1 = SMAQA(ch_0_out_1, a0, b1);
                                wsum_0 = SMAQA(wsum_0, a0, ones);
                                col_count--;
                            }

                            if (col_tail == 1)
                            {
                                int32_t a0 = (int8_t)(ip_a0[0] << 4) >> 4;
                                int32_t b0 = (int8_t)ip_b0[0];
                                int32_t b1 = (int8_t)ip_b1[0];

                                ch_0_out_0 += a0 * b0;
                                ch_0_out_1 += a0 * b1;
                                wsum_0 += a0;
                            }
                            else
                            {
                                int32_t a0_0 = (int8_t)(ip_a0[0] << 4) >> 4;
                                int32_t a0_1 = ip_a0[0] >> 4;
                                int32_t a0_2 = (int8_t)(ip_a0[1] << 4) >> 4;

                                int32_t b0_0 = (int8_t)ip_b0[0];
                                int32_t b0_1 = (int8_t)ip_b0[1];
                                int32_t b0_2 = (int8_t)ip_b0[2];
                                int32_t b1_0 = (int8_t)ip_b1[0];
                                int32_t b1_1 = (int8_t)ip_b1[1];
                                int32_t b1_2 = (int8_t)ip_b1[2];

                                ch_0_out_0 += a0_0 * b0_0 + a0_1 * b0_1 + a0_2 * b0_2;
                                ch_0_out_1 += a0_0 * b1_0 + a0_1 * b1_1 + a0_2 * b1_2;
                                wsum_0 += a0_0 + a0_1 + a0_2;
                            }

                            ch_0_out_0 += input_offset * wsum_0;
                            ch_0_out_1 += input_offset * wsum_0;

                            ch_0_out_0 = riscv_nn_requantize(ch_0_out_0, *mult, *shift);
                            ch_0_out_0 += out_offset;
                            ch_0_out_0 = MAX(ch_0_out_0, out_activation_min);
                            ch_0_out_0 = MIN(ch_0_out_0, out_activation_max);
                            *out_0++ = (int8_t)ch_0_out_0;

                            ch_0_out_1 = riscv_nn_requantize(ch_0_out_1, *mult, *shift);
                            ch_0_out_1 += out_offset;
                            ch_0_out_1 = MAX(ch_0_out_1, out_activation_min);
                            ch_0_out_1 = MIN(ch_0_out_1, out_activation_max);
                            *out_1++ = (int8_t)ch_0_out_1;
                        }

                        out += 2 * output_ch;
                        im2col_buf = im2col_buf_start;
                        lhs_rows = 0;
                    }
                }
            }

            /* Leftover single output position: iterate channels in pairs (LNS+HNS) */
            if (lhs_rows != 0)
            {
                const int8_t *filter_ptr = packed_filter_data;
                const int32_t *bias = bias_data;
                const int32_t *mult = output_mult;
                const int32_t *shift = output_shift;

                int ch = 0;
                while (ch + 1 < output_ch)
                {
                    const int8_t *ip_a0 = filter_ptr;
                    const int8_t *ip_a1 = filter_ptr + hns_byte_offset;
                    const int8_t *ip_b0 = im2col_buf_start;

                    int32_t sum_0 = bias ? *bias++ : 0;
                    int32_t sum_1 = bias ? *bias++ : 0;
                    int32_t wsum_0 = 0;
                    int32_t wsum_1 = 0;

                    int32_t col_count = col_loop_cnt;
                    while (col_count)
                    {
                        int32_t a0 = read_s4x4_to_s8x4_packed(ip_a0);
                        int32_t a1 = read_s4x4_to_s8x4_packed_hi_start(ip_a1);
                        ip_a0 += 2;
                        ip_a1 += 2;
                        int32_t b0 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b0);

                        sum_0 = SMAQA(sum_0, a0, b0);
                        sum_1 = SMAQA(sum_1, a1, b0);
                        wsum_0 = SMAQA(wsum_0, a0, ones);
                        wsum_1 = SMAQA(wsum_1, a1, ones);
                        col_count--;
                    }

                    if (col_tail == 1)
                    {
                        int32_t a0 = (int8_t)(ip_a0[0] << 4) >> 4;
                        int32_t a1 = ip_a1[0] >> 4;
                        int32_t b0 = (int8_t)ip_b0[0];
                        sum_0 += a0 * b0;
                        sum_1 += a1 * b0;
                        wsum_0 += a0;
                        wsum_1 += a1;
                    }
                    else
                    {
                        int32_t a0_0 = (int8_t)(ip_a0[0] << 4) >> 4;
                        int32_t a0_1 = ip_a0[0] >> 4;
                        int32_t a0_2 = (int8_t)(ip_a0[1] << 4) >> 4;
                        int32_t a1_0 = ip_a1[0] >> 4;
                        int32_t a1_1 = (int8_t)(ip_a1[1] << 4) >> 4;
                        int32_t a1_2 = ip_a1[1] >> 4;

                        int32_t b0_0 = (int8_t)ip_b0[0];
                        int32_t b0_1 = (int8_t)ip_b0[1];
                        int32_t b0_2 = (int8_t)ip_b0[2];

                        sum_0 += a0_0 * b0_0 + a0_1 * b0_1 + a0_2 * b0_2;
                        sum_1 += a1_0 * b0_0 + a1_1 * b0_1 + a1_2 * b0_2;
                        wsum_0 += a0_0 + a0_1 + a0_2;
                        wsum_1 += a1_0 + a1_1 + a1_2;
                    }

                    sum_0 += input_offset * wsum_0;
                    sum_1 += input_offset * wsum_1;

                    sum_0 = riscv_nn_requantize(sum_0, *mult++, *shift++);
                    sum_0 += out_offset;
                    sum_0 = MAX(sum_0, out_activation_min);
                    sum_0 = MIN(sum_0, out_activation_max);
                    *out++ = (int8_t)sum_0;

                    sum_1 = riscv_nn_requantize(sum_1, *mult++, *shift++);
                    sum_1 += out_offset;
                    sum_1 = MAX(sum_1, out_activation_min);
                    sum_1 = MIN(sum_1, out_activation_max);
                    *out++ = (int8_t)sum_1;

                    filter_ptr += rhs_cols;
                    ch += 2;
                }

                /* Last odd channel (LNS) */
                if (ch < output_ch)
                {
                    const int8_t *ip_a0 = filter_ptr;
                    const int8_t *ip_b0 = im2col_buf_start;

                    int32_t sum = bias ? *bias++ : 0;
                    int32_t wsum = 0;

                    int32_t col_count = col_loop_cnt;
                    while (col_count)
                    {
                        int32_t a0 = read_s4x4_to_s8x4_packed(ip_a0);
                        ip_a0 += 2;
                        int32_t b0 = riscv_nn_read_s8x4_ia((const int8_t **)&ip_b0);

                        sum = SMAQA(sum, a0, b0);
                        wsum = SMAQA(wsum, a0, ones);
                        col_count--;
                    }

                    if (col_tail == 1)
                    {
                        int32_t a0 = (int8_t)(ip_a0[0] << 4) >> 4;
                        int32_t b0 = (int8_t)ip_b0[0];
                        sum += a0 * b0;
                        wsum += a0;
                    }
                    else
                    {
                        int32_t a0_0 = (int8_t)(ip_a0[0] << 4) >> 4;
                        int32_t a0_1 = ip_a0[0] >> 4;
                        int32_t a0_2 = (int8_t)(ip_a0[1] << 4) >> 4;
                        int32_t b0_0 = (int8_t)ip_b0[0];
                        int32_t b0_1 = (int8_t)ip_b0[1];
                        int32_t b0_2 = (int8_t)ip_b0[2];
                        sum += a0_0 * b0_0 + a0_1 * b0_1 + a0_2 * b0_2;
                        wsum += a0_0 + a0_1 + a0_2;
                    }

                    sum += input_offset * wsum;
                    sum = riscv_nn_requantize(sum, *mult++, *shift++);
                    sum += out_offset;
                    sum = MAX(sum, out_activation_min);
                    sum = MIN(sum, out_activation_max);
                    *out++ = (int8_t)sum;
                }
            }

            input_data += (input_x * input_y * input_ch);
            output_data += (output_x * output_y * output_ch);
        }

        return RISCV_XTSIS_NN_SUCCESS;
    }
#endif

    int i_batch;
    for (i_batch = 0; i_batch < input_batches; i_batch++)
    {
        int16_t *two_column_buf = buffer_a;
        int8_t *out = output_data;
        int32_t lhs_rows = 0;

        /* This part implements the im2col function */
        for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
        {
            for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
            {
                const int32_t base_idx_x = stride_x * i_out_x - pad_x;
                const int32_t base_idx_y = stride_y * i_out_y - pad_y;

                for (int32_t i_ker_y = 0; i_ker_y < kernel_y; i_ker_y++)
                {
                    for (int32_t i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
                    {
                        const int32_t k_y = base_idx_y + dilation_y * i_ker_y;
                        const int32_t k_x = base_idx_x + dilation_x * i_ker_x;

                        if (k_y < 0 || k_y >= input_y || k_x < 0 || k_x >= input_x)
                        {
                            /* Filling 0 for out-of-bound paddings */
                            memset(two_column_buf, 0, sizeof(int16_t) * input_ch);
                        }
                        else
                        {
                            /* Copying the pixel data to column */
                            riscv_q7_to_q15_with_offset(
                                input_data + (k_y * input_x + k_x) * input_ch, two_column_buf, input_ch, input_offset);
                        }
                        two_column_buf += input_ch;
                    }
                }
                lhs_rows++;
                /* Computation is filed for every 2 columns */
                if (lhs_rows == 2)
                {
                    out = riscv_nn_mat_mult_kernel_s4_s16(packed_filter_data,
                                                        buffer_a,
                                                        output_ch,
                                                        output_shift,
                                                        output_mult,
                                                        out_offset,
                                                        out_activation_min,
                                                        out_activation_max,
                                                        rhs_cols,
                                                        bias_data,
                                                        out);

                    /* counter reset */
                    two_column_buf = buffer_a;
                    lhs_rows = 0;
                }
            }

            if (out == NULL)
            {
                return RISCV_XTSIS_NN_NO_IMPL_ERROR;
            }
        }

        /* Handle left over columns */
        if (lhs_rows != 0)
        {
            const int8_t *ker_a_ptr = packed_filter_data;
            int i;
            int8_t spilled_ker_a = 0;
            for (i = 0; i < output_ch; i++)
            {
                /* Load the accumulator with bias first */
                int32_t sum = 0;
                if (bias_data)
                {
                    sum = bias_data[i];
                }

                const int16_t *ip_as_col = buffer_a;

                if (rhs_cols % 2 && (i % 2))
                {
                    int16_t ip_b0 = *ip_as_col++;
                    sum += spilled_ker_a * ip_b0;
                }

    #if defined(RISCV_MATH_DSP)
                /* 4 multiply and accumulates are done in one loop. */
                uint16_t col_count = rhs_cols / 4;
                while (col_count)
                {
                    int32_t ker_a1, ker_a2;
                    int32_t ip_b1, ip_b2;

                    read_and_pad_s4_ordered(ker_a_ptr, &ker_a1, &ker_a2);
                    ker_a_ptr += 2;
                    ip_b1 = riscv_nn_read_q15x2_ia(&ip_as_col);
                    sum = SMLAD(ker_a1, ip_b1, sum);
                    ip_b2 = riscv_nn_read_q15x2_ia(&ip_as_col);
                    sum = SMLAD(ker_a2, ip_b2, sum);

                    col_count--;
                }
                col_count = (rhs_cols & 0x3) >> 1;
    #else
                uint16_t col_count = rhs_cols >> 1;
    #endif

                while (col_count)
                {
                    int8_t ker_a0 = (int8_t)(*ker_a_ptr << 4) >> 4;
                    int8_t ker_a1 = *ker_a_ptr >> 4;
                    ker_a_ptr++;

                    int16_t ip_b0 = *ip_as_col++;
                    sum += ker_a0 * ip_b0;

                    ip_b0 = *ip_as_col++;
                    sum += ker_a1 * ip_b0;

                    col_count--;
                }

                if (rhs_cols % 2 && !(i % 2))
                {
                    int8_t ker_a0 = (int8_t)(*ker_a_ptr << 4) >> 4;
                    spilled_ker_a = *ker_a_ptr >> 4;
                    ker_a_ptr++;
                    int16_t ip_b0 = *ip_as_col;

                    sum += ker_a0 * ip_b0;
                }

                sum = riscv_nn_requantize(sum, output_mult[i], output_shift[i]);
                sum += out_offset;
                sum = MAX(sum, out_activation_min);
                sum = MIN(sum, out_activation_max);
                *out++ = (int8_t)sum;
            }
        }
        /* Advance to the next batch */
        input_data += (input_x * input_y * input_ch);
        output_data += (output_x * output_y * output_ch);
    }

    /* Return to application */
    return RISCV_XTSIS_NN_SUCCESS;
}

/**
 * @} end of NNConv group
 */
