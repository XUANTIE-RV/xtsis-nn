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
 * Project:      CMSIS NN Library
 * Title:        riscv_depthwise_conv_3x3_s8.c
 * Description:  Optimized s8 depthwise convolution function for channel
 *               multiplier of 1 and 3x3 kernel size.
 *
 * $Date:        31 March 2026
 * $Revision:    V.3.3.0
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
 * Optimized s8 depthwise convolution function with constraint that
 * in_channel == out_channel and kernel_x == kernel_y == 3 with pads at most 1
 *
 *  Refer prototype header file for details.
 *
 */

riscv_cmsis_nn_status riscv_depthwise_conv_3x3_s8(const cmsis_nn_context *ctx,
                                              const cmsis_nn_dw_conv_params *dw_conv_params,
                                              const cmsis_nn_per_channel_quant_params *quant_params,
                                              const cmsis_nn_dims *input_dims,
                                              const int8_t *input,
                                              const cmsis_nn_dims *filter_dims,
                                              const int8_t *kernel,
                                              const cmsis_nn_dims *bias_dims,
                                              const int32_t *bias,
                                              const cmsis_nn_dims *output_dims,
                                              int8_t *output)
{
    (void)bias_dims;

    const int32_t input_x = input_dims->w;
    const int32_t input_y = input_dims->h;
    const int32_t input_ch = input_dims->c;
    const int32_t output_ch = output_dims->c;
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

    /* Check input constraints input_ch == output_ch */
    if (input_ch != output_ch)
    {
        return RISCV_CMSIS_NN_ARG_ERROR;
    }
    /* Check input constraints pad_x <= 1 */
    if (pad_x > 1 || filter_dims->w != 3 || filter_dims->h != 3)
    {
        return RISCV_CMSIS_NN_ARG_ERROR;
    }

    /*
     * Pre-compute adjusted bias for interior positions (all 9 kernel weights active).
     * adjusted_bias[c] = bias[c] + input_offset * sum(kernel weights for channel c)
     *
     * This allows the interior MAC loop to skip the per-element input offset addition
     * (SADD16), since the offset contribution is folded into the bias term.
     * Falls back to the original code path when ctx->buf is NULL.
     */
    int32_t *adjusted_bias = (ctx->buf != NULL) ? (int32_t *)ctx->buf : NULL;
    if (adjusted_bias)
    {
        for (int32_t c = 0; c < input_ch; c++)
        {
            int32_t ksum = 0;
            const int8_t *kp = kernel + c;
            for (int32_t kh = 0; kh < 3; kh++)
            {
                ksum += kp[0] + kp[input_ch] + kp[input_ch << 1];
                kp += input_ch * 3;
            }
            adjusted_bias[c] = (bias ? bias[c] : 0) + input_offset * ksum;
        }
    }

    for (int32_t in_h = -pad_y, out_h = 0, out_idx = 0; out_h < output_y; in_h += stride_y, ++out_h)
    {
        const int32_t ker_h_start = MAX(0, -in_h);
        const int32_t ker_h_end = MIN(3, input_y - in_h);
        const int32_t is_interior_h = (ker_h_start == 0) && (ker_h_end == 3);

        for (int32_t in_w = -pad_x, out_w = 0; out_w < output_x; in_w += stride_x, ++out_w)
        {
            const int32_t ker_w_start = MAX(0, -in_w);
            const int32_t is_interior = is_interior_h && (ker_w_start == 0) && (in_w + 3 <= input_x);

            int32_t in_ch = 0;

            if (adjusted_bias && is_interior)
            {
                /* ---- INTERIOR PATH: no SADD16, no bounds checks ---- */
                for (; in_ch <= (input_ch - 4); in_ch += 4)
                {
                    int32_t out_buff0 = adjusted_bias[in_ch + 0];
                    int32_t out_buff1 = adjusted_bias[in_ch + 1];
                    int32_t out_buff2 = adjusted_bias[in_ch + 2];
                    int32_t out_buff3 = adjusted_bias[in_ch + 3];

                    const int8_t *input_ptr = input + in_h * (input_ch * input_x) + in_w * input_ch + in_ch;
                    const int8_t *kernel_ptr = kernel + in_ch;

#if defined(RISCV_MATH_DSP)
                    for (int32_t ker_h = 0; ker_h < 3; ++ker_h)
                    {
                        int32_t in_val, ker_val, in_01, in_23, ker_01, ker_23;

                        in_val = riscv_nn_read_s8x4(input_ptr);
                        ker_val = riscv_nn_read_s8x4(kernel_ptr);
                        ker_01 = SUNPKD810((uint32_t)ker_val);
                        ker_23 = SUNPKD832((uint32_t)ker_val);
                        in_01 = SUNPKD810((uint32_t)in_val);
                        in_23 = SUNPKD832((uint32_t)in_val);
                        out_buff0 = SMLABB(in_01, ker_01, out_buff0);
                        out_buff1 = SMLATT(in_01, ker_01, out_buff1);
                        out_buff2 = SMLABB(in_23, ker_23, out_buff2);
                        out_buff3 = SMLATT(in_23, ker_23, out_buff3);

                        in_val = riscv_nn_read_s8x4(input_ptr + input_ch);
                        ker_val = riscv_nn_read_s8x4(kernel_ptr + input_ch);
                        ker_01 = SUNPKD810((uint32_t)ker_val);
                        ker_23 = SUNPKD832((uint32_t)ker_val);
                        in_01 = SUNPKD810((uint32_t)in_val);
                        in_23 = SUNPKD832((uint32_t)in_val);
                        out_buff0 = SMLABB(in_01, ker_01, out_buff0);
                        out_buff1 = SMLATT(in_01, ker_01, out_buff1);
                        out_buff2 = SMLABB(in_23, ker_23, out_buff2);
                        out_buff3 = SMLATT(in_23, ker_23, out_buff3);

                        in_val = riscv_nn_read_s8x4(input_ptr + (input_ch << 1));
                        ker_val = riscv_nn_read_s8x4(kernel_ptr + (input_ch << 1));
                        ker_01 = SUNPKD810((uint32_t)ker_val);
                        ker_23 = SUNPKD832((uint32_t)ker_val);
                        in_01 = SUNPKD810((uint32_t)in_val);
                        in_23 = SUNPKD832((uint32_t)in_val);
                        out_buff0 = SMLABB(in_01, ker_01, out_buff0);
                        out_buff1 = SMLATT(in_01, ker_01, out_buff1);
                        out_buff2 = SMLABB(in_23, ker_23, out_buff2);
                        out_buff3 = SMLATT(in_23, ker_23, out_buff3);

                        input_ptr += (input_ch * input_x);
                        kernel_ptr += (input_ch * 3);
                    }
#else
                    for (int32_t ker_h = 0; ker_h < 3; ++ker_h)
                    {
                        int32_t in_val = riscv_nn_read_s8x4(input_ptr);
                        int32_t ker_val = riscv_nn_read_s8x4(kernel_ptr);
                        out_buff0 += (int8_t)in_val * (int8_t)ker_val;
                        out_buff1 += (int8_t)(in_val >> 8) * (int8_t)(ker_val >> 8);
                        out_buff2 += (int8_t)(in_val >> 16) * (int8_t)(ker_val >> 16);
                        out_buff3 += (int8_t)(in_val >> 24) * (int8_t)(ker_val >> 24);

                        in_val = riscv_nn_read_s8x4(input_ptr + input_ch);
                        ker_val = riscv_nn_read_s8x4(kernel_ptr + input_ch);
                        out_buff0 += (int8_t)in_val * (int8_t)ker_val;
                        out_buff1 += (int8_t)(in_val >> 8) * (int8_t)(ker_val >> 8);
                        out_buff2 += (int8_t)(in_val >> 16) * (int8_t)(ker_val >> 16);
                        out_buff3 += (int8_t)(in_val >> 24) * (int8_t)(ker_val >> 24);

                        in_val = riscv_nn_read_s8x4(input_ptr + (input_ch << 1));
                        ker_val = riscv_nn_read_s8x4(kernel_ptr + (input_ch << 1));
                        out_buff0 += (int8_t)in_val * (int8_t)ker_val;
                        out_buff1 += (int8_t)(in_val >> 8) * (int8_t)(ker_val >> 8);
                        out_buff2 += (int8_t)(in_val >> 16) * (int8_t)(ker_val >> 16);
                        out_buff3 += (int8_t)(in_val >> 24) * (int8_t)(ker_val >> 24);

                        input_ptr += (input_ch * input_x);
                        kernel_ptr += (input_ch * 3);
                    }
#endif

                    out_buff0 = riscv_nn_requantize(out_buff0, output_mult[in_ch + 0], output_shift[in_ch + 0]);
                    out_buff1 = riscv_nn_requantize(out_buff1, output_mult[in_ch + 1], output_shift[in_ch + 1]);
                    out_buff2 = riscv_nn_requantize(out_buff2, output_mult[in_ch + 2], output_shift[in_ch + 2]);
                    out_buff3 = riscv_nn_requantize(out_buff3, output_mult[in_ch + 3], output_shift[in_ch + 3]);

                    out_buff0 += output_offset;
                    out_buff1 += output_offset;
                    out_buff2 += output_offset;
                    out_buff3 += output_offset;

                    out_buff0 = MIN(MAX(out_buff0, output_activation_min), output_activation_max);
                    out_buff1 = MIN(MAX(out_buff1, output_activation_min), output_activation_max);
                    out_buff2 = MIN(MAX(out_buff2, output_activation_min), output_activation_max);
                    out_buff3 = MIN(MAX(out_buff3, output_activation_min), output_activation_max);

                    output[out_idx++] = (int8_t)out_buff0;
                    output[out_idx++] = (int8_t)out_buff1;
                    output[out_idx++] = (int8_t)out_buff2;
                    output[out_idx++] = (int8_t)out_buff3;
                }

                // Leftover channels (interior)
                for (; in_ch < input_ch; ++in_ch)
                {
                    int32_t out_buff = adjusted_bias[in_ch];

                    const int8_t *input_ptr = input + in_h * (input_ch * input_x) + in_w * input_ch + in_ch;
                    const int8_t *kernel_ptr = kernel + in_ch;

                    for (int32_t ker_h = 0; ker_h < 3; ++ker_h)
                    {
                        out_buff += *(input_ptr) * *(kernel_ptr);
                        out_buff += *(input_ptr + input_ch) * *(kernel_ptr + input_ch);
                        out_buff += *(input_ptr + (input_ch << 1)) * *(kernel_ptr + (input_ch << 1));

                        input_ptr += (input_ch * input_x);
                        kernel_ptr += (input_ch * 3);
                    }

                    out_buff = riscv_nn_requantize(out_buff, output_mult[in_ch], output_shift[in_ch]);
                    out_buff += output_offset;
                    out_buff = MIN(MAX(out_buff, output_activation_min), output_activation_max);
                    output[out_idx++] = (int8_t)out_buff;
                }
            }
            else
            {
                /* ---- EDGE PATH: original code with bounds checks and SADD16 ---- */
                const int32_t *bias_ptr = bias;

                for (; in_ch <= (input_ch - 4); in_ch += 4)
                {
                    int32_t out_buff0 = 0;
                    int32_t out_buff1 = 0;
                    int32_t out_buff2 = 0;
                    int32_t out_buff3 = 0;
                    if (bias_ptr)
                    {
                        out_buff0 = bias_ptr[in_ch + 0];
                        out_buff1 = bias_ptr[in_ch + 1];
                        out_buff2 = bias_ptr[in_ch + 2];
                        out_buff3 = bias_ptr[in_ch + 3];
                    }

                    const int8_t *input_ptr =
                        input + (in_h + ker_h_start) * (input_ch * input_x) + in_w * input_ch + in_ch;
                    const int8_t *kernel_ptr = kernel + ker_h_start * (input_ch * 3) + in_ch;
#if defined(RISCV_MATH_DSP)
                    const uint32_t lhs_offset_s16x2 = PKHBT(input_offset, input_offset, 16);

                    for (int32_t ker_h = ker_h_start; ker_h < ker_h_end; ++ker_h)
                    {
                        int32_t in_val = 0;
                        int32_t ker_val = 0;
                        int32_t in_01, in_23, ker_01, ker_23;

                        if (ker_w_start == 0)
                        {
                            in_val = riscv_nn_read_s8x4(input_ptr);
                            ker_val = riscv_nn_read_s8x4(kernel_ptr);

                            ker_01 = SUNPKD810((uint32_t)ker_val);
                            ker_23 = SUNPKD832((uint32_t)ker_val);
                            in_01 = SADD16(lhs_offset_s16x2, SUNPKD810((uint32_t)in_val));
                            in_23 = SADD16(lhs_offset_s16x2, SUNPKD832((uint32_t)in_val));

                            out_buff0 = SMLABB(in_01, ker_01, out_buff0);
                            out_buff1 = SMLATT(in_01, ker_01, out_buff1);
                            out_buff2 = SMLABB(in_23, ker_23, out_buff2);
                            out_buff3 = SMLATT(in_23, ker_23, out_buff3);
                        }

                        in_val = riscv_nn_read_s8x4(input_ptr + input_ch);
                        ker_val = riscv_nn_read_s8x4(kernel_ptr + input_ch);

                        ker_01 = SUNPKD810((uint32_t)ker_val);
                        ker_23 = SUNPKD832((uint32_t)ker_val);
                        in_01 = SADD16(lhs_offset_s16x2, SUNPKD810((uint32_t)in_val));
                        in_23 = SADD16(lhs_offset_s16x2, SUNPKD832((uint32_t)in_val));

                        out_buff0 = SMLABB(in_01, ker_01, out_buff0);
                        out_buff1 = SMLATT(in_01, ker_01, out_buff1);
                        out_buff2 = SMLABB(in_23, ker_23, out_buff2);
                        out_buff3 = SMLATT(in_23, ker_23, out_buff3);

                        if ((input_x - in_w) >= 3)
                        {
                            in_val = riscv_nn_read_s8x4(input_ptr + (input_ch << 1));
                            ker_val = riscv_nn_read_s8x4(kernel_ptr + (input_ch << 1));

                            ker_01 = SUNPKD810((uint32_t)ker_val);
                            ker_23 = SUNPKD832((uint32_t)ker_val);
                            in_01 = SADD16(lhs_offset_s16x2, SUNPKD810((uint32_t)in_val));
                            in_23 = SADD16(lhs_offset_s16x2, SUNPKD832((uint32_t)in_val));

                            out_buff0 = SMLABB(in_01, ker_01, out_buff0);
                            out_buff1 = SMLATT(in_01, ker_01, out_buff1);
                            out_buff2 = SMLABB(in_23, ker_23, out_buff2);
                            out_buff3 = SMLATT(in_23, ker_23, out_buff3);
                        }

                        input_ptr += (input_ch * input_x);
                        kernel_ptr += (input_ch * 3);
                    }

#else

                    for (int32_t ker_h = ker_h_start; ker_h < ker_h_end; ++ker_h)
                    {
                        int32_t in_val = 0;
                        int32_t ker_val = 0;

                        if (ker_w_start == 0)
                        {
                            in_val = riscv_nn_read_s8x4(input_ptr);
                            ker_val = riscv_nn_read_s8x4(kernel_ptr);
                            out_buff0 += ((int8_t)in_val + input_offset) * (int8_t)ker_val;
                            out_buff1 += ((int8_t)(in_val >> 8) + input_offset) * (int8_t)(ker_val >> 8);
                            out_buff2 += ((int8_t)(in_val >> 16) + input_offset) * (int8_t)(ker_val >> 16);
                            out_buff3 += ((int8_t)(in_val >> 24) + input_offset) * (int8_t)(ker_val >> 24);
                        }

                        in_val = riscv_nn_read_s8x4(input_ptr + input_ch);
                        ker_val = riscv_nn_read_s8x4(kernel_ptr + input_ch);

                        out_buff0 += ((int8_t)in_val + input_offset) * (int8_t)ker_val;
                        out_buff1 += ((int8_t)(in_val >> 8) + input_offset) * (int8_t)(ker_val >> 8);
                        out_buff2 += ((int8_t)(in_val >> 16) + input_offset) * (int8_t)(ker_val >> 16);
                        out_buff3 += ((int8_t)(in_val >> 24) + input_offset) * (int8_t)(ker_val >> 24);

                        if ((input_x - in_w) >= 3)
                        {
                            in_val = riscv_nn_read_s8x4(input_ptr + (input_ch << 1));
                            ker_val = riscv_nn_read_s8x4(kernel_ptr + (input_ch << 1));

                            out_buff0 += ((int8_t)in_val + input_offset) * (int8_t)ker_val;
                            out_buff1 += ((int8_t)(in_val >> 8) + input_offset) * (int8_t)(ker_val >> 8);
                            out_buff2 += ((int8_t)(in_val >> 16) + input_offset) * (int8_t)(ker_val >> 16);
                            out_buff3 += ((int8_t)(in_val >> 24) + input_offset) * (int8_t)(ker_val >> 24);
                        }

                        input_ptr += (input_ch * input_x);
                        kernel_ptr += (input_ch * 3);
                    }
#endif

                    out_buff0 = riscv_nn_requantize(out_buff0, output_mult[in_ch + 0], output_shift[in_ch + 0]);
                    out_buff1 = riscv_nn_requantize(out_buff1, output_mult[in_ch + 1], output_shift[in_ch + 1]);
                    out_buff2 = riscv_nn_requantize(out_buff2, output_mult[in_ch + 2], output_shift[in_ch + 2]);
                    out_buff3 = riscv_nn_requantize(out_buff3, output_mult[in_ch + 3], output_shift[in_ch + 3]);

                    out_buff0 += output_offset;
                    out_buff1 += output_offset;
                    out_buff2 += output_offset;
                    out_buff3 += output_offset;

                    out_buff0 = MIN(MAX(out_buff0, output_activation_min), output_activation_max);
                    out_buff1 = MIN(MAX(out_buff1, output_activation_min), output_activation_max);
                    out_buff2 = MIN(MAX(out_buff2, output_activation_min), output_activation_max);
                    out_buff3 = MIN(MAX(out_buff3, output_activation_min), output_activation_max);

                    output[out_idx++] = (int8_t)out_buff0;
                    output[out_idx++] = (int8_t)out_buff1;
                    output[out_idx++] = (int8_t)out_buff2;
                    output[out_idx++] = (int8_t)out_buff3;
                }

                // Leftover (edge)
                for (; in_ch < input_ch; ++in_ch)
                {
                    int32_t out_buff = 0;
                    if (bias)
                    {
                        out_buff = bias[in_ch];
                    }

                    const int8_t *input_ptr =
                        input + (in_h + ker_h_start) * (input_ch * input_x) + in_w * input_ch + in_ch;
                    const int8_t *kernel_ptr = kernel + ker_h_start * (input_ch * 3) + in_ch;

                    for (int32_t ker_h = ker_h_start; ker_h < ker_h_end; ++ker_h)
                    {
                        if (ker_w_start == 0)
                        {
                            out_buff += (*(input_ptr) + input_offset) * *(kernel_ptr);
                        }

                        out_buff += (*(input_ptr + input_ch) + input_offset) * *(kernel_ptr + input_ch);

                        if ((input_x - in_w) >= 3)
                        {
                            out_buff +=
                                (*(input_ptr + (input_ch << 1)) + input_offset) * *(kernel_ptr + (input_ch << 1));
                        }

                        input_ptr += (input_ch * input_x);
                        kernel_ptr += (input_ch * 3);
                    }

                    out_buff = riscv_nn_requantize(out_buff, output_mult[in_ch], output_shift[in_ch]);
                    out_buff += output_offset;
                    out_buff = MIN(MAX(out_buff, output_activation_min), output_activation_max);
                    output[out_idx++] = (int8_t)out_buff;
                }
            }
        }
    }

    /* Return to application */
    return RISCV_CMSIS_NN_SUCCESS;
}

/**
 * @} end of NNConv group
 */
