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
 * Project:      CMSIS NN Library
 * Title:        riscv_depthwise_conv_get_buffer_sizes_s4.c
 * Description:  Collection of get buffer size functions for the various s4 depthwise convolution layer functions.
 *
 * $Date:               23 April 2026
 * $Revision:    V.1.2.0
 *
 * Target :  RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"

/**
 *  @ingroup NNConv
 */

/**
 * @addtogroup GetBufferSizeNNConv
 * @{
 */

int32_t riscv_depthwise_conv_s4_opt_get_buffer_size(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims)
{
#if defined(RISCV_MATH_DSP)
    /* Round 9 SMAQA layout (riscv_depthwise_conv_s4_opt.c):
     *   col_cm:     num_cols * input_ch                       bytes (int8, channel-major im2col)
     *   kernel_cm:  ((num_cols * input_ch) + 3) & ~3          bytes (int8, channel-major pre-expanded,
     *                                                                rounded up for weight_sum alignment)
     *   weight_sum: input_ch * 4                              bytes (int32 per channel)
     * Total = col_cm + kernel_cm_aligned + weight_sum.
     * The kernel_cm tail is rounded up to 4 bytes so that weight_sum (int32_t*)
     * is always 4-byte aligned (matches opt.c's cm_tail_aligned calculation). */
    const int32_t num_cols = filter_dims->w * filter_dims->h;
    const int32_t ch = input_dims->c;
    const int32_t col_cm_bytes = num_cols * ch;
    const int32_t kernel_cm_bytes_aligned = (num_cols * ch + 3) & ~3;
    return col_cm_bytes + kernel_cm_bytes_aligned + 4 * ch;
#else
    /* Non-DSP build keeps the original int16 im2col buffer only. */
    return riscv_depthwise_conv_s8_opt_get_buffer_size_dsp(input_dims, filter_dims);
#endif
}

int32_t riscv_depthwise_conv_wrapper_s4_get_buffer_size(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                      const cmsis_nn_dims *input_dims,
                                                      const cmsis_nn_dims *filter_dims,
                                                      const cmsis_nn_dims *output_dims)
{
    int32_t size = 0;

    if (input_dims->c == output_dims->c && input_dims->n == 1 && dw_conv_params->dilation.w == 1 &&
        dw_conv_params->dilation.h == 1)
    {
        size = riscv_depthwise_conv_s4_opt_get_buffer_size(input_dims, filter_dims);
    }

    return size;
}

int32_t riscv_depthwise_conv_wrapper_s4_get_buffer_size_dsp(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const cmsis_nn_dims *output_dims)
{
    return riscv_depthwise_conv_wrapper_s4_get_buffer_size(dw_conv_params, input_dims, filter_dims, output_dims);
}

/**
 * @} end of GetBufferSizeNNConv group
 */
