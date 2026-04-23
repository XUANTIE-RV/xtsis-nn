/*
 * SPDX-FileCopyrightText: Copyright 2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        riscv_depthwise_conv_get_buffer_sizes_s16.c
 * Description:  Collection of get buffer size functions for the various s16 convolution layer functions.
 *
 * $Date:        23 April 2026
 * $Revision:    V.1.2.0
 *
 * Target :  RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"

/**
 *  @ingroup NNconv
 */

/**
 * @addtogroup GetBufferSizeNNConv
 * @{
 */
__STATIC_INLINE int32_t riscv_depthwise_conv_fast_s16_get_buffer_size_dsp(const cmsis_nn_dims *input_dims,
                                                                        const cmsis_nn_dims *filter_dims)
{
    return input_dims->c * filter_dims->w * filter_dims->h * sizeof(int16_t);
}

__STATIC_INLINE int32_t
riscv_depthwise_conv_s16_get_buffer_size_dsp(const cmsis_nn_dw_conv_params *dw_conv_params,
                                             const cmsis_nn_dims *input_dims,
                                             const cmsis_nn_dims *filter_dims)
{
    /* Expanded output-channel-major im2col:
     *   kernel_y * kernel_x * (input_ch * ch_mult) * sizeof(int16_t) */
    return input_dims->c * dw_conv_params->ch_mult * filter_dims->w * filter_dims->h * (int32_t)sizeof(int16_t);
}

int32_t riscv_depthwise_conv_fast_s16_get_buffer_size(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims)
{
#if defined(RISCV_MATH_DSP)
    return riscv_depthwise_conv_fast_s16_get_buffer_size_dsp(input_dims, filter_dims);
#else
    (void)input_dims;
    (void)filter_dims;
    return 0;
#endif
}

int32_t riscv_depthwise_conv_wrapper_s16_get_buffer_size(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const cmsis_nn_dims *output_dims)
{
    (void)output_dims;

#if defined(RISCV_MATH_DSP)
    if (USE_FAST_DW_CONV_S16_FUNCTION(dw_conv_params, filter_dims, input_dims))
    {
        return riscv_depthwise_conv_fast_s16_get_buffer_size_dsp(input_dims, filter_dims);
    }
    return riscv_depthwise_conv_s16_get_buffer_size_dsp(dw_conv_params, input_dims, filter_dims);
#else
    (void)dw_conv_params;
    (void)input_dims;
    (void)filter_dims;
    return 0;
#endif
}

int32_t riscv_depthwise_conv_wrapper_s16_get_buffer_size_dsp(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                           const cmsis_nn_dims *input_dims,
                                                           const cmsis_nn_dims *filter_dims,
                                                           const cmsis_nn_dims *output_dims)
{
    (void)output_dims;

    if (USE_FAST_DW_CONV_S16_FUNCTION(dw_conv_params, filter_dims, input_dims))
    {
        return riscv_depthwise_conv_fast_s16_get_buffer_size_dsp(input_dims, filter_dims);
    }

    /* Non-fast path: when DSP is available the depthwise_conv_s16 function uses
     * an output-channel-major im2col buffer. */
    return riscv_depthwise_conv_s16_get_buffer_size_dsp(dw_conv_params, input_dims, filter_dims);
}

/**
 * @} end of GetBufferSizeNNConv group
 */
