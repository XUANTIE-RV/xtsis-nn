/*
 * SPDX-FileCopyrightText: Copyright 2010-2019, 2022 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        riscv_relu6_s8.c
 * Description:  Basic s8 version of ReLU6
 *
 * $Date:        26 March 2026
 * $Revision:    V.1.2.0
 *
 * Target :  RISC-V Architecture
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"

/**
 *  @ingroup Public
 */

/**
 * @addtogroup Acti
 * @{
 */

/*
 *  Basic ReLU6 function
 *
 * Refer to header file for details.
 *
 */

void riscv_relu6_s8(int8_t *data, uint16_t size)
{
#if defined(RISCV_MATH_DSP)
    uint16_t i = size >> 2;
    int8_t *input = data;
    int8_t *output = data;
    int32_t in;
    const uint32_t relu6_max = 0x06060606U;

    while (i)
    {
        in = riscv_nn_read_s8x4_ia((const int8_t **)&input);
        in = (int32_t)UCLIP8((uint32_t)in, 3U);
        riscv_nn_write_s8x4_ia(&output, (int32_t)UMIN8((uint32_t)in, relu6_max));
        i--;
    }

    i = size & 0x3;
    while (i)
    {
        int32_t ip = *input;

        ip = MAX(ip, 0);
        *input = MIN(ip, 6);
        input++;
        i--;
    }
#else
    int32_t i;

    for (i = 0; i < size; i++)
    {
        int32_t ip = data[i];

        ip = MAX(ip, 0);
        data[i] = MIN(ip, 6);
    }
#endif
}

/**
 * @} end of Acti group
 */
