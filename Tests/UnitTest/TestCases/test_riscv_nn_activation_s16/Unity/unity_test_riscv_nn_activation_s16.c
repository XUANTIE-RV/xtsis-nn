/*
 * SPDX-FileCopyrightText: Copyright 2010-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../test_riscv_nn_activation_s16.c"
#include "unity.h"

#ifdef USING_FVP_CORSTONE_300
extern void uart_init(void);
#endif

void setUp(void)
{
#ifdef USING_FVP_CORSTONE_300
    uart_init();
#endif
}

void tearDown(void) {}

void test_sigmoid_l0_riscv_nn_activation_s16(void) { sigmoid_l0_riscv_nn_activation_s16(); }

void test_sigmoid_l1_riscv_nn_activation_s16(void) { sigmoid_l1_riscv_nn_activation_s16(); }

void test_tanh_l0_riscv_nn_activation_s16(void) { tanh_l0_riscv_nn_activation_s16(); }

void test_tanh_lm1_riscv_nn_activation_s16(void) { tanh_lm1_riscv_nn_activation_s16(); }

void test_zero_length_riscv_nn_activation_s16(void) { zero_length_riscv_nn_activation_s16(); }
