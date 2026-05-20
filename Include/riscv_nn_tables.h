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
 * Project:      Embedded Neural Network Library
 * Title:        riscv_nn_tables.h
 * Description:  Extern declaration for NN tables
 *
 * $Date:        3 April 2026
 * $Revision:    V.2.2.0
 *
 * Target Processor:  RISC-V Cores
 * -------------------------------------------------------------------- */

#ifndef RISCV_NN_TABLES_H
#define RISCV_NN_TABLES_H

#include "riscv_nn_math_types.h"

/**
 * @brief tables for various activation functions
 *
 */

extern const uint16_t sigmoid_table_uint16[256];

#endif /* RISCV_NN_TABLES_H */
