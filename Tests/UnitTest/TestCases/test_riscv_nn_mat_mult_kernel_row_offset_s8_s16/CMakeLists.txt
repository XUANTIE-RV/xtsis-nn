#
# SPDX-FileCopyrightText: Copyright 2010-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-FileCopyrightText: Copyright 2024-2026 C-SKY Microsystems Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the License); you may
# not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an AS IS BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

add_xtsis_nn_unit_test_executable(test_riscv_nn_mat_mult_kernel_row_offset_s8_s16)

target_sources(test_riscv_nn_mat_mult_kernel_row_offset_s8_s16 PRIVATE
    Unity/unity_test_riscv_nn_mat_mult_kernel_row_offset_s8_s16.c
    Unity/TestRunner/unity_test_riscv_nn_mat_mult_kernel_row_offset_s8_s16_runner.c)
