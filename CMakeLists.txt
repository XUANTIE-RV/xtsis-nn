#
# SPDX-FileCopyrightText: Copyright 2010-2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

cmake_minimum_required(VERSION 3.15.6)
set(XTSIS_NN_OPTIMIZATION_LEVEL "-Ofast" CACHE STRING "Compiler optimization level.")

project(xtsis-nn)

add_library(xtsis-nn STATIC)

target_compile_options(xtsis-nn PRIVATE ${XTSIS_NN_OPTIMIZATION_LEVEL})

target_include_directories(xtsis-nn PUBLIC "Include")

add_subdirectory(Source)
