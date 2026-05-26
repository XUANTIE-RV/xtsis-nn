#
# SPDX-FileCopyrightText: Copyright 2019-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

project(xtsis_nn_unit_tests VERSION 0.0.1 LANGUAGES C ASM)

set(XTSIS_NN_PATH "</path/to/xtsis-nn>" CACHE PATH "Path to xtsis-nn repository root.")

set(XTSIS_NN_OPTIMIZATION_LEVEL "-Ofast" CACHE STRING "Compiler optimization level.")

add_compile_options(-fomit-frame-pointer
                    -Werror
                    -Wimplicit-function-declaration
                    -Wunused-variable
                    -Wunused-function
                    -Wno-redundant-decls
                    -Wvla)

option(BUILD_XTSIS_NN_UNIT "If building the unit tests from another project, i.e. \
platform dependencies need to be provided externally." OFF)

# ---- RTOS/Baremetal build option ----
option(BUILD_RTOS "Build for RTOS/baremetal target (e.g., FPGA)" OFF)

set(PLATFORM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../BenchmarkTest/Platform/R1S3P5" CACHE PATH
    "Platform support directory (contains startup.S, linker.ld, retarget.c)")

set(BENCH_UART_BASE "0x40015000" CACHE STRING
    "UART base address (R1S3P5: 0x40015000)")

set(BENCH_UART_DIVISOR "" CACHE STRING
    "UART baud divisor override (default 11 in retarget.c)")

if (${XTSIS_NN_PATH} STREQUAL "</path/to/xtsis-nn>")
  message(FATAL_ERROR "XTSIS_NN_PATH not set. Did you provide -DXTSIS_NN_PATH=<path/to/xtsis-nn>?")
endif()

if(NOT BUILD_XTSIS_NN_UNIT)
    message(FATAL_ERROR "BUILD_XTSIS_NN_UNIT is not set. Did you provide -DBUILD_XTSIS_NN_UNIT=ON?")
endif()

# Build the functions to be tested.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. xtsis-nn)
add_compile_options(${XTSIS_NN_OPTIMIZATION_LEVEL})

# ---- Platform support library (RTOS mode only) ----
if(BUILD_RTOS)
    if(NOT EXISTS "${PLATFORM_DIR}/startup.S")
        message(FATAL_ERROR "Platform startup not found: ${PLATFORM_DIR}/startup.S\n"
                "Provide -DPLATFORM_DIR=<path> with startup.S, linker.ld, retarget.c")
    endif()

    add_library(platform_support STATIC
        ${PLATFORM_DIR}/startup.S
        ${PLATFORM_DIR}/retarget.c)
    target_compile_definitions(platform_support PRIVATE
        BENCH_UART_BASE=${BENCH_UART_BASE})
    if(NOT "${BENCH_UART_DIVISOR}" STREQUAL "")
        target_compile_definitions(platform_support PRIVATE
            BENCH_UART_DIVISOR=${BENCH_UART_DIVISOR})
    endif()

    set(PLATFORM_LINKER_SCRIPT "${PLATFORM_DIR}/linker.ld" CACHE FILEPATH
        "Linker script for baremetal target")

    # Disable setjmp/longjmp in Unity — retarget.c does not provide them and
    # we don't need TEST_PROTECT crash recovery on baremetal.
    add_compile_definitions(UNITY_EXCLUDE_SETJMP_H)
endif()

# Target for all unit tests.
add_custom_target(xtsis_nn_unit_tests)

# Enable CTest for running all tests via 'ctest'
enable_testing()

# This function should be used instead of add_executable.
set_property(GLOBAL PROPERTY xtsis_nn_unit_test_executables)
function(add_xtsis_nn_unit_test_executable)
    get_property(tmp GLOBAL PROPERTY xtsis_nn_unit_test_executables)
    foreach(target ${ARGV})
        set(tmp "${tmp} ${target}")
        add_executable(${target})
        add_dependencies(xtsis_nn_unit_tests ${target})
        add_test(NAME ${target} COMMAND ${target})
    endforeach()
    set_property(GLOBAL PROPERTY xtsis_nn_unit_test_executables "${tmp}")
endfunction(add_xtsis_nn_unit_test_executable)

add_subdirectory(TestCases/test_riscv_avgpool_s16)
add_subdirectory(TestCases/test_riscv_avgpool_s8)
add_subdirectory(TestCases/test_riscv_batch_matmul_s8)
add_subdirectory(TestCases/test_riscv_convolve_1x1_s8_fast)
add_subdirectory(TestCases/test_riscv_convolve_1x1_s4_fast)
add_subdirectory(TestCases/test_riscv_convolve_s16)
add_subdirectory(TestCases/test_riscv_convolve_s8)
add_subdirectory(TestCases/test_riscv_convolve_s4)
add_subdirectory(TestCases/test_riscv_convolve_1_x_n_s8)
add_subdirectory(TestCases/test_riscv_depthwise_conv_3x3_s8)
add_subdirectory(TestCases/test_riscv_depthwise_conv_fast_s16)
add_subdirectory(TestCases/test_riscv_depthwise_conv_s16)
add_subdirectory(TestCases/test_riscv_depthwise_conv_s4)
add_subdirectory(TestCases/test_riscv_depthwise_conv_s4_opt)
add_subdirectory(TestCases/test_riscv_depthwise_conv_s8)
add_subdirectory(TestCases/test_riscv_depthwise_conv_s8_opt)
if(NOT BUILD_RTOS)
    # These tests exceed R1S3P5 SRAM capacity (192KB ISRAM / 768KB DSRAM).
    add_subdirectory(TestCases/test_riscv_ds_cnn_l_s8)
    add_subdirectory(TestCases/test_riscv_batch_matmul_s16)
endif()
add_subdirectory(TestCases/test_riscv_ds_cnn_s_s8)
add_subdirectory(TestCases/test_riscv_concatenation_s8_x)
add_subdirectory(TestCases/test_riscv_concatenation_s8_y)
add_subdirectory(TestCases/test_riscv_concatenation_s8_z)
add_subdirectory(TestCases/test_riscv_concatenation_s8_w)
add_subdirectory(TestCases/test_riscv_elementwise_add_s16)
add_subdirectory(TestCases/test_riscv_elementwise_add_s8)
add_subdirectory(TestCases/test_riscv_elementwise_mul_acc_s16)
add_subdirectory(TestCases/test_riscv_elementwise_mul_s16)
add_subdirectory(TestCases/test_riscv_elementwise_mul_s16_batch_offset)
add_subdirectory(TestCases/test_riscv_elementwise_mul_s16_s8)
add_subdirectory(TestCases/test_riscv_elementwise_mul_s8)
add_subdirectory(TestCases/test_riscv_s8_to_s16_unordered_with_offset)
add_subdirectory(TestCases/test_riscv_nn_mat_mult_kernel_s8_s16)
add_subdirectory(TestCases/test_riscv_nn_mat_mult_kernel_row_offset_s8_s16)
add_subdirectory(TestCases/test_riscv_nn_mat_mult_kernel_s16)
add_subdirectory(TestCases/test_riscv_nn_mat_mult_nt_t_s8_s32)
add_subdirectory(TestCases/test_riscv_nn_mat_mult_nt_interleaved_t_even_s4)
add_subdirectory(TestCases/test_riscv_fully_connected_s16)
add_subdirectory(TestCases/test_riscv_fully_connected_s8)
add_subdirectory(TestCases/test_riscv_fully_connected_s4)
add_subdirectory(TestCases/test_riscv_grouped_convolve_s8)
add_subdirectory(TestCases/test_riscv_lstm_unidirectional_s8)
add_subdirectory(TestCases/test_riscv_lstm_unidirectional_s16)
add_subdirectory(TestCases/test_riscv_maximum_minimum_s8)
add_subdirectory(TestCases/test_riscv_max_pool_s16)
add_subdirectory(TestCases/test_riscv_max_pool_s8)
add_subdirectory(TestCases/test_riscv_pad_s8)
add_subdirectory(TestCases/test_riscv_reshape_s8)
add_subdirectory(TestCases/test_riscv_relu_q7)
add_subdirectory(TestCases/test_riscv_relu_q15)
add_subdirectory(TestCases/test_riscv_relu6_s8)
add_subdirectory(TestCases/test_riscv_nn_activation_s16)
add_subdirectory(TestCases/test_riscv_reverse_transpose_conv_s8)
add_subdirectory(TestCases/test_riscv_softmax_s16)
add_subdirectory(TestCases/test_riscv_softmax_s8)
add_subdirectory(TestCases/test_riscv_softmax_s8_s16)
add_subdirectory(TestCases/test_riscv_svdf_s8)
add_subdirectory(TestCases/test_riscv_svdf_state_s16_s8)
add_subdirectory(TestCases/test_riscv_transpose_conv_s8)
add_subdirectory(TestCases/test_riscv_transpose_s8)

set(MAKE_CMD "python3")
set(MAKE_CMD_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/unittest_targets.py")
set(MAKE_CMD_SCRIPT_OPTION "--download-and-generate-test-runners")
MESSAGE(STATUS "Downloading Unity and generating test runners for xtsis-nn unit tests if needed..")
execute_process(COMMAND ${MAKE_CMD} ${MAKE_CMD_SCRIPT} ${MAKE_CMD_SCRIPT_OPTION}
                        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_subdirectory(Unity)

# Link common dependencies.
get_property(executables GLOBAL PROPERTY xtsis_nn_unit_test_executables)
string(REPLACE " " ";" xtsis_nn_unit_test_list_of_executables ${executables})
foreach(target ${xtsis_nn_unit_test_list_of_executables})
    target_link_libraries(${target} LINK_PUBLIC unity)
    target_link_libraries(${target} LINK_PUBLIC xtsis-nn)

    if(BUILD_RTOS)
        target_link_libraries(${target} LINK_PUBLIC platform_support gcc)
        target_link_options(${target} PRIVATE
            -nostdlib
            -T${PLATFORM_LINKER_SCRIPT}
            -Wl,-Map=$<TARGET_FILE_DIR:${target}>/${target}.map)
    endif()
endforeach()
