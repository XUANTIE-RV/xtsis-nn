#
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

project(xtsis_nn_benchmarks VERSION 0.0.1 LANGUAGES C ASM)

set(XTSIS_NN_PATH "</path/to/xtsis-nn>" CACHE PATH "Path to xtsis-nn repository root.")

add_compile_options(-fomit-frame-pointer
                    -Wno-redundant-decls)

if (${XTSIS_NN_PATH} STREQUAL "</path/to/xtsis-nn>")
  message(FATAL_ERROR "XTSIS_NN_PATH not set. Did you provide -DXTSIS_NN_PATH=<path/to/xtsis-nn>?")
endif()

# ---- RTOS/Baremetal build option ----
# When ON, each benchmark links with platform startup/retarget code and uses
# a linker script to produce a baremetal ELF (like ARM CMSIS-NN Corstone-300).
# When OFF (default), benchmarks are linked with -static for QEMU user-mode.
option(BUILD_RTOS "Build for RTOS/baremetal target (e.g., FPGA)" OFF)

set(PLATFORM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/Platform/D133CBS" CACHE PATH
    "Platform support directory (D133CBS or R1S3P5, contains startup.S, linker.ld, retarget.c)")

set(BENCH_UART_BASE "0x18710000" CACHE STRING
    "UART base address (D133CBS: 0x18710000, R1S3P5: 0x40015000)")

set(BENCH_UART_DIVISOR "" CACHE STRING
    "UART baud divisor override (default 20 in retarget.c). divisor = uart_clk / (16 * baud)")

# Build the functions to be benchmarked.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. xtsis-nn)
add_compile_options(${XTSIS_NN_OPTIMIZATION_LEVEL})

# Target for all benchmarks.
add_custom_target(xtsis_nn_benchmarks)

# Save project-level paths before entering functions (CMAKE_CURRENT_SOURCE_DIR
# inside a function resolves to the caller's directory, not the definer's).
set(BENCHMARK_TOP_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(UNITTEST_TESTCASES_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../UnitTest/TestCases)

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
endif()

# This function should be used instead of add_executable for benchmarks.
set_property(GLOBAL PROPERTY xtsis_nn_benchmark_executables)
function(add_xtsis_nn_benchmark_executable)
    get_property(tmp GLOBAL PROPERTY xtsis_nn_benchmark_executables)
    foreach(target ${ARGV})
        set(tmp "${tmp} ${target}")
        add_executable(${target})
        target_include_directories(${target} PRIVATE
            ${BENCHMARK_TOP_DIR}/BenchmarkCases
            ${UNITTEST_TESTCASES_DIR})
        add_dependencies(xtsis_nn_benchmarks ${target})
    endforeach()
    set_property(GLOBAL PROPERTY xtsis_nn_benchmark_executables "${tmp}")
endfunction(add_xtsis_nn_benchmark_executable)

add_subdirectory(BenchmarkCases/bench_softmax_s8)
add_subdirectory(BenchmarkCases/bench_avgpool_s8)
add_subdirectory(BenchmarkCases/bench_max_pool_s8)
add_subdirectory(BenchmarkCases/bench_lstm_unidirectional_s8)
add_subdirectory(BenchmarkCases/bench_svdf_s8)
add_subdirectory(BenchmarkCases/bench_elementwise_add_s8)
add_subdirectory(BenchmarkCases/bench_elementwise_mul_s8)
add_subdirectory(BenchmarkCases/bench_convolve_s16)
add_subdirectory(BenchmarkCases/bench_depthwise_conv_s16)
add_subdirectory(BenchmarkCases/bench_fully_connected_s16)
add_subdirectory(BenchmarkCases/bench_avgpool_s16)
add_subdirectory(BenchmarkCases/bench_max_pool_s16)
add_subdirectory(BenchmarkCases/bench_softmax_s16)
add_subdirectory(BenchmarkCases/bench_lstm_unidirectional_s16)
add_subdirectory(BenchmarkCases/bench_elementwise_add_s16)
add_subdirectory(BenchmarkCases/bench_elementwise_mul_s16)
add_subdirectory(BenchmarkCases/bench_nn_activation_s16)
add_subdirectory(BenchmarkCases/bench_convolve_s4)
add_subdirectory(BenchmarkCases/bench_depthwise_conv_s4)
add_subdirectory(BenchmarkCases/bench_fully_connected_s4)
add_subdirectory(BenchmarkCases/bench_batch_matmul_s8)
add_subdirectory(BenchmarkCases/bench_fully_connected_s8)
add_subdirectory(BenchmarkCases/bench_convolve_s8)
add_subdirectory(BenchmarkCases/bench_convolve_1x1_s8_fast)
add_subdirectory(BenchmarkCases/bench_convolve_1_x_n_s8)
add_subdirectory(BenchmarkCases/bench_transpose_conv_s8)
add_subdirectory(BenchmarkCases/bench_depthwise_conv_s8)
add_subdirectory(BenchmarkCases/bench_ds_cnn_s_s8)
add_subdirectory(BenchmarkCases/bench_relu_s8)
add_subdirectory(BenchmarkCases/bench_pad_s8)
add_subdirectory(BenchmarkCases/bench_reshape_s8)
add_subdirectory(BenchmarkCases/bench_transpose_s8)
add_subdirectory(BenchmarkCases/bench_concatenation_s8)
add_subdirectory(BenchmarkCases/bench_maximum_minimum_s8)
add_subdirectory(BenchmarkCases/bench_reverse_transpose_conv_s8)
add_subdirectory(BenchmarkCases/bench_svdf_state_s16_s8)

# Link common dependencies.
get_property(executables GLOBAL PROPERTY xtsis_nn_benchmark_executables)
string(REPLACE " " ";" xtsis_nn_benchmark_list_of_executables ${executables})
foreach(target ${xtsis_nn_benchmark_list_of_executables})
    target_link_libraries(${target} LINK_PUBLIC xtsis-nn)

    if(BUILD_RTOS)
        # -nostdlib: drop newlib entirely; retarget.c provides printf/malloc/memset
        # -lgcc: keep compiler runtime (division, 64-bit ops, etc.)
        target_link_libraries(${target} LINK_PUBLIC platform_support gcc)
        target_link_options(${target} PRIVATE
            -nostdlib
            -T${PLATFORM_LINKER_SCRIPT}
            -Wl,-Map=$<TARGET_FILE_DIR:${target}>/${target}.map)
    endif()
endforeach()
