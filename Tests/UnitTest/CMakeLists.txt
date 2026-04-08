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

project(cmsis_nn_unit_tests VERSION 0.0.1)

set(CMSIS_PATH "</path/to/CMSIS>" CACHE PATH "Path to CMSIS.")

add_compile_options(-fomit-frame-pointer
                    -Werror
                    -Wimplicit-function-declaration
                    -Wunused-variable
                    -Wunused-function
                    -Wno-redundant-decls
                    -Wvla)

option(BUILD_CMSIS_NN_UNIT "If building the unit tests from another project, i.e. \
platform dependencies need to be provided externally." OFF)

if (${CMSIS_PATH} STREQUAL "</path/to/CMSIS>")
  message(FATAL_ERROR "CMSIS_PATH not set. Did you provide -DCMSIS_PATH=<path/to/CMSIS>?")
endif()

if(NOT BUILD_CMSIS_NN_UNIT)
    message(FATAL_ERROR "BUILD_CMSIS_NN_UNIT is not set. Did you provide -DBUILD_CMSIS_NN_UNIT=ON?")
endif()

# Build the functions to be tested.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. cmsis-nn)
add_compile_options(${CMSIS_OPTIMIZATION_LEVEL})

# Target for all unit tests.
add_custom_target(cmsis_nn_unit_tests)

# Enable CTest for running all tests via 'ctest'
enable_testing()

# This function should be used instead of add_executable.
set_property(GLOBAL PROPERTY cmsis_nn_unit_test_executables)
function(add_cmsis_nn_unit_test_executable)
    get_property(tmp GLOBAL PROPERTY cmsis_nn_unit_test_executables)
    foreach(target ${ARGV})
        set(tmp "${tmp} ${target}")
        add_executable(${target})
        add_dependencies(cmsis_nn_unit_tests ${target})
        add_test(NAME ${target} COMMAND ${target})
    endforeach()
    set_property(GLOBAL PROPERTY cmsis_nn_unit_test_executables "${tmp}")
endfunction(add_cmsis_nn_unit_test_executable)

add_subdirectory(TestCases/test_riscv_avgpool_s16)
add_subdirectory(TestCases/test_riscv_avgpool_s8)
add_subdirectory(TestCases/test_riscv_batch_matmul_s8)
add_subdirectory(TestCases/test_riscv_batch_matmul_s16)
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
add_subdirectory(TestCases/test_riscv_ds_cnn_l_s8)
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
MESSAGE(STATUS "Downloading Unity and generating test runners for CMSIS-NN unit tests if needed..")
execute_process(COMMAND ${MAKE_CMD} ${MAKE_CMD_SCRIPT} ${MAKE_CMD_SCRIPT_OPTION}
                        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_subdirectory(Unity)

# Link common dependencies.
get_property(executables GLOBAL PROPERTY cmsis_nn_unit_test_executables)
string(REPLACE " " ";" cmsis_nn_unit_test_list_of_executables ${executables})
foreach(target ${cmsis_nn_unit_test_list_of_executables})
    target_link_libraries(${target} LINK_PUBLIC unity)
    target_link_libraries(${target} LINK_PUBLIC cmsis-nn)
endforeach()
