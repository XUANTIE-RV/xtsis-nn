#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "$0")" && pwd)"

cd "${repo_root}/Tests/UnitTest"
python3 ./unittest_targets.py --download-and-generate-test-runners

cd "${repo_root}"
cmake -S Tests/UnitTest -B build-test-rv \
    -DBUILD_CMSIS_NN_UNIT=ON \
    -DCMSIS_PATH=/mnt/ssd/lst/CMSIS-NN \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
    -DCMAKE_C_COMPILER=riscv64-unknown-linux-gnu-gcc \
    -DCMAKE_CXX_COMPILER=riscv64-unknown-linux-gnu-g++ \
    -DCMAKE_C_FLAGS="-mcpu=e907fp -mabi=ilp32 -static" \
    -DCMAKE_CXX_FLAGS="-mcpu=e907fp -mabi=ilp32 -static"

cmake --build build-test-rv --target test_riscv_elementwise_mul_s8 -j
cmake --build build-test-rv --target test_riscv_elementwise_mul_s16 -j
cmake --build build-test-rv --target test_riscv_elementwise_mul_s16_s8 -j
cmake --build build-test-rv --target test_riscv_concatenation_s8_x -j
cmake --build build-test-rv --target test_riscv_concatenation_s8_y -j
cmake --build build-test-rv --target test_riscv_concatenation_s8_z -j
cmake --build build-test-rv --target test_riscv_concatenation_s8_w -j
cmake --build build-test-rv --target test_riscv_convolve_s4 -j
cmake --build build-test-rv --target test_riscv_s8_to_s16_unordered_with_offset -j
cmake --build build-test-rv --target test_riscv_nn_mat_mult_kernel_s8_s16 -j
cmake --build build-test-rv --target test_riscv_nn_mat_mult_kernel_row_offset_s8_s16 -j
cmake --build build-test-rv --target test_riscv_nn_mat_mult_kernel_s16 -j


qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_elementwise_mul_s8/test_riscv_elementwise_mul_s8
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_elementwise_mul_s16/test_riscv_elementwise_mul_s16
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_elementwise_mul_s16_s8/test_riscv_elementwise_mul_s16_s8
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_concatenation_s8_x/test_riscv_concatenation_s8_x
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_concatenation_s8_y/test_riscv_concatenation_s8_y
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_concatenation_s8_z/test_riscv_concatenation_s8_z
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_concatenation_s8_w/test_riscv_concatenation_s8_w
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_convolve_s4/test_riscv_convolve_s4
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_s8_to_s16_unordered_with_offset/test_riscv_s8_to_s16_unordered_with_offset
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_nn_mat_mult_kernel_s8_s16/test_riscv_nn_mat_mult_kernel_s8_s16
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_nn_mat_mult_kernel_row_offset_s8_s16/test_riscv_nn_mat_mult_kernel_row_offset_s8_s16
qemu-riscv32 -cpu e907fp \
    build-test-rv/TestCases/test_riscv_nn_mat_mult_kernel_s16/test_riscv_nn_mat_mult_kernel_s16

rm -rf build-test-rv
