# Unit Tests for CMSIS-NN (RISC-V)

Unit test CMSIS-NN functions using QEMU user-mode emulation on RISC-V.

The [Unity test framework](http://www.throwtheswitch.org/unity) is used for running the actual unit tests.

For build and run instructions, see the [project README](../../README.md#testing).

## Overview of the Folders

- `TestCases` - The actual unit tests. For each function under test there is a folder here.
- `TestCases/<test target>` - Unit tests are registration-based and live under explicitly added test target folders. A target maps to one function, for example `test_riscv_convolve_s8` or `test_riscv_relu_q7`.
- `TestCases/<test target>/Unity` - Unity wrapper file for the target, e.g. `unity_test_riscv_convolve_s8.c`.
- `TestCases/<test target>/Unity/TestRunner` - Auto-generated Unity test runner.
- `TestCases/TestData` - Auto-generated test data in .h files used by unit tests.
- `TestCases/Common` - Common files used in test data generation.
- `RefactoredTestGen` - Temporary location for new test generation scripts.
- `Unity` - Vendored minimal Unity v2.5.0 test framework (src only).
