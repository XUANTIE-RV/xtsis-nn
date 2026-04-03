# CMSIS-NN for RISC-V

CMSIS-NN for RISC-V is a port of the ARM CMSIS-NN efficient neural network kernel library,
optimized for RISC-V processors with P extension (zpn v0.9) DSP instructions.
Verified on Xuantie e907 core.

## Supported Framework

The library follows the [int8](https://www.tensorflow.org/lite/performance/quantization_spec) and int16
quantization specification of TensorFlow Lite for Microcontrollers.

## Architecture Support

| Implementation Path | Description |
|---------------------|-------------|
| Pure C              | Generic implementation for all RISC-V processors |
| RISC-V P Extension DSP | Optimized for processors with P extension (zpn v0.9), auto-enabled via `RISCV_MATH_DSP` macro |

## Operator Support

| Operator        | C int8 | C int16 | C int4* | DSP int8 | DSP int16 | DSP int4* |
|-----------------|--------|---------|---------|----------|-----------|-----------|
| Conv2D          | Yes    | Yes     | Yes     | Yes      | Yes       | Yes       |
| DepthwiseConv2D | Yes    | Yes     | Yes     | Yes      | Yes       | Yes       |
| TransposeConv2D | Yes    | No      | No      | Yes      | No        | No        |
| Fully Connected | Yes    | Yes     | Yes     | Yes      | Yes       | Yes       |
| Batch Matmul    | Yes    | Yes     | No      | Yes      | Yes       | No        |
| Add             | Yes    | Yes     | N/A     | Yes      | Yes       | N/A       |
| Mul             | Yes    | Yes     | N/A     | Yes      | Yes       | N/A       |
| Minimum         | Yes    | No      | N/A     | No       | No        | N/A       |
| Maximum         | Yes    | No      | N/A     | No       | No        | N/A       |
| MaxPooling      | Yes    | Yes     | N/A     | Yes      | Yes       | N/A       |
| AvgPooling      | Yes    | Yes     | N/A     | Yes      | Yes       | N/A       |
| Softmax         | Yes    | Yes     | N/A     | Yes      | Yes       | N/A       |
| LSTM            | Yes    | Yes     | No      | Yes      | Yes       | No        |
| SVDF            | Yes    | No      | No      | Yes      | No        | No        |
| Pad             | Yes    | No      | N/A     | No       | No        | N/A       |
| Reshape         | Yes    | No      | N/A     | No       | No        | N/A       |
| Transpose       | Yes    | No      | N/A     | No       | No        | N/A       |

\* int4 weights + int8 activations

## Getting Started

### Prerequisites

- RISC-V GCC toolchain (with Xuantie e907 / P extension support)
- CMake >= 3.15

### Building the Library

Using the bare-metal toolchain (`riscv64-unknown-elf-gcc`) for RTOS integration:

```sh
# Configure
cmake -S . -B build \
  -DCMAKE_SYSTEM_NAME=Generic \
  -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
  -DCMAKE_C_COMPILER=riscv64-unknown-elf-gcc \
  -DCMAKE_C_FLAGS="-mcpu=e907fp -mabi=ilp32"
```

```sh
# Build
cmake --build build -j
```

The output `libcmsis-nn.a` can be linked into your RTOS project.

## Testing

> **Note:** Unit tests use `riscv64-unknown-linux-gnu-gcc` (Linux ABI toolchain) with
> QEMU user-mode emulation for functional verification. This is **not** the production
> toolchain, but provides a convenient way to validate correctness without hardware.

### Additional Prerequisites for Testing

- QEMU (riscv32, with e907fp cpu model)
- Python 3 (for generating test runners)

### Running All Unit Tests

```sh
# 1. Generate test runners
cd Tests/UnitTest
python3 unittest_targets.py --download-and-generate-test-runners
cd ../..
```

```sh
# 2. Configure (using linux-gcc + QEMU for testing)
cmake -S Tests/UnitTest -B build-test \
  -DBUILD_CMSIS_NN_UNIT=ON \
  -DCMSIS_PATH=$(pwd) \
  -DCMAKE_SYSTEM_NAME=Linux \
  -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
  -DCMAKE_C_COMPILER=riscv64-unknown-linux-gnu-gcc \
  -DCMAKE_CXX_COMPILER=riscv64-unknown-linux-gnu-g++ \
  -DCMAKE_C_FLAGS="-mcpu=e907fp -mabi=ilp32 -static" \
  -DCMAKE_CXX_FLAGS="-mcpu=e907fp -mabi=ilp32 -static" \
  -DCMAKE_CROSSCOMPILING_EMULATOR="qemu-riscv32;-cpu;e907fp"
```

```sh
# 3. Build all tests
cmake --build build-test --target cmsis_nn_unit_tests -j
```

```sh
# 4. Run all tests
ctest --test-dir build-test --output-on-failure
```

## DSP Optimization Details

When the compiler detects RISC-V P extension (`__riscv_dsp` / `__riscv_p` / `__riscv_zpn`),
the `RISCV_MATH_DSP` macro is automatically defined, enabling P extension DSP instruction
acceleration:

| DSP Instruction | Purpose | Wrapper Macro |
|-----------------|---------|---------------|
| `kmada`         | Dual 16-bit multiply-accumulate | SMLAD |
| `smbb16` / `smtt16` | 16-bit half-word multiply | SMULBB / SMULTT |
| `sunpkd820`     | Sign-extend byte to half-word (byte0, byte2) | SXTB16 |
| `sunpkd810`     | Sign-extend byte to half-word (byte0, byte1) | SUNPKD810 |
| `zunpkd810`     | Zero-extend byte to half-word | ZUNPKD810 |
| `add16`         | Parallel 16-bit addition | SADD16 |
| `pkbb16` / `pkbt16` / `pktt16` / `pktb16` | Half-word packing | PKHBT / PKHTB |
| `kmabb` / `kmatt` | 16-bit multiply-accumulate (single half-word) | SMLABB / SMLATT |
| `kaddw`         | Saturating addition | QADD |

## Unit Test Guide

The test framework is based on [Unity](https://github.com/ThrowTheSwitch/Unity).
Test cases are located under `Tests/UnitTest/TestCases/`, with each operator having
a corresponding `test_riscv_*` directory.

To add a new test:
1. Create `Tests/UnitTest/TestCases/<test_target>/` directory with test `.c` files
2. Add `Unity/unity_<test_target>.c` wrapper
3. Add `Unity/TestRunner/unity_<test_target>_runner.c` runner
4. Add `CMakeLists.txt` defining the build target
5. Add `add_subdirectory(TestCases/<test_target>)` entry in `Tests/UnitTest/CMakeLists.txt`

## License

Apache License 2.0

Original CMSIS-NN is developed by Arm Limited. This RISC-V port is developed by
Xuantie Team, DAMO Academy, Alibaba Group. See [LICENSE](LICENSE) for details.
