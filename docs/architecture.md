# xtsis-nn Architecture Documentation

## 1. Project Overview

xtsis-nn (xtsis nn library) is a RISC-V port of the ARM CMSIS-NN efficient neural network kernel library, optimized for RISC-V processors with P extension (zpn v0.9.4) DSP instructions. Verified on the Xuantie e907 core.

The library follows the [int8](https://www.tensorflow.org/lite/performance/quantization_spec) and int16 quantization specifications of TensorFlow Lite for Microcontrollers, and can be used directly as the operator backend of the TFLite Micro inference engine.

### 1.1 Design Goals

- **Efficient inference**: Targeted at resource-constrained RISC-V MCUs, providing low-latency quantized neural network inference kernels
- **Dual-path architecture**: Pure C generic implementation + RISC-V P extension DSP-accelerated implementation, with automatic selection of the optimal path
- **Zero dependencies**: The library itself has no operating system dependencies and can be linked into any RTOS or bare-metal project
- **Modular build**: CMake modular options allow on-demand pruning of functional modules to minimize code size

### 1.2 Supported Quantization Schemes

| Data type | Description | Typical use |
|----------|------|----------|
| int4 (s4) | 4-bit signed integer (two int4 values packed into one int8) | Weight compression |
| int8 (s8) | 8-bit signed integer | Standard quantized inference |
| int16 (s16) | 16-bit signed integer | High-precision quantized inference |
| q7 / q15 | 7-bit / 15-bit fixed-point (legacy formats) | Activation functions |
| uint8 (u8) | 8-bit unsigned integer | Softmax output |

---

## 2. Directory Structure

```
xtsis-nn/
├── CMakeLists.txt              # Top-level CMake configuration, produces libxtsis-nn.a
├── README.md                   # Project description and usage guide
├── LICENSE                     # Apache 2.0 license
├── .clang-format               # Code formatting rules
│
├── Include/                    # Public headers
│   ├── riscv_nnfunctions.h         # Main API declarations (all public functions)
│   ├── riscv_nnsupportfunctions.h  # Support function declarations
│   ├── riscv_nn_types.h            # Data types and struct definitions
│   ├── riscv_nn_math_types.h       # Math types and compiler macros
│   ├── riscv_nn_tables.h           # Pre-computed lookup tables
│   └── Internal/
│       └── riscv_nn_compiler.h     # Compiler-specific macros and DSP inline assembly
│
├── Source/                     # Kernel implementation source files
│   ├── CMakeLists.txt              # Modular build options
│   ├── ActivationFunctions/        # Activation functions
│   ├── BasicMathFunctions/         # Element-wise math operations
│   ├── ConcatenationFunctions/     # Concatenation operations
│   ├── ConvolutionFunctions/       # Convolution operations (incl. depthwise, transpose)
│   ├── FullyConnectedFunctions/    # Fully connected layers
│   ├── LSTMFunctions/              # LSTM recurrent network layers
│   ├── NNSupportFunctions/         # Low-level support functions (matmul, quantization tools)
│   ├── PadFunctions/               # Padding operations
│   ├── PoolingFunctions/           # Pooling operations
│   ├── ReshapeFunctions/           # Reshape operations
│   ├── SoftmaxFunctions/           # Softmax operations
│   ├── SVDFunctions/               # SVDF layers
│   └── TransposeFunctions/         # Transpose operations
│
├── Tests/                      # Test framework
│   └── UnitTest/
│       ├── CMakeLists.txt          # Test build configuration
│       ├── TestCases/              # Test cases organized per operator
│       │   ├── test_riscv_*/       # Per-operator test directories
│       │   ├── TestData/           # Auto-generated test data (.h)
│       │   └── Common/             # Shared test utilities
│       ├── Unity/                  # Unity v2.5.0 test framework
│
│ 
│
└── docs/                       # Project documentation
    ├── architecture.md             # Architecture documentation (this file)
    └── api_reference.md            # API reference documentation
```

---

## 3. Module Architecture

### 3.1 Module Dependencies

```
┌─────────────────────────────────────────────────────────┐
│                Application / TFLite Micro                │
└────────────────────────┬────────────────────────────────┘
                         │ Calls public API
                         ▼
┌─────────────────────────────────────────────────────────┐
│                 riscv_nnfunctions.h                      │
│            (Public API layer - 98 public functions)      │
│                                                         │
│  ┌──────────┐ ┌──────────┐ ┌────────┐ ┌──────────────┐  │
│  │ Conv      │ │ FC funcs │ │ Pool   │ │ Activation/  │  │
│  │ (Conv2D   │ │ (FC, BMM)│ │ (Avg,  │ │ Math (ReLU,  │  │
│  │  DW,Trans)│ │          │ │  Max)  │ │  Add,Mul,..) │  │
│  └────┬─────┘ └────┬─────┘ └───┬────┘ └──────┬───────┘  │
│       │            │           │              │          │
│  ┌────┴────┐ ┌─────┴────┐ ┌───┴────┐ ┌──────┴───────┐  │
│  │ Softmax │ │ SVDF     │ │ LSTM   │ │ Pad/Reshape/ │  │
│  │         │ │          │ │        │ │ Concat/Trans │  │
│  └────┬────┘ └────┬─────┘ └───┬────┘ └──────┬───────┘  │
│       │           │           │              │          │
└───────┴───────────┴───────────┴──────────────┴──────────┘
                         │
                         │ Calls internal support functions
                         ▼
┌─────────────────────────────────────────────────────────┐
│           riscv_nnsupportfunctions.h                    │
│          (Internal support layer - matrix kernels)       │
│                                                         │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────────┐ │
│  │ MatMul       │ │ Data convert │ │ Quant/dequant    │ │
│  │ kernels      │ │ / packing    │ │ utilities        │ │
│  │ mat_mult_*   │ │ read_and_pad │ │ requantize       │ │
│  │ vec_mat_*    │ │ s8_to_s16    │ │ doubling_high_*  │ │
│  └──────────────┘ └──────────────┘ └──────────────────┘ │
└────────────────────────┬────────────────────────────────┘
                         │
                         │ Calls DSP inline assembly
                         ▼
┌─────────────────────────────────────────────────────────┐
│           riscv_nn_compiler.h (Internal/)               │
│       (Hardware abstraction - RISC-V P extension DSP)    │
│                                                         │
│  SMLAD, SMULBB, SMULTT, SXTB16, QADD, PKBB16 ...      │
└─────────────────────────────────────────────────────────┘
```

### 3.2 Functional Module Descriptions

| Module | Source files | Main function | Operators |
|------|---------|----------|---------|
| ConvolutionFunctions | 38 | Standard / depthwise / transpose convolution and matmul kernels | Conv2D, DepthwiseConv2D, TransposeConv2D |
| NNSupportFunctions | 28 | Low-level matrix ops, data conversion, quantization tools | (internal support) |
| FullyConnectedFunctions | 11 | Fully connected layers and batch matrix multiplication | FullyConnected, BatchMatMul |
| BasicMathFunctions | 9 | Element-wise add, mul, min, max | Add, Mul, Minimum, Maximum |
| PoolingFunctions | 6 | Average pooling, max pooling | AvgPool, MaxPool |
| SoftmaxFunctions | 5 | Softmax normalization | Softmax |
| ActivationFunctions | 4 | ReLU, ReLU6 and generic activation functions | ReLU, ReLU6 |
| ConcatenationFunctions | 4 | Concatenation along different dimensions | Concatenation |
| SVDFunctions | 3 | Singular Value Decomposition Filter | SVDF |
| LSTMFunctions | 2 | Unidirectional LSTM | LSTM |
| PadFunctions | 1 | Zero padding | Pad |
| TransposeFunctions | 1 | Dimension transpose | Transpose |
| ReshapeFunctions | 1 | Dimension reshape | Reshape |

---

## 4. Build System

### 4.1 CMake Build Architecture

The build system is based on CMake 3.15+, with a layered modular design:

```
CMakeLists.txt (top-level)
├── Defines the xtsis-nn static library target
├── Sets the compiler optimization level (-Ofast)
├── Exports Include/ as the public header path
└── Source/CMakeLists.txt (module layer)
    ├── Defines 13 optional functional module switches (all enabled by default)
    └── Per-functional-directory CMakeLists.txt (file layer)
        └── Uses file(GLOB) to collect .c source files
```

### 4.2 Module Switches

All modules are enabled by default. Functional modules can be pruned on demand via CMake options:

```cmake
option(CONCATENATION   "Concatenation"      ON)
option(FULLYCONNECTED  "Fully Connected"    ON)
option(CONVOLUTION     "Convolutions"       ON)
option(ACTIVATION      "Activations"        ON)
option(POOLING         "Pooling"            ON)
option(SOFTMAX         "Softmax"            ON)
option(BASICMATHSNN    "Basic Maths for NN" ON)
option(RESHAPE         "Reshape"            ON)
option(SVDF            "SVDF"              ON)
option(LSTM            "LSTM"              ON)
option(PAD             "Pad"               ON)
option(TRANSPOSE       "Transpose"         ON)
option(NNSUPPORT       "NN Support"        ON)  # Common dependency for other modules
```

Example — build only the convolution and fully connected modules:

```sh
cmake -S . -B build \
  -DCONCATENATION=OFF -DACTIVATION=OFF -DPOOLING=OFF \
  -DSOFTMAX=OFF -DBASICMATHSNN=OFF -DRESHAPE=OFF \
  -DSVDF=OFF -DLSTM=OFF -DPAD=OFF -DTRANSPOSE=OFF \
  ...
```

### 4.3 Build Artifacts

| Artifact | Description |
|------|------|
| `libxtsis-nn.a` | Static library, linked into RTOS or bare-metal projects |
| `Include/` | Public header directory, exported via `target_include_directories(... PUBLIC)` |

### 4.4 Typical Build Commands

```sh
# Bare-metal toolchain (RTOS integration)
cmake -S . -B build \
  -DCMAKE_SYSTEM_NAME=Generic \
  -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
  -DCMAKE_C_COMPILER=riscv64-unknown-elf-gcc \
  -DCMAKE_C_FLAGS="-mcpu=e907fdp -mabi=ilp32"

cmake --build build
```

---

## 5. DSP Optimization Architecture

### 5.1 Dual-Path Execution Model

All compute-intensive functions in the library follow a **conditionally compiled dual-path** design:

```c
void riscv_some_function(...)
{
#if defined(RISCV_MATH_DSP)
    // Fast path: uses RISC-V P extension DSP instructions
    // Processes 2-4 elements per iteration with SIMD-like parallelism
    ...
#else
    // Fallback path: pure C scalar implementation
    // Processes one element at a time, runs on any RISC-V processor
    ...
#endif
}
```

### 5.2 DSP Macro Auto-Detection

The compiler detection mechanism is defined in `Include/riscv_nn_math_types.h`:

```c
// Auto-detect RISC-V P extension support
#if defined(__riscv) && (defined(__riscv_dsp) || defined(__riscv_p) || defined(__riscv_zpn))
    #ifndef RISCV_MATH_DSP
        #define RISCV_MATH_DSP 1
    #endif
#endif
```

When compiled with a P-extension-capable toolchain (e.g., `-mcpu=e907fdp`), the compiler automatically sets the corresponding macro — no manual configuration required.

### 5.3 DSP Instruction Mapping

The library wraps RISC-V P extension instructions as C macros via inline assembly, providing a unified interface for operator kernels:

| Wrapper macro | RISC-V P-ext instruction | Function |
|--------|-------------------|------|
| `SMLAD(a, b, c)` | `kmada` | Dual 16-bit multiply-accumulate |
| `SMULBB(a, b)` | `smbb16` | Low-half 16-bit multiplication |
| `SMULTT(a, b)` | `smtt16` | High-half 16-bit multiplication |
| `SMLABB(a, b, c)` | `kmabb` | Low-half 16-bit multiply-accumulate |
| `SMLATT(a, b, c)` | `kmatt` | High-half 16-bit multiply-accumulate |
| `SMAQA(acc, a, b)` | `smaqa` | Signed int8×4 multiply-accumulate quad add (4 MACs / instr) |
| `SMAQA_SU(acc, a, b)` | `smaqa.su` | Signed × unsigned int8×4 multiply-accumulate quad add |
| `KWMMUL_U(a, b)` | `kwmmul.u` | Rounded doubling-high multiply (saturating) for requantization |
| `SXTB16(a)` | `sunpkd820` | Sign-extend bytes to halfwords (byte0, byte2) |
| `SUNPKD810(a)` | `sunpkd810` | Sign-extend bytes to halfwords (byte0, byte1) |
| `SUNPKD832(a)` | `sunpkd832` | Sign-extend bytes to halfwords (byte2, byte3) |
| `ZUNPKD810(a)` | `zunpkd810` | Zero-extend bytes to halfwords (byte0, byte1) |
| `SADD16(a, b)` | `add16` | Parallel 16-bit (2-half) addition |
| `ADD8(a, b)` | `add8` | Parallel 8-bit (4-byte SIMD) addition |
| `QADD(a, b)` | `kaddw` | Saturating word addition |
| `SRAI8_4(a)` | `srai8` | Parallel 4×int8 arithmetic shift-right (used for nibble sign-extension) |
| `PKHBT(a, b)` | `pkbb16` | Halfword pack (low-low) |
| `PKBT16(a, b)` | `pkbt16` | Halfword pack (low-high) |
| `PKTB16(a, b)` | `pktb16` | Halfword pack (high-low) |
| `PKHTB(a, b)` | `pktt16` | Halfword pack (high-high) |
| `SMAX8(a, b)` | `smax8` | Parallel signed 8-bit maximum |
| `SMIN8(a, b)` | `smin8` | Parallel signed 8-bit minimum |
| `SMAX16(a, b)` | `smax16` | Parallel signed 16-bit maximum |
| `SMIN16(a, b)` | `smin16` | Parallel signed 16-bit minimum |
| `UMIN8(a, b)` | `umin8` | Parallel unsigned 8-bit minimum |
| `UCLIP8(a, n)` | `uclip8` | Saturating unsigned clip of each byte to N bits |

### 5.4 DSP Optimization Coverage

Approximately 43% of source files (49/113) include a DSP-optimized path. Optimization focuses on:

- **MatMul kernels** (`riscv_nn_mat_mult_*`, `riscv_nn_vec_mat_mult_*`): 2x throughput via dual MAC instructions
- **Convolution** (`riscv_convolve_*`, `riscv_depthwise_conv_*`): im2col + DSP-accelerated GEMM
- **Pooling** (`riscv_avgpool_*`): saturating accumulation
- **Element-wise operations** (`riscv_elementwise_*`): processes 2-4 elements in parallel
- **Data conversion** (`riscv_s8_to_s16_*`): byte-unpack acceleration

### 5.5 Dual-Version Buffer Size Functions

Each operator that requires an additional buffer provides two buffer-size query functions:

| Function suffix | Purpose |
|----------|------|
| `_get_buffer_size()` | Standard version, used when compiling on a target RISC-V; auto-detects DSP capability |
| `_get_buffer_size_dsp()` | DSP version, used when cross-compiling on a host machine; always returns the DSP-path buffer size |

---

## 6. Convolution Implementation Strategy

Convolution is the most computationally expensive operator in neural networks. The library employs a multi-layer optimization strategy:

### 6.1 Wrapper Auto-Selection

Wrapper functions such as `riscv_convolve_wrapper_s8()` automatically pick the optimal kernel based on convolution parameters:

```
riscv_convolve_wrapper_s8()
  ├── kernel=1x1, stride=1 → riscv_convolve_1x1_s8_fast()
  ├── kernel=1xN           → riscv_convolve_1_x_n_s8()
  └── general case         → riscv_convolve_s8()
```

### 6.2 im2col + GEMM Pipeline

Standard convolution is implemented in the following steps:

1. **im2col**: Each receptive field of the input feature map is unrolled into a column vector
2. **GEMM**: The unrolled input matrix is multiplied with the weight matrix using a generic matrix multiplication
3. **Quantization**: The accumulated result is dequantized via the multiplier and shift
4. **Activation clipping**: min/max activation constraints are applied

To reduce memory footprint, im2col uses a **block strategy** — only a few columns are unrolled at a time, then GEMM is executed immediately afterward.

### 6.3 Special Convolution Variants

| Variant | Optimization highlights |
|------|----------|
| 1x1 Fast | Skips im2col and runs matrix multiplication directly |
| 1xN | Memory-access optimization for 1D convolution |
| 3x3 Depthwise | Specialized unrolled kernel for 3x3 depthwise convolution |
| Depthwise Opt | Optimized version for specific depth_multiplier values |
| Even s4 | int4 acceleration for inputs with an even number of channels |

---

## 7. Memory Management Model

### 7.1 Zero Dynamic Allocation

The library performs **no dynamic memory allocation** (`malloc`/`free`). All scratch buffers are pre-allocated by the caller and passed in via `xtsis-nn_context`:

```c
// 1. Query the required buffer size
int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);

// 2. Caller allocates the buffer
uint8_t buf[buf_size];  // stack-allocated or statically allocated

// 3. Pass the context in
xtsis-nn_context ctx = { .buf = buf, .size = buf_size };
riscv_convolve_s8(&ctx, &conv_params, ...);
```

### 7.2 Buffer Usage

| Operator category | Buffer purpose |
|---------|-----------|
| Convolution | im2col column buffer |
| Average pooling | Accumulator buffer |
| Fully connected | Weight rearrangement buffer |
| SVDF | Intermediate state buffer |
| Transpose convolution | Reversed-weights buffer |

For operators that do not need a buffer (e.g., ReLU, MaxPool, Reshape), `ctx.buf` may be set to `NULL` and `ctx.size` to `0`.

---

## 8. Test Framework

### 8.1 Test Architecture

```
Tests/UnitTest/
├── Unity/                   # Test framework (Unity v2.5.0)
├── TestCases/
│   ├── test_riscv_<op>/     # Per-operator test directories
│   │   ├── test_riscv_<op>.c        # Test function implementation
│   │   ├── CMakeLists.txt           # Test target build rules
│   │   └── Unity/
│   │       ├── unity_test_riscv_<op>.c          # Unity registration entry
│   │       └── TestRunner/
│   │           └── unity_test_riscv_<op>_runner.c  # Auto-generated test runner
│   └── TestData/            # Pre-generated test vectors (.h)
```

### 8.2 Test Execution

Tests use **QEMU user-mode emulation** for functional verification:

- Compiled with the bare-metal toolchain (`riscv64-unknown-elf-gcc`)
- Statically linked against newlib's Linux syscall stubs
- Run under `qemu-riscv32 -cpu e907fdp` user-mode
- Test suite managed and executed via CTest

This approach verifies operator correctness without requiring hardware, linker scripts, or UART drivers.

### 8.3 Test Coverage

There are currently 59 `test_riscv_*` test directories, covering all operator categories:

- Convolution: convolve_s4, convolve_s8, convolve_s16, convolve_1x1_s8_fast, convolve_1_x_n_s8, ...
- Depthwise convolution: depthwise_conv_s8, depthwise_conv_s16, depthwise_conv_3x3_s8, ...
- Fully connected: fully_connected_s4, fully_connected_s8, fully_connected_s16, ...
- Pooling: avgpool_s8, avgpool_s16, max_pool_s8, max_pool_s16
- Activation: relu_q7, relu_q15, relu6_s8, nn_activation_s16
- Element-wise: elementwise_add_s8, elementwise_add_s16, elementwise_mul_s8, ...
- Others: softmax_s8, softmax_s16, lstm_unidirectional_s8, svdf_s8, pad_s8, ...


---

## 9. File Naming Conventions

### 9.1 Source Files

All source files use the `riscv_` prefix in place of the original ARM `arm_` prefix:

```
riscv_<function_name>.c
```

Examples: `riscv_convolve_s8.c`, `riscv_nn_mat_mult_nt_t_s8.c`

### 9.2 Public Headers

```
riscv_nn<category>.h
```

### 9.3 Function Naming

Public API functions follow a unified naming pattern:

```
riscv_<operation>_<datatype>[_<variant>]()
riscv_<operation>_<datatype>_get_buffer_size[_dsp]()
```

Examples:
- `riscv_convolve_s8()` — standard int8 convolution
- `riscv_convolve_1x1_s8_fast()` — 1x1 convolution fast variant
- `riscv_convolve_s8_get_buffer_size()` — query buffer size
- `riscv_convolve_s8_get_buffer_size_dsp()` — DSP-path buffer size

Support functions use the `riscv_nn_` prefix:
- `riscv_nn_mat_mult_nt_t_s8()` — internal matrix multiplication kernel
- `riscv_nn_vec_mat_mult_t_s8()` — vector-matrix multiplication kernel

---

## 10. TensorFlow Lite Micro Integration

### 10.1 Operator Mapping

| TFLite operator | xtsis-nn function (wrapper recommended) |
|------------|--------------------------------|
| CONV_2D | `riscv_convolve_wrapper_s8()` / `_s4()` / `_s16()` |
| DEPTHWISE_CONV_2D | `riscv_depthwise_conv_wrapper_s8()` / `_s4()` / `_s16()` |
| TRANSPOSE_CONV | `riscv_transpose_conv_wrapper_s8()` |
| FULLY_CONNECTED | `riscv_fully_connected_s8()` / `_s4()` / `_s16()` |
| AVERAGE_POOL_2D | `riscv_avgpool_s8()` / `_s16()` |
| MAX_POOL_2D | `riscv_max_pool_s8()` / `_s16()` |
| SOFTMAX | `riscv_softmax_s8()` / `riscv_softmax_s16()` |
| ADD | `riscv_elementwise_add_s8()` / `_s16()` |
| MUL | `riscv_elementwise_mul_s8()` / `_s16()` |
| SVDF | `riscv_svdf_s8()` |
| UNIDIRECTIONAL_SEQUENCE_LSTM | `riscv_lstm_unidirectional_s8()` / `_s16()` |
| BATCH_MATMUL | `riscv_batch_matmul_s8()` / `_s16()` |
| PAD / PADV2 | `riscv_pad_s8()` |
| RESHAPE | `riscv_reshape_s8()` |
| TRANSPOSE | `riscv_transpose_s8()` |
| CONCATENATION | `riscv_concatenation_s8_w/x/y/z()` |
| MINIMUM | `riscv_minimum_s8()` |
| MAXIMUM | `riscv_maximum_s8()` |

### 10.2 Tensor Layout

All tensors use the **NHWC** (batch-height-width-channel) layout, consistent with TensorFlow Lite:

- Input tensor: `[N, H, W, C_IN]`
- Filter tensor: `[C_OUT, HK, WK, C_IN]`
- Output tensor: `[N, H, W, C_OUT]`
- Bias tensor: `[C_OUT]`

### 10.3 Quantization Parameters

Quantization follows the TFLite specification:

- **int8**: asymmetric quantization, `input_offset` = -zero_point
- **int16**: symmetric quantization, `input_offset` = 0, `output_offset` = 0
- **int4**: weights use 4-bit quantization, activations use 8-bit quantization
- **Per-channel**: independent multiplier and shift for each output channel
- **Per-tensor**: a single multiplier and shift shared by the entire tensor
