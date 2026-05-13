# CMSIS-NN Benchmark

Performance benchmark suite for CMSIS-NN operators on RISC-V (E907). Runs on real hardware via GDB remote debug, comparing DSP (P extension) and non-DSP paths.

## Directory Structure

```
BenchmarkTest/
├── CMakeLists.txt                  # Top-level CMake, manages all benchmark targets
├── toolchain-riscv-gcc.cmake       # RISC-V cross-compilation toolchain file
├── benchmarks_gdb_d133cbs.sh       # Build + run script for D133CBS board
├── benchmarks_gdb_r1s3p5.sh        # Build + run script for R1S3P5 FPGA
├── BenchmarkCases/
│   ├── bench_framework.h           # Benchmark framework (timing, output format)
│   ├── bench_cycle_count.h         # rdcycle wrapper
│   ├── bench_convolve_s8/          # Per-operator benchmark (one directory each)
│   ├── bench_depthwise_conv_s8/
│   ├── bench_ds_cnn_s_s8/          # End-to-end model inference (DS-CNN-S)
│   ├── ...                         # 35 benchmarks total (see full list below)
│   └── bench_transpose_s8/
├── Platform/
│   ├── D133CBS/                    # D133CBS board support (ArtInChip)
│   │   ├── startup.S
│   │   ├── linker.ld
│   │   └── retarget.c
│   └── R1S3P5/                     # R1S3P5 FPGA support (XuanTie smartl)
│       ├── startup.S               # Includes misaligned access trap handler
│       ├── linker.ld
│       └── retarget.c
└── Results/
    ├── D133CBS/
    │   ├── bench-full.md           # Full benchmark data (all shapes)
    │   └── bench-typical.md        # Typical-shape benchmark data
    ├── R1S3P5/
    │   ├── bench-full.md           # Full benchmark data (all shapes)
    │   └── bench-typical.md        # Typical-shape benchmark data
    └── R1S3P5-vs-D133CBS.md        # Cross-platform performance comparison
```

## Prerequisites

| Dependency | Min Version | Description |
|------------|-------------|-------------|
| riscv64-unknown-elf-gcc | 14.x | Must support `-mcpu=e907fdp` (P extension) |
| CMake | 3.15 | Build system |
| GDB + Debug Server | — | GDB remote connection to target (e.g., CKLink DebugServer) |

## Quick Start

Make sure the debug server is connected to the target board (e.g., CKLink DebugServer), and UART output is monitored in a separate terminal (e.g., `minicom`).

### D133CBS

```bash
# Full flow: build DSP + non-DSP, load and run each via GDB
./benchmarks_gdb_d133cbs.sh --target=<IP>:<PORT>

# Skip build, run existing ELFs
./benchmarks_gdb_d133cbs.sh --target=<IP>:<PORT> --no-build

# Run DSP benchmarks only
./benchmarks_gdb_d133cbs.sh --target=<IP>:<PORT> --dsp-only
```

### R1S3P5 FPGA

```bash
# Full flow: build DSP + non-DSP, load and run each via GDB
./benchmarks_gdb_r1s3p5.sh --target=<IP>:<PORT>

# Run a single benchmark with extended wait time
./benchmarks_gdb_r1s3p5.sh --target=<IP>:<PORT> --dsp-only \
                    --only=bench_ds_cnn_s_s8 --wait=30
```

`--target` can also be set via environment variable:

```bash
export GDB_TARGET=192.168.1.100:3334
./benchmarks_gdb_d133cbs.sh
```

### Script Options

```
--target=HOST:PORT    GDB remote target (required, or set GDB_TARGET env var)
--no-build            Skip build, run existing ELFs
--dsp-only            Run DSP benchmarks only
--nodsp-only          Run non-DSP benchmarks only
--wait=SEC            Per-benchmark wait time (default: 5 for D133CBS, 8 for R1S3P5)
--only=NAME           Run a single benchmark by name (e.g. bench_softmax_s8)
--gdb=PATH            GDB binary path (default: ${CROSS_COMPILE}gdb)
--platform=DIR        Platform support directory
--uart=ADDR           UART base address
--clean               Remove build directories and exit
```

## Build System

### DSP vs non-DSP

The two variants differ only in the `-mcpu` flag and produce separate build directories:

| Variant | Compiler Flag | Build Directory | Description |
|---------|--------------|-----------------|-------------|
| DSP | `-mcpu=e907fdp` | `build-rtos-dsp/` (D133CBS) / `build-fpga-dsp/` (R1S3P5) | P extension enabled, uses SMAQA and other SIMD instructions |
| non-DSP | `-mcpu=e907fd` | `build-rtos-nodsp/` (D133CBS) / `build-fpga-nodsp/` (R1S3P5) | Scalar C fallback path |

### CMake Options

D133CBS 示例：
```bash
cmake -S . -B build-rtos-dsp \
    -DCMSIS_PATH=../../ \
    -DCMAKE_TOOLCHAIN_FILE=toolchain-riscv-gcc.cmake \
    -DBUILD_RTOS=ON \
    -DCPU=e907fdp \
    -DPLATFORM_DIR=Platform/D133CBS \
    -DBENCH_UART_BASE=0x18710000
```

R1S3P5 示例：
```bash
cmake -S . -B build-fpga-dsp \
    -DCMSIS_PATH=../../ \
    -DCMAKE_TOOLCHAIN_FILE=toolchain-riscv-gcc.cmake \
    -DBUILD_RTOS=ON \
    -DCPU=e907fdp \
    -DPLATFORM_DIR=Platform/R1S3P5 \
    -DBENCH_UART_BASE=0x40015000
```

| Option | Default | Description |
|--------|---------|-------------|
| `CMSIS_PATH` | (required) | Path to CMSIS-NN repository root |
| `BUILD_RTOS` | OFF | ON = baremetal ELF (links startup + retarget); OFF = static linking |
| `CPU` | e907fdp | Passed to `-mcpu=`, controls P extension enablement |
| `PLATFORM_DIR` | Platform/D133CBS | Board support directory (startup.S, linker.ld, retarget.c) |
| `BENCH_UART_BASE` | (platform dependent) | D133CBS: 0x18710000, R1S3P5: 0x40015000 |
| `BENCH_UART_DIVISOR` | — | UART baud divisor: uart_clk / (16 * baud) |
| `CROSS_COMPILE` | riscv64-unknown-elf- | Toolchain prefix |

## Benchmark Framework

### Timing

Uses the RISC-V `rdcycle` instruction to read the hardware cycle counter directly:

- Each case runs **1 warmup + 5 measured** iterations
- Reports min / avg / max cycle counts
- CPU frequency: 480 MHz (configurable via `BENCH_CPU_FREQ_HZ` macro)

### Output Format

Each benchmark outputs CSV-formatted results via UART:

```
BENCH_SHAPE,convolve_s8_basic,in=5x5x4,k=2x2,s=1x1,out=5x5x4
BENCH_RESULT,convolve_s8_basic,12345,12400,12500,5
```

Fields: `name, min_cycles, avg_cycles, max_cycles, iterations`

## Benchmark List

### Per-Operator Benchmarks (34)

| Category | Benchmark | Description |
|----------|-----------|-------------|
| **Convolution** | bench_convolve_s8 | Standard convolution int8 |
| | bench_convolve_1x1_s8_fast | 1x1 convolution fast path |
| | bench_convolve_1_x_n_s8 | 1xN convolution |
| | bench_convolve_s16 | Standard convolution int16 |
| | bench_convolve_s4 | Standard convolution int4 |
| **Depthwise Conv** | bench_depthwise_conv_s8 | Depthwise separable convolution int8 |
| | bench_depthwise_conv_s16 | Depthwise separable convolution int16 |
| | bench_depthwise_conv_s4 | Depthwise separable convolution int4 |
| **Transpose Conv** | bench_transpose_conv_s8 | Transpose convolution int8 |
| | bench_reverse_transpose_conv_s8 | Reverse transpose convolution int8 |
| **Fully Connected** | bench_fully_connected_s8 | Fully connected layer int8 |
| | bench_fully_connected_s16 | Fully connected layer int16 |
| | bench_fully_connected_s4 | Fully connected layer int4 |
| **Pooling** | bench_avgpool_s8 | Average pooling int8 |
| | bench_avgpool_s16 | Average pooling int16 |
| | bench_max_pool_s8 | Max pooling int8 |
| | bench_max_pool_s16 | Max pooling int16 |
| **Activation** | bench_softmax_s8 | Softmax int8 |
| | bench_softmax_s16 | Softmax int16 |
| | bench_relu_s8 | ReLU int8 |
| | bench_nn_activation_s16 | Generic activation int16 |
| **Elementwise** | bench_elementwise_add_s8 | Elementwise add int8 |
| | bench_elementwise_add_s16 | Elementwise add int16 |
| | bench_elementwise_mul_s8 | Elementwise multiply int8 |
| | bench_elementwise_mul_s16 | Elementwise multiply int16 |
| | bench_maximum_minimum_s8 | Elementwise max/min int8 |
| **RNN** | bench_lstm_unidirectional_s8 | Unidirectional LSTM int8 |
| | bench_lstm_unidirectional_s16 | Unidirectional LSTM int16 |
| | bench_svdf_s8 | SVDF int8 |
| | bench_svdf_state_s16_s8 | SVDF (state int16 / weight int8) |
| **Matrix** | bench_batch_matmul_s8 | Batch matrix multiplication int8 |
| **Data** | bench_pad_s8 | Padding int8 |
| | bench_transpose_s8 | Transpose int8 |
| | bench_concatenation_s8 | Concatenation int8 |

### End-to-End Model Inference (1)

| Benchmark | Description |
|-----------|-------------|
| bench_ds_cnn_s_s8 | DS-CNN-S keyword spotting model, 12-layer end-to-end inference |

## Platform Support

### D133CBS (ArtInChip)

`Platform/D133CBS/` provides baremetal runtime for the D133CBS board:

- **startup.S** — E907 reset handler: I/D-Cache, FPU, interrupt vector init; clears BSS and jumps to main
- **linker.ld** — SRAM layout: 256KB code (0x30040000) + 768KB data (0x30080000), 32KB heap
- **retarget.c** — Full newlib replacement (`-nostdlib`): DW UART 16550 driver, lightweight printf, bump allocator

### R1S3P5 (XuanTie FPGA)

`Platform/R1S3P5/` provides baremetal runtime for the R1S3P5 XuanTie FPGA (smartl bitstream):

- **startup.S** — E907 reset handler with misaligned load/store trap handler. The R1S3P5 FPGA does not support hardware misaligned memory access (unlike the D133CBS silicon), so the trap handler emulates misaligned `lw`/`lh`/`sw`/`sh` and T-HEAD vendor instructions (`th.lrw`, `th.lwia`, `th.srw`, `th.swia`) using byte-level access.
- **linker.ld** — SRAM layout: 192KB ISRAM (0x00000000) + 768KB DSRAM (0x20000000)
- **retarget.c** — DW UART 16550 driver for smartl FPGA (UART @ 0x40015000)

To add support for another board, create a `Platform/<board>/` directory with these three files.

## Performance Reports

| File | Content |
|------|---------|
| `Results/D133CBS/bench-full.md` | D133CBS full benchmark data (all shapes) |
| `Results/D133CBS/bench-typical.md` | D133CBS typical-shape benchmark data |
| `Results/R1S3P5/bench-full.md` | R1S3P5 FPGA full benchmark data (all shapes) |
| `Results/R1S3P5/bench-typical.md` | R1S3P5 FPGA typical-shape benchmark data |
| `Results/R1S3P5-vs-D133CBS.md` | Cross-platform performance comparison |
