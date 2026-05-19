# CMSIS-NN 性能基准测试

CMSIS-NN 算子在 RISC-V（E907）上的性能基准测试套件。通过 GDB 远程调试在真实硬件上运行，对比 DSP（P 扩展）和非 DSP 路径的性能差异。

## 目录结构

```
BenchmarkTest/
├── CMakeLists.txt                  # 顶层 CMake，管理所有 benchmark 目标
├── toolchain-riscv-gcc.cmake       # RISC-V 交叉编译工具链文件
├── benchmarks_gdb_d133cbs.sh       # D133CBS 板卡的构建+运行脚本
├── benchmarks_gdb_r1s3p5.sh        # R1S3P5 FPGA 的构建+运行脚本
├── BenchmarkCases/
│   ├── bench_framework.h           # Benchmark 框架（计时、输出格式）
│   ├── bench_cycle_count.h         # rdcycle 封装
│   ├── bench_convolve_s8/          # 每个算子一个目录
│   ├── bench_depthwise_conv_s8/
│   ├── bench_ds_cnn_s_s8/          # 端到端模型推理（DS-CNN-S）
│   ├── ...                         # 共 35 个 benchmark
│   └── bench_transpose_s8/
├── Platform/
│   ├── D133CBS/                    # D133CBS 板卡支持（ArtInChip）
│   │   ├── startup.S
│   │   ├── linker.ld
│   │   └── retarget.c
│   └── R1S3P5/                     # R1S3P5 FPGA 支持（玄铁 smartl）
│       ├── startup.S               # 包含非对齐访问陷阱处理
│       ├── linker.ld
│       └── retarget.c
└── Results/
    ├── D133CBS/
    │   ├── bench-full.md           # 全量 benchmark 数据（所有 shape）
    │   └── bench-typical.md        # 典型 shape benchmark 数据
    ├── R1S3P5/
    │   ├── bench-full.md           # 全量 benchmark 数据（所有 shape）
    │   └── bench-typical.md        # 典型 shape benchmark 数据
```

## 前置条件

| 依赖 | 最低版本 | 说明 |
|------|----------|------|
| riscv64-unknown-elf-gcc | 14.x | 需支持 `-mcpu=e907fdp`（P 扩展） |
| CMake | 3.15 | 构建系统 |
| GDB + Debug Server | — | GDB 远程连接目标板（如 CKLink DebugServer） |

## 快速开始

确保调试服务器已连接到目标板（如 CKLink DebugServer），并在另一个终端监控 UART 输出（如 `minicom`）。

### D133CBS

```bash
# 完整流程：构建 DSP + non-DSP，通过 GDB 加载并运行
./benchmarks_gdb_d133cbs.sh --target=<IP>:<PORT>

# 跳过构建，运行已有的 ELF
./benchmarks_gdb_d133cbs.sh --target=<IP>:<PORT> --no-build

# 仅运行 DSP benchmark
./benchmarks_gdb_d133cbs.sh --target=<IP>:<PORT> --dsp-only
```

### R1S3P5 FPGA

```bash
# 完整流程：构建 DSP + non-DSP，通过 GDB 加载并运行
./benchmarks_gdb_r1s3p5.sh --target=<IP>:<PORT>

# 仅运行单个 benchmark，延长等待时间
./benchmarks_gdb_r1s3p5.sh --target=<IP>:<PORT> --dsp-only \
                    --only=bench_ds_cnn_s_s8 --wait=30
```

`--target` 也可通过环境变量设置：

```bash
export GDB_TARGET=192.168.1.100:3334
./benchmarks_gdb_d133cbs.sh
```

### 脚本选项

```
--target=HOST:PORT    GDB 远程目标（必填，或设置 GDB_TARGET 环境变量）
--no-build            跳过构建，运行已有 ELF
--dsp-only            仅运行 DSP benchmark
--nodsp-only          仅运行非 DSP benchmark
--wait=SEC            每个 benchmark 等待时间（默认：D133CBS 5秒，R1S3P5 8秒）
--only=NAME           仅运行指定 benchmark（如 bench_softmax_s8）
--gdb=PATH            GDB 可执行文件路径（默认：${CROSS_COMPILE}gdb）
--platform=DIR        平台支持目录
--uart=ADDR           UART 基地址
--clean               清除构建目录并退出
```

## 构建系统

### DSP 与非 DSP

两种变体仅 `-mcpu` 标志不同，产出独立的构建目录：

| 变体 | 编译标志 | 构建目录 | 说明 |
|------|---------|----------|------|
| DSP | `-mcpu=e907fdp` | `build-rtos-dsp/`（D133CBS）/ `build-fpga-dsp/`（R1S3P5） | 启用 P 扩展，使用 SMAQA 等 SIMD 指令 |
| 非 DSP | `-mcpu=e907fd` | `build-rtos-nodsp/`（D133CBS）/ `build-fpga-nodsp/`（R1S3P5） | 标量 C 回退路径 |

### CMake 选项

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

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `CMSIS_PATH` | （必填） | CMSIS-NN 仓库根路径 |
| `BUILD_RTOS` | OFF | ON = 裸机 ELF（链接 startup + retarget）；OFF = 静态链接 |
| `CPU` | e907fdp | 传递给 `-mcpu=`，控制 P 扩展开启 |
| `PLATFORM_DIR` | Platform/D133CBS | 板卡支持目录（startup.S, linker.ld, retarget.c） |
| `BENCH_UART_BASE` | （平台相关） | D133CBS: 0x18710000，R1S3P5: 0x40015000 |
| `BENCH_UART_DIVISOR` | — | UART 波特率分频：uart_clk / (16 * baud) |
| `CROSS_COMPILE` | riscv64-unknown-elf- | 工具链前缀 |

## Benchmark 框架

### 计时方式

直接使用 RISC-V `rdcycle` 指令读取硬件周期计数器：

- 每个用例运行 **1 次预热 + 5 次测量** 迭代
- 报告最小 / 平均 / 最大周期数
- CPU 频率：480 MHz（可通过 `BENCH_CPU_FREQ_HZ` 宏配置）

### 输出格式

每个 benchmark 通过 UART 输出 CSV 格式结果：

```
BENCH_SHAPE,convolve_s8_basic,in=5x5x4,k=2x2,s=1x1,out=5x5x4
BENCH_RESULT,convolve_s8_basic,12345,12400,12500,5
```

字段：`名称, 最小周期, 平均周期, 最大周期, 迭代次数`

## Benchmark 列表

### 单算子 Benchmark（34 个）

| 类别 | Benchmark | 说明 |
|------|-----------|------|
| **卷积** | bench_convolve_s8 | 标准卷积 int8 |
| | bench_convolve_1x1_s8_fast | 1x1 卷积快速路径 |
| | bench_convolve_1_x_n_s8 | 1xN 卷积 |
| | bench_convolve_s16 | 标准卷积 int16 |
| | bench_convolve_s4 | 标准卷积 int4 |
| **深度卷积** | bench_depthwise_conv_s8 | 深度可分离卷积 int8 |
| | bench_depthwise_conv_s16 | 深度可分离卷积 int16 |
| | bench_depthwise_conv_s4 | 深度可分离卷积 int4 |
| **转置卷积** | bench_transpose_conv_s8 | 转置卷积 int8 |
| | bench_reverse_transpose_conv_s8 | 反向转置卷积 int8 |
| **全连接** | bench_fully_connected_s8 | 全连接层 int8 |
| | bench_fully_connected_s16 | 全连接层 int16 |
| | bench_fully_connected_s4 | 全连接层 int4 |
| **池化** | bench_avgpool_s8 | 平均池化 int8 |
| | bench_avgpool_s16 | 平均池化 int16 |
| | bench_max_pool_s8 | 最大池化 int8 |
| | bench_max_pool_s16 | 最大池化 int16 |
| **激活** | bench_softmax_s8 | Softmax int8 |
| | bench_softmax_s16 | Softmax int16 |
| | bench_relu_s8 | ReLU int8 |
| | bench_nn_activation_s16 | 通用激活 int16 |
| **逐元素** | bench_elementwise_add_s8 | 逐元素加法 int8 |
| | bench_elementwise_add_s16 | 逐元素加法 int16 |
| | bench_elementwise_mul_s8 | 逐元素乘法 int8 |
| | bench_elementwise_mul_s16 | 逐元素乘法 int16 |
| | bench_maximum_minimum_s8 | 逐元素最大/最小 int8 |
| **RNN** | bench_lstm_unidirectional_s8 | 单向 LSTM int8 |
| | bench_lstm_unidirectional_s16 | 单向 LSTM int16 |
| | bench_svdf_s8 | SVDF int8 |
| | bench_svdf_state_s16_s8 | SVDF（状态 int16 / 权重 int8） |
| **矩阵** | bench_batch_matmul_s8 | 批量矩阵乘法 int8 |
| **数据** | bench_pad_s8 | 填充 int8 |
| | bench_transpose_s8 | 转置 int8 |
| | bench_concatenation_s8 | 拼接 int8 |

### 端到端模型推理（1 个）

| Benchmark | 说明 |
|-----------|------|
| bench_ds_cnn_s_s8 | DS-CNN-S 关键词检测模型，12 层端到端推理 |

## 平台支持

### D133CBS（ArtInChip）

`Platform/D133CBS/` 提供 D133CBS 板卡的裸机运行时：

- **startup.S** — E907 复位处理：I/D-Cache、FPU、中断向量初始化；清零 BSS 并跳转到 main
- **linker.ld** — SRAM 布局：256KB 代码（0x30040000）+ 768KB 数据（0x30080000），32KB 堆
- **retarget.c** — 完整 newlib 替代（`-nostdlib`）：DW UART 16550 驱动、轻量 printf、bump 分配器

### R1S3P5（玄铁 FPGA）

`Platform/R1S3P5/` 提供 R1S3P5 玄铁 FPGA（smartl 比特流）的裸机运行时：

- **startup.S** — E907 复位处理，包含非对齐 load/store 陷阱处理。R1S3P5 FPGA 不支持硬件非对齐内存访问（与 D133CBS 硅片不同），因此陷阱处理使用字节级访问模拟非对齐的 `lw`/`lh`/`sw`/`sh` 及 T-HEAD 厂商指令（`th.lrw`、`th.lwia`、`th.srw`、`th.swia`）。
- **linker.ld** — SRAM 布局：192KB ISRAM（0x00000000）+ 768KB DSRAM（0x20000000）
- **retarget.c** — smartl FPGA 的 DW UART 16550 驱动（UART @ 0x40015000）

要添加其他板卡支持，创建 `Platform/<board>/` 目录并包含这三个文件即可。

## 性能报告

| 文件 | 内容 |
|------|------|
| `Results/D133CBS/bench-full.md` | D133CBS 全量 benchmark 数据（所有 shape） |
| `Results/D133CBS/bench-typical.md` | D133CBS 典型 shape benchmark 数据 |
| `Results/R1S3P5/bench-full.md` | R1S3P5 FPGA 全量 benchmark 数据（所有 shape） |
| `Results/R1S3P5/bench-typical.md` | R1S3P5 FPGA 典型 shape benchmark 数据 |
