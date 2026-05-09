# CMSIS-NN for RISC-V 架构文档

> 版本: V.18.1.0 | 日期: 2026-04-09 | 目标架构: RISC-V Cores

## 1. 项目概述

CMSIS-NN for RISC-V 是 ARM CMSIS-NN 高效神经网络内核库的 RISC-V 移植版本，针对支持 P 扩展 (zpn v0.9.4) DSP 指令集的 RISC-V 处理器进行了优化。已在玄铁 e907 内核上验证通过。

该库遵循 TensorFlow Lite for Microcontrollers 的 [int8](https://www.tensorflow.org/lite/performance/quantization_spec) 和 int16 量化规范，可直接用作 TFLite Micro 推理引擎的算子后端。

### 1.1 设计目标

- **高效推理**: 面向资源受限的 RISC-V MCU，提供低延迟的量化神经网络推理内核
- **双路径架构**: 纯 C 通用实现 + RISC-V P 扩展 DSP 加速实现，自动选择最优路径
- **零依赖**: 库本身无操作系统依赖，可链接至任何 RTOS 或裸机项目
- **模块化构建**: CMake 模块化选项，可按需裁剪功能模块以最小化代码体积

### 1.2 量化方案支持

| 数据类型 | 描述 | 典型用途 |
|----------|------|----------|
| int4 (s4) | 4-bit 有符号整数 (两个 int4 打包在一个 int8 中) | 权重压缩 |
| int8 (s8) | 8-bit 有符号整数 | 标准量化推理 |
| int16 (s16) | 16-bit 有符号整数 | 高精度量化推理 |
| q7 / q15 | 7-bit / 15-bit 定点 (遗留格式) | 激活函数 |
| uint8 (u8) | 8-bit 无符号整数 | Softmax 输出 |

---

## 2. 目录结构

```
CMSIS-NN/
├── CMakeLists.txt              # 顶层 CMake 配置，生成 libcmsis-nn.a
├── README.md                   # 项目说明与使用指南
├── LICENSE                     # Apache 2.0 许可证
├── .clang-format               # 代码格式化规则
│
├── Include/                    # 公共头文件
│   ├── riscv_nnfunctions.h         # 主 API 声明 (所有公共函数)
│   ├── riscv_nnsupportfunctions.h  # 支持函数声明
│   ├── riscv_nn_types.h            # 数据类型与结构体定义
│   ├── riscv_nn_math_types.h       # 数学类型与编译器宏
│   ├── riscv_nn_tables.h           # 预计算查找表
│   └── Internal/
│       └── riscv_nn_compiler.h     # 编译器特定宏与 DSP 内联汇编
│
├── Source/                     # 内核实现源文件
│   ├── CMakeLists.txt              # 模块化构建选项
│   ├── ActivationFunctions/        # 激活函数
│   ├── BasicMathFunctions/         # 逐元素数学运算
│   ├── ConcatenationFunctions/     # 拼接运算
│   ├── ConvolutionFunctions/       # 卷积运算 (含深度卷积、转置卷积)
│   ├── FullyConnectedFunctions/    # 全连接层
│   ├── LSTMFunctions/              # LSTM 循环网络层
│   ├── NNSupportFunctions/         # 底层支持函数 (矩阵乘、量化工具)
│   ├── PadFunctions/               # 填充运算
│   ├── PoolingFunctions/           # 池化运算
│   ├── ReshapeFunctions/           # 重塑运算
│   ├── SoftmaxFunctions/           # Softmax 运算
│   ├── SVDFunctions/               # SVDF 层
│   └── TransposeFunctions/         # 转置运算
│
├── Tests/                      # 测试框架
│   └── UnitTest/
│       ├── CMakeLists.txt          # 测试构建配置
│       ├── TestCases/              # 按算子组织的测试用例
│       │   ├── test_riscv_*/       # 各算子测试目录
│       │   ├── TestData/           # 自动生成的测试数据 (.h)
│       │   └── Common/             # 共享测试工具
│       ├── Unity/                  # Unity v2.5.0 测试框架
│       ├── generate_test_data.py   # 测试数据生成脚本
│       └── *.py                    # 各模块测试配置脚本
│
└── docs/                       # 项目文档
    ├── architecture.md             # 架构文档 (本文件)
    └── api_reference.md            # API 接口文档
```

---

## 3. 模块架构

### 3.1 模块依赖关系

```
┌─────────────────────────────────────────────────────────┐
│                    应用层 / TFLite Micro                  │
└────────────────────────┬────────────────────────────────┘
                         │ 调用公共 API
                         ▼
┌─────────────────────────────────────────────────────────┐
│                 riscv_nnfunctions.h                      │
│            (公共 API 层 - 98 个公共函数)                    │
│                                                         │
│  ┌──────────┐ ┌──────────┐ ┌────────┐ ┌──────────────┐  │
│  │卷积函数   │ │全连接函数 │ │池化函数 │ │激活/数学函数  │  │
│  │(Conv2D   │ │(FC, BMM) │ │(Avg,   │ │(ReLU, Add,  │  │
│  │ DW, Trans)│ │          │ │ Max)   │ │ Mul, MinMax)│  │
│  └────┬─────┘ └────┬─────┘ └───┬────┘ └──────┬───────┘  │
│       │            │           │              │          │
│  ┌────┴────┐ ┌─────┴────┐ ┌───┴────┐ ┌──────┴───────┐  │
│  │Softmax  │ │SVDF      │ │LSTM    │ │Pad/Reshape/  │  │
│  │         │ │          │ │        │ │Concat/Trans  │  │
│  └────┬────┘ └────┬─────┘ └───┬────┘ └──────┬───────┘  │
│       │           │           │              │          │
└───────┴───────────┴───────────┴──────────────┴──────────┘
                         │
                         │ 调用内部支持函数
                         ▼
┌─────────────────────────────────────────────────────────┐
│           riscv_nnsupportfunctions.h                    │
│          (内部支持层 - 矩阵运算内核)                       │
│                                                         │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────────┐ │
│  │矩阵乘法内核   │ │数据转换/打包  │ │量化/反量化工具   │ │
│  │mat_mult_*    │ │read_and_pad  │ │requantize       │ │
│  │vec_mat_*     │ │s8_to_s16     │ │doubling_high_*  │ │
│  └──────────────┘ └──────────────┘ └──────────────────┘ │
└────────────────────────┬────────────────────────────────┘
                         │
                         │ 调用 DSP 内联汇编
                         ▼
┌─────────────────────────────────────────────────────────┐
│           riscv_nn_compiler.h (Internal/)               │
│         (硬件抽象层 - RISC-V P 扩展 DSP 指令)              │
│                                                         │
│  SMLAD, SMULBB, SMULTT, SXTB16, QADD, PKBB16 ...      │
└─────────────────────────────────────────────────────────┘
```

### 3.2 功能模块说明

| 模块 | 源文件数 | 主要功能 | 对应算子 |
|------|---------|----------|---------|
| ConvolutionFunctions | 38 | 标准/深度/转置卷积及矩阵乘法内核 | Conv2D, DepthwiseConv2D, TransposeConv2D |
| NNSupportFunctions | 28 | 底层矩阵运算、数据转换、量化工具 | (内部支持) |
| FullyConnectedFunctions | 11 | 全连接层及批量矩阵乘法 | FullyConnected, BatchMatMul |
| BasicMathFunctions | 9 | 逐元素加法、乘法、最小值、最大值 | Add, Mul, Minimum, Maximum |
| PoolingFunctions | 6 | 平均池化、最大池化 | AvgPool, MaxPool |
| SoftmaxFunctions | 5 | Softmax 归一化 | Softmax |
| ActivationFunctions | 4 | ReLU、ReLU6 及通用激活函数 | ReLU, ReLU6 |
| ConcatenationFunctions | 4 | 沿不同维度的拼接 | Concatenation |
| SVDFunctions | 3 | 奇异值分解滤波器 | SVDF |
| LSTMFunctions | 2 | 单向 LSTM | LSTM |
| PadFunctions | 1 | 零填充 | Pad |
| TransposeFunctions | 1 | 维度转置 | Transpose |
| ReshapeFunctions | 1 | 维度重塑 | Reshape |

---

## 4. 构建系统

### 4.1 CMake 构建架构

构建系统基于 CMake 3.15+，采用分层模块化设计：

```
CMakeLists.txt (顶层)
├── 定义 cmsis-nn 静态库目标
├── 设置编译优化级别 (-Ofast)
├── 导出 Include/ 为公共头文件路径
└── Source/CMakeLists.txt (模块层)
    ├── 定义 13 个可选功能模块开关 (默认全部开启)
    ├── 添加 CMSIS-Core 头文件依赖
    └── 各功能目录/CMakeLists.txt (文件层)
        └── 使用 file(GLOB) 收集 .c 源文件
```

### 4.2 模块开关

所有模块默认开启。通过 CMake 选项可按需裁剪：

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
option(NNSUPPORT       "NN Support"        ON)  # 其他模块的公共依赖
```

使用示例 — 仅构建卷积和全连接模块：

```sh
cmake -S . -B build \
  -DCONCATENATION=OFF -DACTIVATION=OFF -DPOOLING=OFF \
  -DSOFTMAX=OFF -DBASICMATHSNN=OFF -DRESHAPE=OFF \
  -DSVDF=OFF -DLSTM=OFF -DPAD=OFF -DTRANSPOSE=OFF \
  ...
```

### 4.3 构建产物

| 产物 | 说明 |
|------|------|
| `libcmsis-nn.a` | 静态库，链接到 RTOS 或裸机项目 |
| `Include/` | 公共头文件目录，使用 `target_include_directories(... PUBLIC)` 导出 |

### 4.4 典型编译命令

```sh
# 裸机工具链 (RTOS 集成)
cmake -S . -B build \
  -DCMAKE_SYSTEM_NAME=Generic \
  -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
  -DCMAKE_C_COMPILER=riscv64-unknown-elf-gcc \
  -DCMAKE_C_FLAGS="-mcpu=e907fdp -mabi=ilp32"

cmake --build build
```

---

## 5. DSP 优化架构

### 5.1 双路径执行模型

库中所有计算密集型函数均采用**条件编译双路径**设计：

```c
void riscv_some_function(...)
{
#if defined(RISCV_MATH_DSP)
    // 快速路径: 使用 RISC-V P 扩展 DSP 指令
    // 每次处理 2-4 个元素，利用 SIMD-like 并行
    ...
#else
    // 回退路径: 纯 C 标量实现
    // 逐元素处理，适用于所有 RISC-V 处理器
    ...
#endif
}
```

### 5.2 DSP 宏自动检测

编译器检测机制定义在 `Include/riscv_nn_math_types.h` 中：

```c
// 自动检测 RISC-V P 扩展支持
#if defined(__riscv) && (defined(__riscv_dsp) || defined(__riscv_p) || defined(__riscv_zpn))
    #ifndef RISCV_MATH_DSP
        #define RISCV_MATH_DSP 1
    #endif
#endif
```

当使用支持 P 扩展的工具链（如 `-mcpu=e907fdp`）编译时，编译器自动设置对应宏，无需手动配置。

### 5.3 DSP 指令映射

库通过内联汇编将 RISC-V P 扩展指令封装为 C 宏，以统一的接口供算子内核调用：

| 封装宏 | RISC-V P 扩展指令 | 功能 |
|--------|-------------------|------|
| `SMLAD(a, b, c)` | `kmada` | 双路 16-bit 乘加累加 |
| `SMULBB(a, b)` | `smbb16` | 低半字乘法 |
| `SMULTT(a, b)` | `smtt16` | 高半字乘法 |
| `SMLABB(a, b, c)` | `kmabb` | 低半字乘加 |
| `SMLATT(a, b, c)` | `kmatt` | 高半字乘加 |
| `SXTB16(a)` | `sunpkd820` | 符号扩展字节到半字 (byte0, byte2) |
| `ZUNPKD810(a)` | `zunpkd810` | 零扩展字节到半字 |
| `SADD16(a, b)` | `add16` | 并行 16-bit 加法 |
| `QADD(a, b)` | `kaddw` | 饱和加法 |
| `PKHBT(a, b)` | `pkbb16` | 半字打包 (低-低) |
| `PKHTB(a, b)` | `pktt16` | 半字打包 (高-高) |
| `SMAX8(a, b)` | `smax8` | 并行字节级最大值 |
| `SMIN16(a, b)` | `smin16` | 并行 16-bit 最小值 |

### 5.4 DSP 优化覆盖

约 43% 的源文件 (49/113) 包含 DSP 优化路径。优化主要集中在：

- **矩阵乘法内核** (`riscv_nn_mat_mult_*`, `riscv_nn_vec_mat_mult_*`): 使用双路 MAC 指令实现 2 倍吞吐
- **卷积运算** (`riscv_convolve_*`, `riscv_depthwise_conv_*`): im2col + DSP 加速 GEMM
- **池化运算** (`riscv_avgpool_*`): 饱和累加
- **逐元素运算** (`riscv_elementwise_*`): 并行处理 2-4 个元素
- **数据转换** (`riscv_s8_to_s16_*`): 字节解包加速

### 5.5 Buffer Size 双版本函数

每个需要额外缓冲区的算子提供两个缓冲区大小计算函数：

| 函数后缀 | 用途 |
|----------|------|
| `_get_buffer_size()` | 标准版本，在目标 RISC-V 上编译时使用，自动检测 DSP 能力 |
| `_get_buffer_size_dsp()` | DSP 版本，在宿主机交叉编译时使用，强制返回 DSP 路径所需的缓冲区大小 |

---

## 6. 卷积实现策略

卷积是神经网络中计算量最大的算子，库中采用多层优化策略：

### 6.1 Wrapper 自动选择

`riscv_convolve_wrapper_s8()` 等 wrapper 函数根据卷积参数自动选择最优内核：

```
riscv_convolve_wrapper_s8()
  ├── kernel=1x1, stride=1 → riscv_convolve_1x1_s8_fast()
  ├── kernel=1xN           → riscv_convolve_1_x_n_s8()
  └── 通用情况              → riscv_convolve_s8()
```

### 6.2 im2col + GEMM 流水线

标准卷积的实现步骤：

1. **im2col**: 将输入特征图的每个感受野展开为列向量
2. **GEMM**: 展开的输入矩阵与权重矩阵做通用矩阵乘法
3. **量化**: 对累加结果应用乘法器和移位进行反量化
4. **激活裁剪**: 应用 min/max 激活约束

为减少内存占用，im2col 采用**分块策略**——每次仅展开少量列，随后立即执行 GEMM。

### 6.3 特殊卷积变体

| 变体 | 优化要点 |
|------|----------|
| 1x1 Fast | 跳过 im2col，直接做矩阵乘法 |
| 1xN | 针对一维卷积的内存访问优化 |
| 3x3 Depthwise | 针对 3x3 深度卷积的展开内核 |
| Depthwise Opt | 针对特定 depth_multiplier 的优化版本 |
| Even s4 | 偶数输入通道的 int4 加速版本 |

---

## 7. 内存管理模型

### 7.1 零动态分配

库**不执行任何动态内存分配** (`malloc`/`free`)。所有临时缓冲区由调用者预分配并通过 `cmsis_nn_context` 传入：

```c
// 1. 查询所需缓冲区大小
int32_t buf_size = riscv_convolve_s8_get_buffer_size(&input_dims, &filter_dims);

// 2. 调用者分配缓冲区
uint8_t buf[buf_size];  // 栈分配或静态分配

// 3. 传入上下文
cmsis_nn_context ctx = { .buf = buf, .size = buf_size };
riscv_convolve_s8(&ctx, &conv_params, ...);
```

### 7.2 缓冲区用途

| 算子类别 | 缓冲区用途 |
|---------|-----------|
| 卷积 | im2col 列缓冲区 |
| 平均池化 | 累加器缓冲区 |
| 全连接 | 权重重排缓冲区 |
| SVDF | 中间状态缓冲区 |
| 转置卷积 | 反转权重缓冲区 |

无需缓冲区的算子 (如 ReLU、MaxPool、Reshape)，`ctx.buf` 可设为 `NULL`，`ctx.size` 设为 `0`。

---

## 8. 测试框架

### 8.1 测试架构

```
Tests/UnitTest/
├── Unity/                   # 测试框架 (Unity v2.5.0)
├── TestCases/
│   ├── test_riscv_<op>/     # 各算子测试目录
│   │   ├── test_riscv_<op>.c        # 测试函数实现
│   │   ├── CMakeLists.txt           # 测试目标构建规则
│   │   └── Unity/
│   │       ├── unity_test_riscv_<op>.c          # Unity 注册入口
│   │       └── TestRunner/
│   │           └── unity_test_riscv_<op>_runner.c  # 自动生成的测试运行器
│   └── TestData/            # 预生成的测试向量 (.h)
├── generate_test_data.py    # TensorFlow 模型生成测试数据
└── *_settings.py            # 各模块测试参数配置
```

### 8.2 测试执行方式

测试使用 **QEMU 用户态模拟** 进行功能验证：

- 使用裸机工具链 (`riscv64-unknown-elf-gcc`) 编译
- 静态链接 newlib 的 Linux syscall stub
- 在 `qemu-riscv32 -cpu e907fdp` 用户态模式下运行
- 通过 CTest 管理和执行测试套件

这种方式无需硬件、链接脚本或 UART 驱动，即可验证算子正确性。

### 8.3 测试覆盖

当前共 59 个 `test_riscv_*` 测试目录，覆盖所有算子类别：

- 卷积: convolve_s4, convolve_s8, convolve_s16, convolve_1x1_s8_fast, convolve_1_x_n_s8, ...
- 深度卷积: depthwise_conv_s8, depthwise_conv_s16, depthwise_conv_3x3_s8, ...
- 全连接: fully_connected_s4, fully_connected_s8, fully_connected_s16, ...
- 池化: avgpool_s8, avgpool_s16, max_pool_s8, max_pool_s16
- 激活: relu_q7, relu_q15, relu6_s8, nn_activation_s16
- 逐元素: elementwise_add_s8, elementwise_add_s16, elementwise_mul_s8, ...
- 其他: softmax_s8, softmax_s16, lstm_unidirectional_s8, svdf_s8, pad_s8, ...

### 8.4 添加新测试

1. 创建 `Tests/UnitTest/TestCases/test_riscv_<op>/` 目录
2. 编写 `test_riscv_<op>.c` 测试文件
3. 添加 `Unity/unity_test_riscv_<op>.c` 注册入口
4. 添加 `Unity/TestRunner/unity_test_riscv_<op>_runner.c` 运行器
5. 添加 `CMakeLists.txt` 定义构建目标
6. 在 `Tests/UnitTest/CMakeLists.txt` 中添加 `add_subdirectory(TestCases/test_riscv_<op>)`

---

## 9. 文件命名规范

### 9.1 源文件

所有源文件使用 `riscv_` 前缀替代原始 ARM 版本的 `arm_` 前缀：

```
riscv_<function_name>.c
```

示例: `riscv_convolve_s8.c`, `riscv_nn_mat_mult_nt_t_s8.c`

### 9.2 公共头文件

```
riscv_nn<category>.h
```

### 9.3 函数命名

公共 API 函数遵循统一命名模式：

```
riscv_<operation>_<datatype>[_<variant>]()
riscv_<operation>_<datatype>_get_buffer_size[_dsp]()
```

示例:
- `riscv_convolve_s8()` — 标准 int8 卷积
- `riscv_convolve_1x1_s8_fast()` — 1x1 卷积快速版
- `riscv_convolve_s8_get_buffer_size()` — 查询缓冲区大小
- `riscv_convolve_s8_get_buffer_size_dsp()` — DSP 版缓冲区大小

支持函数使用 `riscv_nn_` 前缀:
- `riscv_nn_mat_mult_nt_t_s8()` — 内部矩阵乘法内核
- `riscv_nn_vec_mat_mult_t_s8()` — 向量-矩阵乘法内核

---

## 10. TensorFlow Lite Micro 集成

### 10.1 算子映射

| TFLite 算子 | CMSIS-NN 函数 (推荐使用 wrapper) |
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

### 10.2 张量布局

所有张量均使用 **NHWC** (批次-高度-宽度-通道) 布局，与 TensorFlow Lite 一致：

- 输入张量: `[N, H, W, C_IN]`
- 滤波器张量: `[C_OUT, HK, WK, C_IN]`
- 输出张量: `[N, H, W, C_OUT]`
- 偏置张量: `[C_OUT]`

### 10.3 量化参数

量化遵循 TFLite 规范：

- **int8**: 非对称量化，`input_offset` = -zero_point
- **int16**: 对称量化，`input_offset` = 0, `output_offset` = 0
- **int4**: 权重使用 4-bit 量化，激活值使用 8-bit 量化
- **Per-channel**: 每个输出通道独立的 multiplier 和 shift
- **Per-tensor**: 整个张量共享一组 multiplier 和 shift
