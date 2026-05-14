# DS-CNN-S模型在 R1S3P5 FPGA 的推理性能优化报告

## 摘要

本报告记录 DS-CNN-S 关键词识别模型在 R1S3P5 XuanTie FPGA（CPU：E907 RISC-V, 2.526 MHz）上的推理性能优化过程与结果。

*   优化目标：DS-CNN-S 整网推理功能正确，性能 cycle 数与 D133CBS 量产芯片对齐

*   最终结果：推理 **4,691,304 cycles**（归一化 @480 MHz = 9.774 ms），较纯标量路径加速 **2.22x**


---

## 一、优化目标与评估环境

### 1.1 目标定义

DS-CNN-S 整网推理在 R1S3P5 FPGA 上功能正确、全部 case 通过，DSP cycle 数与 D133CBS 量产芯片对齐。

### 1.2 DS-CNN-S 模型结构

DS-CNN-S（Depthwise Separable CNN - Small）是 Google 提出的关键词识别（KWS）标准模型，输入为 MFCC 特征图（10×49×1，即 10 个频率 bin × 49 帧），输出 12 类关键词分类。

**网络层级结构（12 层）：**

| 层序 | 算子 | 输入形状 | 内核/参数 | 说明 |
| --- | --- | --- | --- | --- |
| 1 | conv2d | 10×49×1 | 4×10, stride 2, 64 ch | 标准 2D 卷积，特征提取 |
| 2 | depthwise\_conv2d | 25×5×64 | 3×3, stride 1, pad 1 | 深度卷积 |
| 3 | conv2d (1×1) | 25×5×64 | 1×1, 64 ch | 逐点卷积 |
| 4 | depthwise\_conv2d | 25×5×64 | 3×3, stride 1, pad 1 | 深度卷积 |
| 5 | conv2d (1×1) | 25×5×64 | 1×1, 64 ch | 逐点卷积 |
| 6 | depthwise\_conv2d | 25×5×64 | 3×3, stride 1, pad 1 | 深度卷积 |
| 7 | conv2d (1×1) | 25×5×64 | 1×1, 64 ch | 逐点卷积 |
| 8 | depthwise\_conv2d | 25×5×64 | 3×3, stride 1, pad 1 | 深度卷积 |
| 9 | conv2d (1×1) | 25×5×64 | 1×1, 64 ch | 逐点卷积 |
| 10 | avgpool | 25×5×64 | global | 全局平均池化 |
| 11 | fully\_connected | 64 | out=12 | 全连接分类 |
| 12 | softmax | 12 | — | 输出概率 |

**算子调用统计：**

| 算子 | 调用次数 | 占比说明 |
| --- | --- | --- |
| `riscv_convolve_wrapper_s8` | 5 | 含 1×1 快速路径、标准 conv、1×N 优化 |
| `riscv_depthwise_conv_wrapper_s8` | 4 | 含 3×3 快速路径 |
| `riscv_avgpool_s8` | 1 | 全局平均池化 |
| `riscv_fully_connected_s8` | 1 | 全连接层 |
| `riscv_softmax_s8` | 1 | 输出层 |

### 1.3 硬件平台与测试方法

| 项目 | 值 |
| --- | --- |
| 平台 | R1S3P5 XuanTie FPGA (smartl bitstream) |
| CPU | E907 RISC-V |
| 时钟 | 2.526 MHz (FPGA) |
| 指令集 | RV32IMAFDCP |
| DSP 扩展 | P extension (zpn0p9) |
| 编译器 | Xuantie-900-gcc V3.4.0 (GCC 14.3.0) |
| 优化级别 | \-Ofast |
| 计时方式 | rdcycle 指令（cycle-accurate，精度 1 周期） |
| 测量协议 | 1 次 warmup + 5 次有效测量，报告 min / max / avg |
| DSP 模式 | \-mcpu=e907fdp（P 扩展启用） |
| No-DSP 模式 | \-mcpu=e907fd（纯标量） |
| 非对齐访问 | 硬件支持（CSR\_MXSTATUS bit 31+30，startup.S 中启用） |

周期计数通过内联汇编直接读取硬件计数器，无软件开销：

```c
static inline uint32_t bench_get_cycle(void)
{
    uint32_t cycles;
    __asm__ volatile("rdcycle %0" : "=r"(cycles) : : "memory");
    return cycles;
}
```

### 1.4 FPGA 连接说明

| 项目 | 值 |
| --- | --- |
| bitfile | ftp://swftp01.damo.xrvm.cn/Test/Test/CPUBIT/smart\_v3/E907-smart-20mhz-R1S3P5-202504011518.bit |
| 申请FPGA类型 | fpga-smart\_v3 |
| 调试器 | T-Head DebugServer (CKLink) |
| 调试方式 | DebugServerConsole -ddc -rstwait 1000 -trst -port 1025 |

连接步骤：

1.  启动 T-Head DebugServer，连接 CKLink 到 FPGA

2.  串口终端监听 UART 输出：sudo minicom -D /dev/ttyUSB0 -C ./bench.log

3.  GDB 加载并运行：


```bash
cd Tests/BenchmarkTest
./benchmarks_gdb_r1s3p5.sh --target=10.63.56.49:1025
```
---

## 二、移植与优化历程

### 2.1 初始问题：24 个算子崩溃

将 CMSIS-NN benchmark 移植到 R1S3P5 FPGA 后，全量 198 个 case 中有 **24 个崩溃**（19 DSP + 5 NoDSP），程序挂死无输出。DS-CNN-S 整网推理依赖的卷积算子崩溃而无法运行。

### 2.2 根因分析

R1S3P5 FPGA 的 E907 实现 **默认不响应非对齐内存访问**（与 D133CBS 量产芯片不同）。GCC 为 `-mcpu=e907fdp` 定义了 `__riscv_misaligned_slow` 宏，使编译器生成直接 word load/store 指令（`lw`/`th.lrw`/`th.lwia`）。当访问地址非 4 字节对齐时，CPU 产生 misaligned 异常（mcause=0x30000004），但裸机 startup.S 中没有异常处理程序，程序进入 Default\_Handler 死循环。

验证实验确认：标准 `lw` 指令在 R1S3P5 默认配置下从非对齐地址加载会立即挂死。

### 2.3 失败的软件方案

| 方案 | 做法 | 结果 |
| --- | --- | --- |
| memcpy 强制字节访问 | 修改头文件，强制 memcpy 路径 | 修复崩溃但 DS-CNN **从 9.8 ms 暴跌到 27.6 ms**（2.81x 慢） |
| compiler barrier | 在读函数中插入 `__asm__ volatile` barrier | 无效 — 编译器改用 `th.lrw` 绕过 |
| 内联汇编 `lw` | 用 `__asm__("lw ...")` 强制标准指令 | 无效 — 标准 `lw` 在 FPGA 默认配置下也不支持非对齐 |

### 2.4 中间方案：软件 Trap Handler（已弃用）

在 `startup.S` 中添加 misaligned load/store 软件异常处理，用字节级访问模拟非对齐 word/halfword 操作（支持标准 RISC-V 与 T-HEAD 私有扩展 `th.lrw`/`th.lwia`/`th.srw`/`th.swia`）。

* 优点：所有 24 个崩溃修复，DS-CNN-S 性能无损（其布局天然 4 字节对齐）
* 缺点：trap handler 长达 **+823 行汇编**；对触发非对齐访问的算子（如 `depthwise_conv_s4_opt`、`transpose_conv_s8`）每次约 100–200 cycles 开销，造成 DSP 路径反而比标量路径慢 3×–10×

### 2.5 最终方案：启用硬件非对齐访问

R1S3P5 FPGA 的 E907 核 **实际具备硬件非对齐访问能力，但默认关闭**。通过在 `startup.S` 的 `Reset_Handler` 中向 `CSR_MXSTATUS` 写入 `0xc0408000`（bit 31 + bit 30），即可解锁硬件路径，让 word/halfword load/store 直接访问任意地址，无需软件介入。

```asm
/* Enable hardware misaligned access on R1S3P5 FPGA (bit31 + bit30). */
li      a0, 0xc0408000
csrs    CSR_MXSTATUS, a0
```

收益：

* 所有 24 个崩溃修复
* trap handler 完全移除（startup.S 净减 832 行）
* 之前因 trap 开销而表现为「DSP 反而变慢」的算子全部恢复正向加速（详见第四章）
* DS-CNN-S 性能与 trap handler 方案持平（其布局本就不触发 trap）
* **零 NN 源码改动**，仅修改平台启动代码

---

## 三、性能结果

### 3.1 端到端推理

| 测试用例 | DSP Cycles | DSP 延迟 @480 MHz | No-DSP Cycles | No-DSP 延迟 @480 MHz | 加速比 |
| --- | --- | --- | --- | --- | --- |
| ds_cnn_s_s8_inference | **4,691,304** | **9.774 ms** | 10,435,003 | 21.740 ms | **2.22x** |

> 5 次测量周期数波动 < 600 周期（< 0.013%），测量结果高度稳定。

### 3.2 与 D133CBS 量产芯片对比

| 平台 | 时钟 | DSP Cycles | 归一化延迟 @480 MHz | 加速比 |
| --- | --- | --- | --- | --- |
| D133CBS（量产芯片） | 480 MHz | 4,745,756 | 9.887 ms | 2.20x |
| **R1S3P5（FPGA）** | **2.526 MHz** | **4,691,304** | **9.774 ms** | **2.22x** |
| 差异 | — | **−1.15%** | — | — |

> R1S3P5 FPGA 的 DSP cycle 数比 D133CBS 少 1.15%，说明硬件非对齐访问下两个平台行为几乎一致；DS-CNN-S 所有层使用 64 channel（4 的倍数），im2col 缓冲区天然 4 字节对齐，不会高频触发非对齐访问。

### 3.3 DS-CNN-S 各层算子加速分析

| 算子 | 调用次数 | 对应单算子测试 | 加速比 | 说明 |
| --- | --- | --- | --- | --- |
| riscv_convolve_wrapper\_s8 | 5 | convolve_s8、convolve_1x1_s8_fast、convolve_1_x_n_s8 | 1.98x ~ 2.96x | 含 1×1 快速路径、1×N 行向量优化 |
| riscv_depthwise_conv_wrapper_s8 | 4 | depthwise_conv_s8\_3×3 | 1.56x | DS-CNN-S 使用 3×3 快速路径 |
| riscv_avgpool_s8 | 1 | avgpool\_s8 | 1.56x | int8 量化平均池化 |
| riscv_fully_connected\_s8 | 1 | fully_connected_s8 | 2.34x | int8 全连接层 |
| riscv_softmax_s8 | 1 | softmax\_s8 | 1.15x | int8 softmax |

### 3.4 DSP 加速原理

| 操作 | 标量路径 | DSP 路径 | 说明 |
| --- | --- | --- | --- |
| 4 个 int8 MAC | ~8 条指令 | **SMAQA 1 条** | 4 对 int8 乘加一步完成 |
| 偏移处理 | 逐元素加法 | 预融合到 bias | 热循环中零开销 |
| requantize | 多指令 64-bit 乘移位 | **KWMMUL\_U 1 条** | 覆盖全部量化输出 |
| 16-bit 并行操作 | 逐元素 | SMAX16/SMIN16/SXTAB16 | 池化、激活中 2 路并行 |

---

## 四、硬件方案对其他模型的全局收益

启用硬件非对齐访问后，原本受软件 trap handler 拖累的 DSP 算子全部恢复正向加速。改善最显著的几个 typical case：

| 算子 | 旧 DSP 加速比（trap handler） | 新 DSP 加速比（硬件） | DSP cycle 改善 |
| --- | ---: | ---: | ---: |
| `depthwise_conv_s4_opt_typical` | 0.30x | **1.47x** | 4.87× 削减 |
| `transpose_conv_s8_typical` | 0.20x | **1.44x** | 7.10× 削减 |
| `convolve_1x1_s8_fast_kernel1x1` | 0.20x | **1.83x** | 9.07× 削减 |
| `fully_connected_s16_fully_connected_int16` | 0.29x | **2.59x** | 8.92× 削减 |
| `transpose_conv_s8_transpose_conv_1` | 0.19x | **1.54x** | 8.16× 削减 |
| `depthwise_conv_s4_opt_2` | 0.12x | **1.30x** | 10.92× 削减 |

DS-CNN-S 整网未受影响（其 64-channel 布局天然 4 字节对齐，从未触发 trap），但其他模型——尤其是包含奇数 channel、s4/transpose 等 channel-major im2col 路径的网络——现在也能稳定获得 DSP 加速。

> 详细数据见同目录 `bench-full.md` 与 `bench-typical.md`。198 个单算子 case 中加速档（>1.0x）从 133 增加到 167；38 个 typical case 中加速档从 31 增加到 33（depthwise_conv_s4_opt_typical 与 transpose_conv_s8_typical 翻转为正向加速）。

---

## 五、修改清单

| 文件 | 修改内容 | 改动量 |
| --- | --- | --- |
| `Tests/BenchmarkTest/Platform/R1S3P5/startup.S` | 启用硬件非对齐访问（CSR_MXSTATUS bit 31+30），删除软件 trap handler | **+7 / −839 行** |
| NN 源码 | **无修改** | 0 |

最终方案极简：仅在 Reset_Handler 中追加 2 条 CSR 指令即可解锁硬件路径，并连带删除原 823 行 trap handler 与相关辅助宏。

---

## 六、结论

| 要求 | 实测 | 状态 |
| --- | --- | --- |
| 全部 case 通过 | 198/198 (DSP+NoDSP 配对) | ✅ |
| Cycle 数与 D133CBS 对齐 | 偏差 −1.15% | ✅ |
| DSP 加速比 ≥ 2x | 2.22x | ✅ |
| NN 源码零改动 | 仅改 startup.S（净减 832 行） | ✅ |

关键加速来源：

*   **SMAQA 内核重构**（conv + fc）：贡献最大加速，1×1 conv 达 2.87x

*   **Depthwise 3×3 专项优化**：1.56x

*   **KWMMUL\_U requantize**：覆盖全部算子输出路径


---

## 附录 A：测试环境配置

| 项目 | DSP ON | DSP OFF |
| --- | --- | --- |
| CPU 标志 | `-mcpu=e907fdp` | `-mcpu=e907fd` |
| 编译宏 | `-DRISCV_MATH_DSP` | 无 |
| 优化级别 | `-Ofast` | `-Ofast` |
| 链接 | `-nostartfiles -Wl,--gc-sections` `-nostdlib` | 同左 |
| 内存模型 | `-mcmodel=medany` | 同左 |

## 附录 B：DS-CNN-S 相关算子单算子基准数据

| 算子 | 形状 | DSP Avg 周期 | No-DSP Avg 周期 | 加速比 |
| --- | --- | --- | --- | --- |
| `convolve_1x1_s8_fast` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 547,665 | 1,570,748 | **2.87x** |
| `fully_connected_s8` | `in=256 out=64` | 24,503 | 57,396 | **2.34x** |
| `convolve_s8` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,204 | 1,278,380 | **1.98x** |
| `avgpool_s8` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,576 | 44,459 | **1.56x** |
| `depthwise_conv_s8_kernel_3x3` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,765 | 695,215 | **1.56x** |
| `softmax_s8` | `rows=1 cols=1000` | 458,977 | 529,408 | **1.15x** |

## 附录 C：典型形态性能数据（按加速比降序）

| # | 算子 | 形状 | DSP Avg 周期 | No-DSP Avg 周期 | 加速比 |
| --- | --- | --- | --- | --- | --- |
| 1 | `fully_connected_s16` | `in=256 out=64` | 56,545 | 183,363 | **3.24x** |
| 2 | `convolve_1_x_n_s8` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 4,529,649 | 13,413,720 | **2.96x** |
| 3 | `convolve_1x1_s8_fast` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 547,665 | 1,570,748 | **2.87x** |
| 4 | `reverse_transpose_conv_s8` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,853 | 2,704,279 | **2.82x** |
| 5 | `fully_connected_s8` | `in=256 out=64` | 24,503 | 57,396 | **2.34x** |
| 6 | `lstm_unidirectional_s16` | `in=32 hidden=32 steps=10 batch=1` | 465,320 | 1,063,717 | **2.29x** |
| 7 | `relu6_s8` | `size=8000` | 28,029 | 64,018 | **2.28x** |
| 8 | `maximum` | `out=8000` | 32,073 | 72,136 | **2.25x** |
| 9 | `minimum` | `out=8000` | 32,071 | 72,116 | **2.25x** |
| 10 | `convolve_s8` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,204 | 1,278,380 | **1.98x** |
| 11 | `avgpool_s16` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,812 | 46,238 | **1.94x** |
| 12 | `batch_matmul_s8` | `lhs=32x16 rhs=16x24 out=32x24` | 378,294 | 726,795 | **1.92x** |
| 13 | `lstm_unidirectional_s8` | `in=32 hidden=32 steps=10 batch=1` | 232,214 | 418,763 | **1.80x** |
| 14 | `relu_q7` | `size=8000` | 28,028 | 48,022 | **1.71x** |
| 15 | `depthwise_conv_fast_s16` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,471,349 | 2,476,632 | **1.68x** |
| 16 | `svdf_s8` | `in=64 feat=32 time=4 rank=1` | 70,784 | 112,885 | **1.59x** |
| 17 | `max_pool_s16` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 295,011 | 465,909 | **1.58x** |
| 18 | `avgpool_s8` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,576 | 44,459 | **1.56x** |
| 19 | `depthwise_conv_s8_kernel_3x3` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,765 | 695,215 | **1.56x** |
| 20 | `svdf_state_s16_s8` | `in=64 feat=32 time=4 rank=1` | 75,379 | 117,694 | **1.56x** |
| 21 | `depthwise_conv_s4_opt` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,709 | 1,116,466 | **1.47x** |
| 22 | `transpose_conv_s8` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,406 | 411,554 | **1.44x** |
| 23 | `convolve_s4` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,481 | 1,319,588 | **1.39x** |
| 24 | `elementwise_mul_s16` | `size=8000` | 192,154 | 266,999 | **1.39x** |
| 25 | `elementwise_add_s16` | `size=8000` | 433,325 | 565,274 | **1.30x** |
| 26 | `elementwise_mul_s8` | `size=8000` | 192,095 | 240,065 | **1.25x** |
| 27 | `fully_connected_s4` | `in=256 out=64` | 55,639 | 68,234 | **1.23x** |
| 28 | `max_pool_s8` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 306,309 | 376,993 | **1.23x** |
| 29 | `convolve_s16` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,959 | 3,443,207 | **1.22x** |
| 30 | `elementwise_add_s8` | `size=8000` | 452,138 | 552,114 | **1.22x** |
| 31 | `softmax_s8_s16` | `rows=1 cols=1000` | 441,305 | 511,841 | **1.16x** |
| 32 | `softmax_s8` | `rows=1 cols=1000` | 458,977 | 529,408 | **1.15x** |
| 33 | `softmax_s16` | `rows=1 cols=1000` | 52,140 | 59,147 | **1.13x** |
| 34 | `concatenation_s8_z` | `in=25x5x32 out_z=32*2` | 40,277 | 40,276 | 1.00x |
| 35 | `nn_activation_s16_sigmoid` | `size=8000` | 216,049 | 216,049 | 1.00x |
| 36 | `nn_activation_s16_tanh` | `size=8000` | 152,055 | 152,055 | 1.00x |
| 37 | `pad_s8` | `in=25x5x64 out=27x7x64` | 52,857 | 52,856 | 1.00x |
| 38 | `transpose_s8` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,414 | 33,415 | 1.00x |

> 共 38 个 typical case。加速档 (>1.0x): **33**，持平 (=1.0x): **5**，已无负向加速。加速档平均: **1.78x**，最大: `fully_connected_s16` **3.24x**。
