# CMSIS-NN Benchmark — 加速 vs 未加速

> 加速比 = no-DSP cycles / DSP cycles（>1 表示 DSP 更快）  
> 分档：**加速** > 1.0x，**未加速** ≤ 1.0x  
> 表格中 "算子说明" 概述算子作用，"子用例说明" 概述当前 case 与同算子下其他 case 的差异，"Shape" 列描述输入 / 滤波器 / stride / 输出张量形状。  
> **整网 / 模型推理类用例**（如 `ds_cnn_s_s8_inference`）单独列在第二节，不参与单算子分档统计。

---

## 一、测试环境

| 项目 | 值 |
|------|-----|
| 开发板 | D133CBS (ArtInChip) |
| CPU | E907 RISC-V, 480MHz |
| DSP 扩展 | P extension (zpn0p9) |
| 编译器 | riscv64-unknown-elf-gcc 14.3.0 |
| 优化级别 | -Ofast |
| 迭代次数 | 5 (1 warmup + 5 measured) |
| 计时方式 | rdcycle 指令 (cycle-accurate) |

---

## 二、整网 / 模型推理（端到端推理基准）

此类用例为完整神经网络的端到端推理（包含多个算子级联），cycle 数代表跑完一次整网所需的总周期数，与单算子用例**不可直接横向比较**。

> 时间换算：cycles ÷ 480 MHz（`BENCH_CPU_FREQ_HZ` 宏）

| 测试用例 | 网络 | 网络说明 | DSP Cycles | DSP 延迟 | No-DSP Cycles | No-DSP 延迟 | 加速比 |
|---|---|---|---|---|---|---|---|
| `ds_cnn_s_s8_inference` | DS-CNN-S | Google KWS（关键词唤醒）典型小模型，13 层级联（conv2d + 多层 depthwise_conv + avgpool + fc + softmax） | 4,745,756 | **9.887 ms** | 10,461,584 | 21.795 ms | **2.20x** |

### 内含算子调用次数与单算子加速情况

| 算子 | ds_cnn_s_s8 中调用次数 | 对应单算子测试 | 加速比范围 | 平均加速比 | 说明 |
|---|---:|---|---|---|---|
| `riscv_convolve_wrapper_s8` | 5 | `convolve_s8_*`、`convolve_1x1_s8_*`、`convolve_1_x_n_s8_*` | 1.12x ~ 2.84x | 1.62x | 二维卷积（含 1×1 快速路径、1×N 行向量优化）|
| `riscv_depthwise_conv_wrapper_s8` | 4 | `depthwise_conv_s8_*` | 1.02x ~ 2.48x | 1.36x | 深度可分离卷积（含 _opt 快速路径、3×3 fast）|
| `riscv_avgpool_s8` | 1 | `avgpool_s8_*` | 1.00x ~ 1.56x | 1.18x | int8 量化平均池化 |
| `riscv_fully_connected_s8` | 1 | `fully_connected_s8_*`、`fc_s8_*` | 1.22x ~ 2.34x | 1.68x | int8 全连接层 |
| `riscv_softmax_s8` | 1 | `softmax_s8_*` | 1.12x ~ 1.16x | 1.14x | int8 softmax（含 classifier 大尺寸、s16 输出变体）|

> 注：单算子加速比统计来自本报告第三节、第四节，仅列出与 ds_cnn_s_s8 直接相关的算子族。加速比范围 = 该族所有 case 的 min ~ max。

### 与竞品延迟对比（KWS 端到端）

| 平台 | 频率 | 实测延迟 | 归一化到 480 MHz | 备注 |
|---|---|---|---|---|
| 某来 SoC | 160 MHz | 40 ms | 13.33 ms | **底线**：E907 不应慢于此 |
| ARM Cortex-M7 (H7) | 600 MHz | 7 ms | 8.75 ms | 先进基线 |
| **E907 (D133CBS) DSP** | **480 MHz** | **9.887 ms** | — | 当前实测，已达成底线 |
| E907 (D133CBS) No-DSP | 480 MHz | 21.795 ms | — | 关闭 P 扩展时的回退路径 |

- ✅ **底线（≤ 13.33 ms）已达成**：富余 3.443 ms（约 25.8% margin）
- ✅ **激进目标（≤ 10 ms）已达成**：富余 0.113 ms

---

## 三、加速档（DSP 更快，> 1.0x，共 **178** 项）

按加速比降序排列。

| 测试用例 | 算子 | 算子说明 | 子用例说明 | Shape | DSP Avg | No-DSP Avg | 加速比 |
|---|---|---|---|---|---|---|---|
| `fully_connected_s16_typical` | `fully_connected_s16` | int16 全连接层 | 同 s8 形态的 int16 版本 | `in=256 out=64` | 56,556 | 183,385 | **3.24x** |
| `fully_connected_s16_fc_int16_slow` | `fully_connected_s16` | int16 全连接层 | fc_int16_slow | `in=560 out=11` | 68,497 | 205,102 | **2.99x** |
| `convolve_1x1_s8_fast_typical` | `convolve_1x1_s8_fast` | int8 1×1 卷积快速路径（跳过 im2col） | ds_cnn_s 中 PW 卷积形态：25×5×64 → 25×5×64 | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 553,620 | 1,570,729 | **2.84x** |
| `reverse_transpose_conv_s8_typical` | `reverse_transpose_conv_s8` | int8 反向转置卷积 | 5×5×32 → 10×10×16 | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,632 | 2,704,395 | **2.82x** |
| `convolve_1_x_n_s8_conv_1_x_n_7` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | conv_1_x_n_7 | `in=148x1x20 filt=32x1 stride=1x1 out=148x1x15` | 3,583,547 | 9,842,024 | **2.75x** |
| `convolve_1_x_n_s8_typical` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | 典型 1×N 形态：128×1×64 | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 5,250,046 | 14,194,800 | **2.70x** |
| `convolve_1_x_n_s8_conv_1_x_n_8` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | conv_1_x_n_8 | `in=148x1x12 filt=48x1 stride=2x1 out=74x1x10` | 1,232,926 | 3,243,075 | **2.63x** |
| `fully_connected_s16_fully_connected_int16` | `fully_connected_s16` | int16 全连接层 | fully_connected_int16 | `in=63 out=11` | 6,418 | 16,533 | **2.58x** |
| `fully_connected_s16_fully_connected_int16_big` | `fully_connected_s16` | int16 全连接层 | fully_connected_int16_big | `in=700 out=11` | 99,581 | 255,975 | **2.57x** |
| `depthwise_conv_s8_eq_in_out_ch` | `depthwise_conv_s8` | int8 深度可分离卷积 | opt path: ch_mult=1, non-3×3 → riscv_depthwise_conv_s8_opt (im2col + SMLAD) | `in=7x5x250 filt=2x2 out=7x5x250` | 694,937 | 1,726,573 | **2.48x** |
| `minimum_scalar_2` | `minimum_s8` | int8 逐元素 min（支持广播） | minimum_scalar_2 | `out=152` | 617 | 1,468 | **2.38x** |
| `maximum_scalar_2` | `maximum_s8` | int8 逐元素 max（支持广播） | maximum_scalar_2 | `out=152` | 634 | 1,482 | **2.34x** |
| `fully_connected_s8_typical` | `fully_connected_s8` | int8 全连接层 | 典型 FC：256 → 64 | `in=256 out=64` | 24,506 | 57,401 | **2.34x** |
| `lstm_unidirectional_s16_typical` | `lstm_unidirectional_s16` | int16 单向 LSTM | in=32 hidden=32 steps=10 (s16) | `in=32 hidden=32 steps=10 batch=1` | 465,437 | 1,063,422 | **2.28x** |
| `relu6_s8_typical` | `relu6_s8` | int8 ReLU6 | 8000 元素 ReLU6 | `size=8000` | 28,028 | 64,019 | **2.28x** |
| `maximum_typical` | `maximum_s8` | int8 逐元素 max（支持广播） | 8000 元素逐元素 max | `out=8000` | 32,082 | 72,286 | **2.25x** |
| `minimum_typical` | `minimum_s8` | int8 逐元素 min（支持广播） | 8000 元素逐元素 min | `out=8000` | 32,076 | 72,286 | **2.25x** |
| `minimum_scalar_1` | `minimum_s8` | int8 逐元素 min（支持广播） | minimum_scalar_1 | `out=152` | 641 | 1,428 | **2.23x** |
| `transpose_conv_s8_transpose_conv_4` | `transpose_conv_s8` | int8 转置卷积（反卷积） | transpose_conv_4 | `in=1x7x32 filt=3x3 stride=3x1 out=3x9x5` | 101,254 | 224,748 | **2.22x** |
| `maximum_no_broadcast` | `maximum_s8` | int8 逐元素 max（支持广播） | maximum_no_broadcast | `out=216` | 948 | 2,038 | **2.15x** |
| `minimum_no_broadcast` | `minimum_s8` | int8 逐元素 min（支持广播） | minimum_no_broadcast | `out=216` | 942 | 2,014 | **2.14x** |
| `minimum_broadcast_ch` | `minimum_s8` | int8 逐元素 min（支持广播） | minimum_broadcast_ch | `out=384` | 2,017 | 4,296 | **2.13x** |
| `maximum_scalar_1` | `maximum_s8` | int8 逐元素 max（支持广播） | maximum_scalar_1 | `out=152` | 638 | 1,323 | **2.07x** |
| `maximum_broadcast_ch` | `maximum_s8` | int8 逐元素 max（支持广播） | maximum_broadcast_ch | `out=384` | 2,030 | 4,162 | **2.05x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_1` | `reverse_transpose_conv_s8` | int8 反向转置卷积 | reverse_transpose_conv_1 | `in=3x5x32 filt=2x2 stride=1x1 out=3x5x2` | 18,676 | 37,507 | **2.01x** |
| `convolve_s8_typical` | `convolve_s8` | int8 量化二维卷积 | ds_cnn_s Layer 1 实际形态：49×10×1 → 25×5×64 | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,131 | 1,278,224 | **1.98x** |
| `avgpool_s16_typical` | `avgpool_s16` | int16 量化平均池化 | 同 s8 形态的 int16 版本 | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,810 | 46,245 | **1.94x** |
| `batch_matmul_s8_2_adj01` | `batch_matmul_s8` | int8 批量矩阵乘 | 2_adj01 | `lhs=32x16 rhs=24x16 out=32x24` | 378,289 | 733,703 | **1.94x** |
| `batch_matmul_s8_typical` | `batch_matmul_s8` | int8 批量矩阵乘 | 32×16 × 16×24 → 32×24 | `lhs=32x16 rhs=16x24 out=32x24` | 378,296 | 733,709 | **1.94x** |
| `batch_matmul_s8_3_adj10` | `batch_matmul_s8` | int8 批量矩阵乘 | 3_adj10 | `lhs=16x32 rhs=16x24 out=32x24` | 378,292 | 733,698 | **1.94x** |
| `batch_matmul_s8_4_adj11` | `batch_matmul_s8` | int8 批量矩阵乘 | 4_adj11 | `lhs=16x32 rhs=24x16 out=32x24` | 378,292 | 733,698 | **1.94x** |
| `convolve_1_x_n_s8_conv_1_x_n_2` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | conv_1_x_n_2 | `in=296x1x4 filt=48x1 stride=2x1 out=125x1x3` | 305,838 | 590,523 | **1.93x** |
| `minimum_broadcast_batch` | `minimum_s8` | int8 逐元素 min（支持广播） | minimum_broadcast_batch | `out=252` | 1,271 | 2,444 | **1.92x** |
| `maximum_broadcast_batch` | `maximum_s8` | int8 逐元素 max（支持广播） | maximum_broadcast_batch | `out=252` | 1,287 | 2,463 | **1.91x** |
| `avgpool_s16_avgpooling_int16_3` | `avgpool_s16` | int16 量化平均池化 | avgpooling_int16_3 | `in=22x12x8 filt=6x5 stride=9x5 out=3x3x8` | 13,659 | 25,672 | **1.88x** |
| `convolve_1x1_s8_fast_kernel1x1` | `convolve_1x1_s8_fast` | int8 1×1 卷积快速路径（跳过 im2col） | 1x1 fast path 标准形态 | `in=7x5x19 filt=1x1 stride=1x1 out=7x5x7` | 25,150 | 46,095 | **1.83x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_3` | `reverse_transpose_conv_s8` | int8 反向转置卷积 | reverse_transpose_conv_3 | `in=2x2x17 filt=2x2 stride=1x2 out=2x4x17` | 24,591 | 45,038 | **1.83x** |
| `lstm_unidirectional_s8_typical` | `lstm_unidirectional_s8` | int8 单向 LSTM | in=32 hidden=32 steps=10 | `in=32 hidden=32 steps=10 batch=1` | 232,557 | 418,767 | **1.80x** |
| `convolve_1_x_n_s8_conv_1_x_n_3` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | conv_1_x_n_3 | `in=296x1x4 filt=48x1 stride=2x1 out=148x1x1` | 305,969 | 542,798 | **1.77x** |
| `avgpool_s16_avgpooling_int16` | `avgpool_s16` | int16 量化平均池化 | avgpooling_int16 | `in=6x4x17 filt=2x3 stride=2x1 out=3x4x17` | 9,052 | 15,990 | **1.77x** |
| `minimum_broadcast_height` | `minimum_s8` | int8 逐元素 min（支持广播） | minimum_broadcast_height | `out=272` | 1,611 | 2,844 | **1.77x** |
| `maximum_broadcast_height` | `maximum_s8` | int8 逐元素 max（支持广播） | maximum_broadcast_height | `out=272` | 1,623 | 2,843 | **1.75x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_null_bias` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | dw_int16xint8_fast_null_bias | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 9,869 | 17,030 | **1.73x** |
| `relu_q7_typical` | `relu_q7` | q7 / int8 ReLU | 8000 元素 ReLU | `size=8000` | 28,038 | 48,018 | **1.71x** |
| `depthwise_conv_fast_s16_typical` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | ds_cnn_s 等价 DW 3x3 形态（s16） | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,477,172 | 2,479,189 | **1.68x** |
| `avgpool_s16_avgpooling_int16_2` | `avgpool_s16` | int16 量化平均池化 | avgpooling_int16_2 | `in=9x1x20 filt=1x1 stride=2x1 out=5x1x20` | 2,797 | 4,704 | **1.68x** |
| `depthwise_conv_s16_dw_int16xint8_mult4` | `depthwise_conv_s16` | int16 深度可分离卷积 | dw_int16xint8_mult4 | `in=4x5x2 filt=3x4 stride=3x2 out=1x1x8` | 2,050 | 3,426 | **1.67x** |
| `fully_connected_s8_w_zp` | `fully_connected_s8` | int8 全连接层 | 带权重 zero-point 的 FC | `in=20 out=6` | 1,541 | 2,539 | **1.65x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_test_bias` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | dw_int16xint8_fast_test_bias | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 10,423 | 17,162 | **1.65x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | dw_int16xint8_fast | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 10,440 | 17,176 | **1.65x** |
| `lstm_unidirectional_s16_lstm_1_s16` | `lstm_unidirectional_s16` | int16 单向 LSTM | lstm_1_s16 | `in=22 hidden=11 steps=10 batch=1` | 141,833 | 232,888 | **1.64x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_stride` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | dw_int16xint8_fast_stride | `in=4x4x8 filt=2x2 stride=2x2 out=2x2x8` | 9,412 | 15,351 | **1.63x** |
| `lstm_unidirectional_s16_lstm_one_time_step_s16` | `lstm_unidirectional_s16` | int16 单向 LSTM | lstm_one_time_step_s16 | `in=22 hidden=3 steps=1 batch=3` | 8,754 | 14,088 | **1.61x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y` | `convolve_1x1_s8` | int8 1×1 卷积通用路径 | kernel1x1_stride_x_y | `in=7x6x23 filt=1x1 stride=2x2 out=4x3x15` | 41,735 | 66,522 | **1.59x** |
| `svdf_s8_typical` | `svdf_s8` | int8 SVDF | in=64 feat=32 time=4 | `in=64 feat=32 time=4 rank=1` | 70,838 | 112,903 | **1.59x** |
| `convolve_s8_conv_3` | `convolve_s8` | int8 量化二维卷积 | 大尺寸卷积 | `in=10x49x3 filt=4x10 stride=1x2 out=10x25x1` | 434,525 | 683,997 | **1.57x** |
| `svdf_state_s16_s8_typical` | `svdf_state_s16_s8` | SVDF（状态 int16，输入 int8） | in=64 feat=32 time=4 | `in=64 feat=32 time=4 rank=1` | 75,358 | 117,703 | **1.56x** |
| `depthwise_conv_s8_kernel_3x3_typical` | `depthwise_conv_s8` | int8 深度可分离卷积 | ds_cnn_s 中 DW 3x3 形态：25×5×64 | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,980 | 695,216 | **1.56x** |
| `avgpool_s8_typical` | `avgpool_s8` | int8 量化平均池化 | ds_cnn_s 全局平均池化形态：25×5×64 → 1×1×64 | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,564 | 44,461 | **1.56x** |
| `transpose_conv_s8_transpose_conv_1` | `transpose_conv_s8` | int8 转置卷积（反卷积） | transpose_conv_1 | `in=9x9x9 filt=6x6 stride=2x2 out=18x18x3` | 557,729 | 856,153 | **1.54x** |
| `svdf_s8_svdf_int8_2` | `svdf_s8` | int8 SVDF | svdf_int8_2 | `in=40 feat=26 time=3 rank=2` | 25,010 | 38,386 | **1.53x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_multiple_batches_uneven_buffers` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | dw_int16xint8_fast_multiple_batches_uneven_buffers | `in=5x5x8 filt=3x3 stride=1x1 out=3x3x8` | 49,281 | 75,580 | **1.53x** |
| `avgpool_s8_avgpooling` | `avgpool_s8` | int8 量化平均池化 | avgpooling | `in=22x12x20 filt=6x5 stride=9x5 out=3x3x20` | 18,429 | 28,101 | **1.52x** |
| `fully_connected_s8` | `fully_connected_s8` | int8 全连接层 | (基础形态) | `in=20 out=6` | 1,444 | 2,171 | **1.50x** |
| `max_pool_s16_typical` | `max_pool_s16` | int16 最大池化 | 同 s8 形态的 int16 版本 | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 354,916 | 533,055 | **1.50x** |
| `minimum_broadcast_width` | `minimum_s8` | int8 逐元素 min（支持广播） | minimum_broadcast_width | `out=152` | 1,154 | 1,709 | **1.48x** |
| `maximum_broadcast_width` | `maximum_s8` | int8 逐元素 max（支持广播） | maximum_broadcast_width | `out=152` | 1,165 | 1,717 | **1.47x** |
| `depthwise_conv_s4_opt_typical` | `depthwise_conv_s4` | int4 深度可分离卷积（含 _opt 路径） | ds_cnn_s 等价形态（int4 DW 3x3） | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,764 | 1,116,624 | **1.47x** |
| `elementwise_mul_s16_mul_s16_spill` | `elementwise_mul_s16` | int16 逐元素乘法 | mul_s16_spill | `size=245` | 5,228 | 7,560 | **1.45x** |
| `elementwise_mul_s16_mul_s16` | `elementwise_mul_s16` | int16 逐元素乘法 | mul_s16 | `size=160` | 3,440 | 4,965 | **1.44x** |
| `transpose_conv_s8_transpose_conv_2` | `transpose_conv_s8` | int8 转置卷积（反卷积） | transpose_conv_2 | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,424 | 411,567 | **1.44x** |
| `transpose_conv_s8_typical` | `transpose_conv_s8` | int8 转置卷积（反卷积） | 12×12×15 → 36×14×4 | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,413 | 411,511 | **1.44x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_2` | `reverse_transpose_conv_s8` | int8 反向转置卷积 | reverse_transpose_conv_2 | `in=2x1x17 filt=1x1 stride=2x2 out=4x2x5` | 5,065 | 7,299 | **1.44x** |
| `convolve_1_x_n_s8_conv_1_x_n_4` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | conv_1_x_n_4 | `in=16x1x4 filt=3x1 stride=2x1 out=8x1x4` | 3,470 | 4,951 | **1.43x** |
| `depthwise_conv_s16_dw_int16xint8` | `depthwise_conv_s16` | int16 深度可分离卷积 | dw_int16xint8 | `in=9x5x4 filt=3x4 stride=3x2 out=3x3x8` | 17,424 | 24,600 | **1.41x** |
| `max_pool_s16_maxpool_int16_2` | `max_pool_s16` | int16 最大池化 | maxpool_int16_2 | `in=7x7x3 filt=3x3 stride=1x1 out=5x5x3` | 10,323 | 14,536 | **1.41x** |
| `convolve_s4_typical` | `convolve_s4` | int4 量化二维卷积 | ds_cnn_s Layer 1 形态（int4 权重） | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,311 | 1,320,200 | **1.40x** |
| `batch_matmul_s16_1_adj00` | `batch_matmul_s16` | int16 批量矩阵乘 | 1_adj00 | `lhs=32x16 rhs=16x24 out=32x24` | 1,211,881 | 1,689,031 | **1.39x** |
| `convolve_s8_conv_2` | `convolve_s8` | int8 量化二维卷积 | 常规卷积形态 2 | `in=6x3x2 filt=3x3 stride=1x1 out=6x3x4` | 11,163 | 15,485 | **1.39x** |
| `batch_matmul_s16_2_adj01` | `batch_matmul_s16` | int16 批量矩阵乘 | 2_adj01 | `lhs=32x16 rhs=24x16 out=32x24` | 1,213,438 | 1,682,534 | **1.39x** |
| `depthwise_conv_s4_opt_2` | `depthwise_conv_s4` | int4 深度可分离卷积（含 _opt 路径） | 优化路径形态 2 | `in=6x6x19 filt=5x5 stride=1x1 out=2x2x19` | 21,003 | 28,740 | **1.37x** |
| `relu6_s8_basic` | `relu6_s8` | int8 ReLU6 | basic | `size=10` | 70 | 95 | **1.36x** |
| `lstm_unidirectional_s8_lstm_1` | `lstm_unidirectional_s8` | int8 单向 LSTM | lstm_1 | `in=22 hidden=11 steps=10 batch=1` | 89,493 | 121,309 | **1.36x** |
| `elementwise_mul_s16_typical` | `elementwise_mul_s16` | int16 逐元素乘法 | 8000 元素逐元素乘 | `size=8000` | 216,061 | 292,009 | **1.35x** |
| `max_pool_s16_maxpool_int16` | `max_pool_s16` | int16 最大池化 | maxpool_int16 | `in=4x3x2 filt=2x2 stride=2x2 out=2x1x2` | 1,375 | 1,852 | **1.35x** |
| `convolve_1x1_s4_fast_kernel1x1` | `convolve_1x1_s4_fast` | int4 1×1 卷积快速路径 | int4 1x1 fast | `in=7x5x19 filt=1x1 stride=1x1 out=7x5x7` | 19,785 | 26,557 | **1.34x** |
| `convolve_1_x_n_s8_conv_1_x_n_5` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | conv_1_x_n_5 | `in=17x1x4 filt=3x1 stride=3x1 out=6x1x1` | 1,942 | 2,592 | **1.33x** |
| `elementwise_add_s16_typical` | `elementwise_add_s16` | int16 逐元素饱和加法 | 8000 元素逐元素加 | `size=8000` | 457,129 | 601,513 | **1.32x** |
| `elementwise_mul_acc_s16_mul_acc_s16` | `elementwise_mul_acc_s16` | int16 逐元素乘累加 | mul_acc_s16 | `size=8` | 270 | 355 | **1.31x** |
| `convolve_1x1_s8_kernel1x1_stride_x` | `convolve_1x1_s8` | int8 1×1 卷积通用路径 | kernel1x1_stride_x | `in=7x4x9 filt=1x1 stride=3x1 out=3x4x5` | 8,362 | 10,975 | **1.31x** |
| `convolve_1_x_n_s8_conv_1_x_n_1` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | conv_1_x_n_1 | `in=2x1x4 filt=3x1 stride=1x1 out=2x1x3` | 1,992 | 2,609 | **1.31x** |
| `elementwise_mul_acc_s16_mul_acc_s16_spill` | `elementwise_mul_acc_s16` | int16 逐元素乘累加 | mul_acc_s16_spill | `size=9` | 295 | 385 | **1.31x** |
| `elementwise_add_s16_add_s16_spill` | `elementwise_add_s16` | int16 逐元素饱和加法 | add_s16_spill | `size=105` | 5,628 | 7,308 | **1.30x** |
| `elementwise_add_s16_add_s16` | `elementwise_add_s16` | int16 逐元素饱和加法 | add_s16 | `size=128` | 6,831 | 8,850 | **1.30x** |
| `max_pool_s16_maxpool_int16_1` | `max_pool_s16` | int16 最大池化 | maxpool_int16_1 | `in=5x1x2 filt=3x3 stride=2x1 out=3x1x2` | 1,023 | 1,334 | **1.30x** |
| `relu6_s8_tail` | `relu6_s8` | int8 ReLU6 | tail | `size=5` | 46 | 59 | **1.28x** |
| `max_pool_s8_maxpooling_5` | `max_pool_s8` | int8 最大池化 | 1×1 filter degenerate（仅复制） | `in=3x3x20 filt=1x1 stride=1x1 out=3x3x20` | 3,255 | 4,155 | **1.28x** |
| `lstm_unidirectional_s8_lstm_one_time_step` | `lstm_unidirectional_s8` | int8 单向 LSTM | lstm_one_time_step | `in=22 hidden=3 steps=1 batch=3` | 5,666 | 7,220 | **1.27x** |
| `elementwise_mul_s8_typical` | `elementwise_mul_s8` | int8 逐元素乘法 | 8000 元素逐元素乘 | `size=8000` | 192,104 | 240,131 | **1.25x** |
| `relu_q7_basic` | `relu_q7` | q7 / int8 ReLU | basic | `size=8` | 54 | 67 | **1.24x** |
| `depthwise_conv_s8_kernel_3x3` | `depthwise_conv_s8` | int8 深度可分离卷积 | 3x3 fast path 小尺寸 | `in=4x5x5 filt=3x3 pad=1 stride=1 out=2x3x5` | 2,719 | 3,372 | **1.24x** |
| `elementwise_mul_s16_batch_offset_strided` | `elementwise_mul_s16` | int16 逐元素乘法 | batch_offset_strided | `size=4 batches=2` | 303 | 375 | **1.24x** |
| `elementwise_mul_s8_mul` | `elementwise_mul_s8` | int8 逐元素乘法 | mul | `size=160` | 3,937 | 4,863 | **1.24x** |
| `fully_connected_s4_int4_2` | `fully_connected_s4` | int4 全连接层 | int4_2 | `in=84 out=23` | 7,520 | 9,282 | **1.23x** |
| `max_pool_s8_maxpooling` | `max_pool_s8` | int8 最大池化 | maxpooling | `in=22x12x8 filt=6x5 stride=9x5 out=3x3x8` | 38,575 | 47,586 | **1.23x** |
| `max_pool_s8_typical` | `max_pool_s8` | int8 最大池化 | 典型 2×2 stride=2 池化：28×28×32 → 14×14×32 | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 308,475 | 379,306 | **1.23x** |
| `convolve_1_x_n_s8_conv_1_x_n_6_generic` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | conv_1_x_n_6_generic | `in=4x1x1 filt=8x1 stride=4x1 out=1x1x16` | 1,691 | 2,078 | **1.23x** |
| `fully_connected_s4_typical` | `fully_connected_s4` | int4 全连接层 | 同 s8 形态的 int4 版本 | `in=256 out=64` | 55,641 | 68,285 | **1.23x** |
| `max_pool_s8_maxpooling_6` | `max_pool_s8` | int8 最大池化 | maxpooling_6 | `in=1x5x17 filt=3x4 stride=1x3 out=1x2x17` | 1,595 | 1,954 | **1.23x** |
| `convolve_s16_typical` | `convolve_s16` | int16 二维卷积 | ds_cnn_s 中间层等价形态 | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,850 | 3,443,229 | **1.22x** |
| `elementwise_add_s8_typical` | `elementwise_add_s8` | int8 逐元素饱和加法 | 8000 元素逐元素加 | `size=8000` | 452,145 | 552,125 | **1.22x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_spill` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | dw_int16xint8_fast_spill | `in=4x4x5 filt=3x3 stride=2x1 out=2x4x5` | 29,064 | 35,440 | **1.22x** |
| `fully_connected_s8_out_activation` | `fully_connected_s8` | int8 全连接层 | out_activation | `in=10 out=4` | 395 | 481 | **1.22x** |
| `elementwise_add_s8_add` | `elementwise_add_s8` | int8 逐元素饱和加法 | add | `size=128` | 7,379 | 8,947 | **1.21x** |
| `fully_connected_s4_int4_4` | `fully_connected_s4` | int4 全连接层 | int4_4 | `in=85 out=19` | 6,466 | 7,810 | **1.21x** |
| `fully_connected_s4_int4_3` | `fully_connected_s4` | int4 全连接层 | int4_3 | `in=86 out=25` | 8,278 | 9,948 | **1.20x** |
| `fully_connected_s4_int4_1` | `fully_connected_s4` | int4 全连接层 | int4_1 | `in=82 out=21` | 6,734 | 8,089 | **1.20x** |
| `max_pool_s8_maxpooling_2` | `max_pool_s8` | int8 最大池化 | maxpooling_2 | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 3,397 | 4,071 | **1.20x** |
| `grouped_convolve_s8_4` | `grouped_convolve_s8` | int8 分组卷积 | 分组卷积形态 4 | `in=9x9x3 filt=2x2 stride=1x1 out=9x9x6` | 72,435 | 86,354 | **1.19x** |
| `convolve_s4_conv_3` | `convolve_s4` | int4 量化二维卷积 | 大尺寸 | `in=10x49x3 filt=4x10 stride=1x2 out=10x25x1` | 479,812 | 570,501 | **1.19x** |
| `grouped_convolve_s8_2` | `grouped_convolve_s8` | int8 分组卷积 | 分组卷积形态 2 | `in=7x3x4 filt=1x2 stride=1x1 out=7x2x2` | 6,460 | 7,674 | **1.19x** |
| `grouped_convolve_s8_1` | `grouped_convolve_s8` | int8 分组卷积 | 分组卷积形态 1 | `in=5x5x2 filt=2x2 stride=1x1 out=4x4x6` | 22,804 | 26,908 | **1.18x** |
| `lstm_unidirectional_s16_lstm_2_s16` | `lstm_unidirectional_s16` | int16 单向 LSTM | lstm_2_s16 | `in=6 hidden=7 steps=9 batch=1` | 70,371 | 82,895 | **1.18x** |
| `depthwise_conv_s8_null_bias_1` | `depthwise_conv_s8` | int8 深度可分离卷积 | NULL bias | `in=4x5x2 filt=2x2 ch_mult=8 out=4x5x16` | 17,912 | 20,961 | **1.17x** |
| `convolve_s8_basic` | `convolve_s8` | int8 量化二维卷积 | 基础卷积形态（小输入 5×8） | `in=5x8x1 filt=2x4 stride=1x1 out=4x5x1` | 8,173 | 9,558 | **1.17x** |
| `convolve_s4_basic` | `convolve_s4` | int4 量化二维卷积 | 基础卷积形态 | `in=5x8x1 filt=2x4 stride=1x1 out=4x5x1` | 7,712 | 8,973 | **1.16x** |
| `softmax_s8_s16_typical` | `softmax_s8_s16` | int8 输入 → int16 输出 softmax | int8 输入→int16 输出 softmax | `rows=1 cols=1000` | 441,310 | 511,647 | **1.16x** |
| `convolve_s8_stride2pad1` | `convolve_s8` | int8 量化二维卷积 | stride=2, pad=1 形态 | `in=7x7x1 filt=3x3 stride=2x2 out=4x4x1` | 6,778 | 7,851 | **1.16x** |
| `convolve_s16_int16xint8xint32_3` | `convolve_s16` | int16 二维卷积 | int16xint8xint32_3 | `in=4x4x8 filt=2x2 stride=1x1 out=4x4x8` | 20,890 | 24,111 | **1.15x** |
| `softmax_s8_typical` | `softmax_s8` | int8 softmax | 典型 KWS 分类器输出：1×1000 | `rows=1 cols=1000` | 458,987 | 529,418 | **1.15x** |
| `convolve_s4_conv_2` | `convolve_s4` | int4 量化二维卷积 | 常规形态 2 | `in=6x3x2 filt=3x3 stride=1x1 out=6x3x4` | 12,737 | 14,661 | **1.15x** |
| `softmax_s8_s16` | `softmax_s8_s16` | int8 输入 → int16 输出 softmax | (基础形态) | `rows=2 cols=12` | 11,591 | 13,209 | **1.14x** |
| `convolve_s4_stride2pad1` | `convolve_s4` | int4 量化二维卷积 | stride=2, pad=1 | `in=7x7x1 filt=3x3 stride=2x2 out=4x4x1` | 6,658 | 7,568 | **1.14x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y_1` | `convolve_1x1_s8` | int8 1×1 卷积通用路径 | kernel1x1_stride_x_y_1 | `in=4x4x5 filt=1x1 stride=2x2 out=2x2x5` | 2,885 | 3,276 | **1.14x** |
| `softmax_s16_typical` | `softmax_s16` | int16 softmax | int16 softmax 典型 1×1000 | `rows=1 cols=1000` | 52,142 | 59,153 | **1.13x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_4` | `reverse_transpose_conv_s8` | int8 反向转置卷积 | reverse_transpose_conv_4 | `in=2x2x1 filt=3x3 stride=2x1 out=5x4x1` | 4,537 | 5,147 | **1.13x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y_2` | `convolve_1x1_s8` | int8 1×1 卷积通用路径 | kernel1x1_stride_x_y_2 | `in=4x4x5 filt=1x1 stride=3x3 out=2x2x5` | 2,880 | 3,267 | **1.13x** |
| `svdf_s8_svdf_int8` | `svdf_s8` | int8 SVDF | svdf_int8 | `in=20 feat=12 time=2 rank=1` | 4,122 | 4,648 | **1.13x** |
| `lstm_unidirectional_s8_lstm_2` | `lstm_unidirectional_s8` | int8 单向 LSTM | lstm_2 | `in=6 hidden=7 steps=9 batch=1` | 50,744 | 57,101 | **1.13x** |
| `depthwise_conv_s4_opt_1` | `depthwise_conv_s4` | int4 深度可分离卷积（含 _opt 路径） | 优化路径形态 1 | `in=1x23x22 filt=1x3 stride=1x1 out=1x21x22` | 33,402 | 37,579 | **1.13x** |
| `softmax_s16` | `softmax_s16` | int16 softmax | (基础形态) | `rows=3 cols=10` | 1,814 | 2,038 | **1.12x** |
| `grouped_convolve_s8_3` | `grouped_convolve_s8` | int8 分组卷积 | 分组卷积形态 3 | `in=3x2x2 filt=3x2 stride=2x2 out=2x1x4` | 3,602 | 4,046 | **1.12x** |
| `softmax_s8` | `softmax_s8` | int8 softmax | (基础形态) | `rows=2 cols=5` | 5,041 | 5,659 | **1.12x** |
| `transpose_conv_s8_transpose_conv_3` | `transpose_conv_s8` | int8 转置卷积（反卷积） | transpose_conv_3 | `in=1x7x7 filt=5x1 stride=2x5 out=2x35x5` | 131,789 | 147,336 | **1.12x** |
| `max_pool_s8_maxpooling_3` | `max_pool_s8` | int8 最大池化 | maxpooling_3 | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 628 | 691 | **1.10x** |
| `convolve_s16_int16xint8xint32_5` | `convolve_s16` | int16 二维卷积 | 形态 5（int32 bias） | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 47,817 | 52,378 | **1.10x** |
| `convolve_s16_int16xint8xint32_6` | `convolve_s16` | int16 二维卷积 | 形态 6（int32 bias） | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 48,454 | 53,043 | **1.09x** |
| `max_pool_s8_maxpooling_4` | `max_pool_s8` | int8 最大池化 | maxpooling_4 | `in=1x20x2 filt=1x3 stride=1x3 out=1x7x2` | 1,378 | 1,488 | **1.08x** |
| `avgpool_s16_avgpooling_int16_1` | `avgpool_s16` | int16 量化平均池化 | avgpooling_int16_1 | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 1,921 | 2,072 | **1.08x** |
| `avgpool_s8_avgpooling_2` | `avgpool_s8` | int8 量化平均池化 | avgpooling_2 | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 2,826 | 3,051 | **1.08x** |
| `relu_q7_tail` | `relu_q7` | q7 / int8 ReLU | tail | `size=5` | 43 | 46 | **1.07x** |
| `depthwise_conv_s4_generic_2` | `depthwise_conv_s4` | int4 深度可分离卷积（含 _opt 路径） | 通用路径形态 2 | `in=9x9x3 filt=6x5 stride=2x1 out=5x9x9` | 188,263 | 199,420 | **1.06x** |
| `max_pool_s8_maxpooling_7` | `max_pool_s8` | int8 最大池化 | maxpooling_7 | `in=4x2x1 filt=2x2 stride=2x2 out=2x1x1` | 438 | 463 | **1.06x** |
| `depthwise_conv_s16_dw_int16xint8_dilation` | `depthwise_conv_s16` | int16 深度可分离卷积 | dw_int16xint8_dilation | `in=9x5x4 filt=4x4 stride=1x1 out=9x5x8` | 100,880 | 106,633 | **1.06x** |
| `depthwise_conv_s8_dilation` | `depthwise_conv_s8` | int8 深度可分离卷积 | 带 dilation 的深度卷积 | `in=7x7x1 filt=3x3 dilation=2x2 out=7x7x1` | 14,974 | 15,628 | 1.04x |
| `avgpool_s8_avgpooling_4` | `avgpool_s8` | int8 量化平均池化 | avgpooling_4 | `in=1x20x2 filt=1x3 stride=1x3 out=1x7x2` | 2,849 | 2,972 | 1.04x |
| `convolve_s16_requantize_s64` | `convolve_s16` | int16 二维卷积 | requantize_s64 | `in=4x4x8 filt=2x2 stride=2x1 out=2x3x8` | 9,323 | 9,687 | 1.04x |
| `avgpool_s8_avgpooling_3` | `avgpool_s8` | int8 量化平均池化 | avgpooling_3 | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 516 | 535 | 1.04x |
| `depthwise_conv_s8_depthwise_2` | `depthwise_conv_s8` | int8 深度可分离卷积 | 常规深度卷积形态 | `in=6x5x3 filt=3x4 stride=2x2 ch_mult=3 out=3x3x9` | 23,299 | 24,043 | 1.03x |
| `relu_q15_tail` | `relu_q15` | q15 / int16 ReLU | tail | `size=3` | 36 | 37 | 1.03x |
| `svdf_state_s16_s8_svdf` | `svdf_state_s16_s8` | SVDF（状态 int16，输入 int8） | svdf | `in=3 feat=24 time=8 rank=8` | 17,660 | 18,088 | 1.02x |
| `depthwise_conv_s8_mult_batches` | `depthwise_conv_s8` | int8 深度可分离卷积 | 多 batch | `in=3x5x3 batch=2 filt=2x4 out=2x3x3` | 9,356 | 9,560 | 1.02x |
| `concatenation_s8_x_basic` | `concatenation_s8` | int8 张量按维度拼接 | x_basic | `in=2x2x1x2` | 141 | 144 | 1.02x |
| `max_pool_s8_maxpooling_1` | `max_pool_s8` | int8 最大池化 | maxpooling_1 | `in=9x5x3 filt=9x5 stride=1x2 out=1x1x3` | 1,261 | 1,284 | 1.02x |
| `nn_activation_s16_tanh_l0` | `nn_activation_s16` | int16 sigmoid / tanh 激活 | tanh_l0 | `size=9` | 289 | 294 | 1.02x |
| `avgpool_s8_avgpooling_5` | `avgpool_s8` | int8 量化平均池化 | avgpooling_5 | `in=3x3x1 filt=1x3 stride=1x1 out=3x3x1` | 843 | 857 | 1.02x |
| `convolve_s16_int16xint8_dilation_2` | `convolve_s16` | int16 二维卷积 | 带 dilation 形态 2 | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 105,730 | 106,683 | 1.01x |
| `concatenation_s8_y_basic` | `concatenation_s8` | int8 张量按维度拼接 | y_basic | `in=2x2x2x1` | 119 | 120 | 1.01x |
| `convolve_s16_int16xint8_dilation_3` | `convolve_s16` | int16 二维卷积 | 带 dilation 形态 3 | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 53,616 | 54,013 | 1.01x |
| `depthwise_conv_s4_generic` | `depthwise_conv_s4` | int4 深度可分离卷积（含 _opt 路径） | 通用路径形态 1 | `in=16x16x2 filt=8x8 stride=2x2 out=5x5x8` | 117,162 | 117,907 | 1.01x |
| `avgpool_s8_avgpooling_1` | `avgpool_s8` | int8 量化平均池化 | avgpooling_1 | `in=9x5x3 filt=9x5 stride=1x2 out=1x1x3` | 626 | 629 | 1.00x |
| `elementwise_mul_s16_s8_basic` | `elementwise_mul_s16_s8` | int16 输入 → int8 输出乘法 | basic | `size=5` | 222 | 223 | 1.00x |
| `pad_s8_1` | `pad_s8` | int8 张量 padding | 1 | `in=2x2x2` | 573 | 574 | 1.00x |
| `ncwh` | `transpose_s8` | int8 张量转置（按 perm 重排） | ncwh | `size=540 ndim=4` | 3,138 | 3,142 | 1.00x |
| `nchw` | `transpose_s8` | int8 张量转置（按 perm 重排） | nchw | `size=2052 ndim=4` | 9,790 | 9,796 | 1.00x |
| `chwn` | `transpose_s8` | int8 张量转置（按 perm 重排） | chwn | `size=4080 ndim=4` | 19,078 | 19,079 | 1.00x |
| `concatenation_s8_z_typical` | `concatenation_s8` | int8 张量按维度拼接 | 沿 Z（通道）拼接：25×5×32×2 | `in=25x5x32 out_z=32*2` | 40,615 | 40,617 | 1.00x |
| `nn_activation_s16_sigmoid_typical` | `nn_activation_s16` | int16 sigmoid / tanh 激活 | 8000 元素 sigmoid | `size=8000` | 216,082 | 216,083 | 1.00x |

---

## 四、未加速档（DSP 持平或更慢，≤ 1.0x，共 **20** 项）

多为纯内存搬运、激活函数、规模极小或编译器自动优化已饱和的 case。

| 测试用例 | 算子 | 算子说明 | 子用例说明 | Shape | DSP Avg | No-DSP Avg | 加速比 |
|---|---|---|---|---|---|---|---|
| `nn_activation_s16_tanh_lm1` | `nn_activation_s16` | int16 sigmoid / tanh 激活 | tanh_lm1 | `size=7` | 235 | 235 | 1.00x |
| `nn_activation_s16_tanh_typical` | `nn_activation_s16` | int16 sigmoid / tanh 激活 | 8000 元素 tanh | `size=8000` | 152,113 | 152,113 | 1.00x |
| `3dim2` | `transpose_s8` | int8 张量转置（按 perm 重排） | 3dim2 | `size=400 ndim=3` | 1,965 | 1,965 | 1.00x |
| `transpose_s8_typical` | `transpose_s8` | int8 张量转置（按 perm 重排） | NHWC→NCHW 1×5×25×64 | `size=8000 NHWC->NCHW 1x5x25x64` | 33,422 | 33,422 | 1.00x |
| `pad_s8_typical` | `pad_s8` | int8 张量 padding | 25×5×64 → 27×7×64 | `in=25x5x64 out=27x7x64` | 53,026 | 53,025 | 1.00x |
| `nwhc` | `transpose_s8` | int8 张量转置（按 perm 重排） | nwhc | `size=3648 ndim=4` | 19,172 | 19,166 | 1.00x |
| `3dim` | `transpose_s8` | int8 张量转置（按 perm 重排） | 3dim | `size=400 ndim=3` | 1,975 | 1,974 | 1.00x |
| `default` | `transpose_s8` | int8 张量转置（按 perm 重排） | default | `size=792 ndim=4` | 3,809 | 3,807 | 1.00x |
| `wchn` | `transpose_s8` | int8 张量转置（按 perm 重排） | wchn | `size=756 ndim=4` | 3,659 | 3,648 | 1.00x |
| `nn_activation_s16_sigmoid_l0` | `nn_activation_s16` | int16 sigmoid / tanh 激活 | sigmoid_l0 | `size=9` | 306 | 305 | 1.00x |
| `matrix` | `transpose_s8` | int8 张量转置（按 perm 重排） | matrix | `size=100 ndim=2` | 523 | 518 | 0.99x |
| `pad_s8_2` | `pad_s8` | int8 张量 padding | 2 | `in=2x2x2` | 455 | 449 | 0.99x |
| `concatenation_s8_w_basic` | `concatenation_s8` | int8 张量按维度拼接 | w_basic | `in=3x2x1x2` | 97 | 95 | 0.98x |
| `svdf_state_s16_s8_svdf_2` | `svdf_state_s16_s8` | SVDF（状态 int16，输入 int8） | svdf_2 | `in=7 feat=10 time=2 rank=2` | 8,246 | 8,049 | 0.98x |
| `nn_activation_s16_sigmoid_l1` | `nn_activation_s16` | int16 sigmoid / tanh 激活 | sigmoid_l1 | `size=7` | 228 | 220 | 0.96x |
| `concatenation_s8_z_basic` | `concatenation_s8` | int8 张量按维度拼接 | z_basic | `in=2x2x2x2` | 163 | 157 | 0.96x |
| `svdf_state_s16_s8_svdf_3` | `svdf_state_s16_s8` | SVDF（状态 int16，输入 int8） | svdf_3 | `in=20 feat=12 time=2 rank=1` | 4,998 | 4,795 | 0.96x |
| `svdf_state_s16_s8_svdf_1` | `svdf_state_s16_s8` | SVDF（状态 int16，输入 int8） | svdf_1 | `in=7 feat=5 time=2 rank=1` | 5,652 | 5,260 | **0.93x** |
| `concatenation_s8_w_tail` | `concatenation_s8` | int8 张量按维度拼接 | w_tail | `in=5x1x1x1` | 66 | 57 | **0.86x** |
| `relu_q15_basic` | `relu_q15` | q15 / int16 ReLU | basic | `size=8` | 88 | 66 | **0.75x** |

---

## 五、整体统计

> 以下统计**不含**整网推理（`ds_cnn_s_s8_inference`），仅针对单算子用例。

| 分档 | 数量 | 占比 |
|------|------|------|
| 加速（>1.0x）| 178 | 89.9% |
| 未加速（≤1.0x）| 20 | 10.1% |
| **合计（单算子）** | 198 | 100% |

- **平均加速比（仅加速档）**：约 **1.46x**
- **最大加速**：`fully_connected_s16_typical` **3.24x**（DSP 56,556 → no-DSP 183,385 cycles）
- **未加速用例中表现最差**：`relu_q15_basic` **0.75x**（DSP 88 vs no-DSP 66 cycles）
- **整网推理**（`ds_cnn_s_s8_inference`）：**2.20x**（DSP 4,745,756 → no-DSP 10,461,584 cycles），详见第二节
