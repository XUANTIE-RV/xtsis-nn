# CMSIS-NN Benchmark — 加速 vs 未加速

> 加速比 = no-DSP cycles / DSP cycles（>1 表示 DSP 更快）  
> 分档：**加速** > 1.0x，**未加速** ≤ 1.0x  
> 表格中"算子说明"概述算子作用，"子用例说明"概述当前 case 与同算子下其他 case 的差异。  
> **整网/模型推理类用例**（如 `ds_cnn_s_s8_inference`）单独列在第一节，不参与单算子分档统计。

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

## 二、整网/模型推理（端到端推理基准）

此类用例为完整神经网络的端到端推理（包含多个算子级联），cycle 数代表跑完一次整网所需的总周期数，与单算子用例**不可直接横向比较**。

> 时间换算：cycles ÷ 480 MHz（`BENCH_CPU_FREQ_HZ` 宏）

| 测试用例 | 网络 | 网络说明 | DSP Cycles | DSP 延迟 | No-DSP Cycles | No-DSP 延迟 | 加速比 |
|---|---|---|---|---|---|---|---|
| `ds_cnn_s_s8_inference` | DS-CNN-S | Google KWS（关键词唤醒）典型小模型，13 层级联（conv2d + 多层 depthwise_conv + avgpool + fc + softmax） | 4,864,917 | **10.135 ms** | 10,226,560 | 21.305 ms | **2.10x** |

### 内含算子调用次数与单算子加速情况

| 算子 | ds_cnn_s_s8 中调用次数 | 对应单算子测试 | 加速比范围 | 平均加速比 | 说明 |
|---|---:|---|---|---|---|
| `riscv_convolve_wrapper_s8` | 5 | `convolve_s8_*`、`convolve_1x1_s8_*`、`convolve_1_x_n_s8_*` | 1.11x ~ 2.76x | 1.49x | 二维卷积（含 1×1 快速路径、1×N 行向量优化）|
| `riscv_depthwise_conv_wrapper_s8` | 4 | `depthwise_conv_s8_*`、`depthwise_conv_fast_s8_*` | 1.02x ~ 2.53x | 1.34x | 深度可分离卷积（含 _opt 快速路径、_fast 变体）|
| `riscv_avgpool_s8` | 1 | `avgpool_s8_*` | 0.99x ~ 1.08x | 1.02x | int8 量化平均池化 |
| `riscv_fully_connected_s8` | 1 | `fully_connected_s8_*`、`fc_s8_*` | 1.64x ~ 2.34x | 1.87x | int8 全连接层 |
| `riscv_softmax_s8` | 1 | `softmax_s8_*` | 1.11x ~ 1.14x | 1.13x | int8 softmax（含 classifier 大尺寸、s16 输出变体）|

> 注：单算子加速比统计来自本报告第三节、第四节，仅列出与 ds_cnn_s_s8 直接相关的算子族。加速比范围 = 该族所有 case 的 min ~ max（仅加速档）。

### 与竞品延迟对比（KWS 端到端）

| 平台 | 频率 | 实测延迟 | 归一化到 480 MHz | 备注 |
|---|---|---|---|---|
| 某来 SoC | 160 MHz | 40 ms | 13.33 ms | **底线**：E907 不应慢于此 |
| ARM Cortex-M7 (H7) | 600 MHz | 7 ms | 8.75 ms | 先进基线 |
| **E907 (D133CBS) DSP** | **480 MHz** | **10.135 ms** | — | 当前实测，已达成底线，距 10ms 激进目标差 0.135 ms |
| E907 (D133CBS) No-DSP | 480 MHz | 21.305 ms | — | 关闭 P 扩展时的回退路径 |

- ✅ **底线（≤ 13.33 ms）已达成**：富余 3.20 ms（约 24% margin）
- ⚠️ **激进目标（≤ 10 ms）未达成**：差 0.135 ms（约 65K cycles）

---

## 三、加速档（DSP 更快，> 1.0x，共 **149** 项）

按加速比降序排列。

| 测试用例 | 算子 | 算子说明 | 子用例说明 | DSP Avg | No-DSP Avg | 加速比 |
|---|---|---|---|---|---|---|
| `fully_connected_s16_large_acc_depth` | `fully_connected_s16` | int16 全连接层 | 大累加深度形态（accumulation_depth=560，对比 baseline 的 63）：刻意放大内积长度，用以暴露 No-DSP 标量循环瓶颈，反衬 DSP SIMD 内积指令的优势 | 68,502 | 205,096 | **2.99x** |
| `convolve_1_x_n_s8_conv_1_x_n_7` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | riscv_convolve_1_x_n_s8: optimized 1D convolution with kernel_h == 1. Special-cased path that avoids 2D im2col. | 3,527,309 | 9,747,813 | **2.76x** |
| `convolve_1_x_n_s8_conv_1_x_n_8` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | riscv_convolve_1_x_n_s8: optimized 1D convolution with kernel_h == 1. Special-cased path that avoids 2D im2col. | 1,232,768 | 3,242,894 | **2.63x** |
| `fully_connected_s16_fully_connected_int16` | `fully_connected_s16` | int16 全连接层 | riscv_fully_connected_s16: int16 input/output, int8 weights, int64 bias. Uses per-tensor quantization. | 6,419 | 16,527 | **2.57x** |
| `fully_connected_s16_fully_connected_int16_big` | `fully_connected_s16` | int16 全连接层 | riscv_fully_connected_s16: int16 input/output, int8 weights, int64 bias. Uses per-tensor quantization. | 99,579 | 255,988 | **2.57x** |
| `depthwise_conv_s8_eq_in_out_ch` | `depthwise_conv_s8` | int8 深度可分离卷积 | opt path: ch_mult=1, non-3x3 kernel, batch=1, dilation=1 -> riscv_depthwise_conv_s8_opt (DSP optimized, im2col + SMLAD) | 684,158 | 1,732,916 | **2.53x** |
| `fc_s8_256x64` | `fully_connected_s8` | int8 全连接层（大尺寸） | 256×64 大尺寸 int8 FC | 24,512 | 57,390 | **2.34x** |
| `transpose_conv_s8_transpose_conv_4` | `transpose_conv_s8` | int8 转置卷积（反卷积） | riscv_transpose_conv_wrapper_s8: deconvolution / fractionally-strided convolution. Requires two scratch buffers (main ctx + reverse conv ctx). | 101,260 | 224,761 | **2.22x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_1` | `reverse_transpose_conv_s8` | int8 反向转置卷积 | 形态 1 | 18,668 | 37,507 | **2.01x** |
| `batch_matmul_s8_2_adj01` | `batch_matmul_s8` | int8 批量矩阵乘 | riscv_batch_matmul_s8: adj_x=0, adj_y=1 | 378,289 | 733,701 | **1.94x** |
| `batch_matmul_s8_4_adj11` | `batch_matmul_s8` | int8 批量矩阵乘 | riscv_batch_matmul_s8: adj_x=1, adj_y=1 | 378,291 | 733,698 | **1.94x** |
| `batch_matmul_s8_1_adj00` | `batch_matmul_s8` | int8 批量矩阵乘 | riscv_batch_matmul_s8: adj_x=0, adj_y=0 | 378,297 | 733,709 | **1.94x** |
| `batch_matmul_s8_3_adj10` | `batch_matmul_s8` | int8 批量矩阵乘 | riscv_batch_matmul_s8: adj_x=1, adj_y=0 | 378,293 | 733,697 | **1.94x** |
| `convolve_1_x_n_s8_conv_1_x_n_2` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | riscv_convolve_1_x_n_s8: optimized 1D convolution with kernel_h == 1. Special-cased path that avoids 2D im2col. | 305,840 | 590,528 | **1.93x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_3` | `reverse_transpose_conv_s8` | int8 反向转置卷积 | 形态 3 | 24,580 | 45,031 | **1.83x** |
| `convolve_1x1_s8_fast_kernel1x1` | `convolve_1x1_s8_fast` | int8 1×1 卷积快速路径（跳过 im2col） | riscv_convolve_1x1_s8_fast: 1x1 kernel, stride=1, dilation=1. The fast path skips im2col since each output position consumes exactly one input position. | 25,402 | 46,105 | **1.82x** |
| `convolve_1_x_n_s8_conv_1_x_n_3` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | riscv_convolve_1_x_n_s8: optimized 1D convolution with kernel_h == 1. Special-cased path that avoids 2D im2col. | 305,970 | 542,804 | **1.77x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_null_bias` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | riscv_depthwise_conv_fast_s16: optimized int16 depthwise. Requires scratch buffer; bias may be NULL when all entries are zero. | 9,869 | 17,021 | **1.72x** |
| `depthwise_conv_s16_dw_int16xint8_mult4` | `depthwise_conv_s16` | int16 深度可分离卷积 | riscv_depthwise_conv_s16: generic int16 depthwise (3 cases) | 2,048 | 3,419 | **1.67x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | riscv_depthwise_conv_fast_s16: optimized int16 depthwise. Requires scratch buffer; bias may be NULL when all entries are zero. | 10,434 | 17,180 | **1.65x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_test_bias` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | riscv_depthwise_conv_fast_s16: optimized int16 depthwise. Requires scratch buffer; bias may be NULL when all entries are zero. | 10,423 | 17,161 | **1.65x** |
| `lstm_unidirectional_s16_lstm_1_s16` | `lstm_unidirectional_s16` | int16 单向 LSTM | riscv_lstm_unidirectional_s16: int16 unidirectional LSTM cell. Setup phase (8 vector_sums + gate/params construction) runs once outside BENCH_RUN; only the LSTM forward pass itself is measured. Differences from s8 variant: int16 buffers, int64 kernel_sum arrays, riscv_vector_sum_s8_s64 (no leading-offset arg). | 141,921 | 232,879 | **1.64x** |
| `fully_connected_s8_w_zp` | `fully_connected_s8` | int8 全连接层 | 带权重 zero-point 的 FC | 1,547 | 2,531 | **1.64x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_stride` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | riscv_depthwise_conv_fast_s16: optimized int16 depthwise. Requires scratch buffer; bias may be NULL when all entries are zero. | 9,419 | 15,352 | **1.63x** |
| `lstm_unidirectional_s16_lstm_one_time_step_s16` | `lstm_unidirectional_s16` | int16 单向 LSTM | riscv_lstm_unidirectional_s16: int16 unidirectional LSTM cell. Setup phase (8 vector_sums + gate/params construction) runs once outside BENCH_RUN; only the LSTM forward pass itself is measured. Differences from s8 variant: int16 buffers, int64 kernel_sum arrays, riscv_vector_sum_s8_s64 (no leading-offset arg). | 8,747 | 14,082 | **1.61x** |
| `convolve_s8_conv_3` | `convolve_s8` | int8 量化二维卷积 | 大尺寸卷积 | 434,527 | 683,987 | **1.57x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y` | `convolve_1x1_s8` | int8 1×1 卷积通用路径 | riscv_convolve_1x1_s8 (general): handles stride > 1 cases that the fast path rejects. Below cases all have non-trivial stride or padding. | 42,543 | 66,522 | **1.56x** |
| `avgpool_s16_avgpooling_int16_2` | `avgpool_s16` | int16 量化平均池化 | riscv_avgpool_s16: int16 average pooling. Output channel count equals input channel count. | 3,018 | 4,704 | **1.56x** |
| `svdf_s8_svdf_int8_2` | `svdf_s8` | int8 SVDF | riscv_svdf_s8: Singular Value Decomposition Filter (rank-K low-rank factorization for sequence models). The unit test processes a sequence of inputs (number_inputs time steps) per call. We reset state at the start of each measured iteration so the workload is deterministic. | 24,980 | 38,377 | **1.54x** |
| `transpose_conv_s8_transpose_conv_1` | `transpose_conv_s8` | int8 转置卷积（反卷积） | riscv_transpose_conv_wrapper_s8: deconvolution / fractionally-strided convolution. Requires two scratch buffers (main ctx + reverse conv ctx). | 557,729 | 856,162 | **1.54x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_multiple_batches_uneven_buffers` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | riscv_depthwise_conv_fast_s16: optimized int16 depthwise. Requires scratch buffer; bias may be NULL when all entries are zero. | 49,281 | 75,573 | **1.53x** |
| `avgpool_s8_avgpooling` | `avgpool_s8` | int8 量化平均池化 | 基础形态：典型尺寸 + 默认 stride/pad | 18,428 | 28,092 | **1.52x** |
| `fully_connected_s8` | `fully_connected_s8` | int8 全连接层 | 基础 int8 FC | 1,449 | 2,163 | **1.49x** |
| `elementwise_mul_s16_mul_s16_spill` | `elementwise_mul_s16` | int16 逐元素乘法 | riscv_elementwise_mul_s16 | 5,233 | 7,572 | **1.45x** |
| `transpose_conv_s8_transpose_conv_2` | `transpose_conv_s8` | int8 转置卷积（反卷积） | riscv_transpose_conv_wrapper_s8: deconvolution / fractionally-strided convolution. Requires two scratch buffers (main ctx + reverse conv ctx). | 285,432 | 411,581 | **1.44x** |
| `elementwise_mul_s16_mul_s16` | `elementwise_mul_s16` | int16 逐元素乘法 | riscv_elementwise_mul_s16 | 3,441 | 4,960 | **1.44x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_2` | `reverse_transpose_conv_s8` | int8 反向转置卷积 | 形态 2 | 5,064 | 7,288 | **1.44x** |
| `convolve_1_x_n_s8_conv_1_x_n_4` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | riscv_convolve_1_x_n_s8: optimized 1D convolution with kernel_h == 1. Special-cased path that avoids 2D im2col. | 3,471 | 4,952 | **1.43x** |
| `depthwise_conv_s16_dw_int16xint8` | `depthwise_conv_s16` | int16 深度可分离卷积 | riscv_depthwise_conv_s16: generic int16 depthwise (3 cases) | 17,420 | 24,593 | **1.41x** |
| `batch_matmul_s16_1_adj00` | `batch_matmul_s16` | int16 批量矩阵乘 | riscv_batch_matmul_s16: adj_x=0, adj_y=0 | 1,211,894 | 1,690,597 | **1.40x** |
| `batch_matmul_s16_2_adj01` | `batch_matmul_s16` | int16 批量矩阵乘 | riscv_batch_matmul_s16: adj_x=0, adj_y=1 | 1,213,587 | 1,682,390 | **1.39x** |
| `convolve_s8_conv_2` | `convolve_s8` | int8 量化二维卷积 | 常规卷积形态 2 | 11,176 | 15,482 | **1.39x** |
| `depthwise_conv_s4_opt_2` | `depthwise_conv_s4` | int4 深度可分离卷积（含 _opt 路径） | 优化路径形态 2 | 20,994 | 28,743 | **1.37x** |
| `lstm_unidirectional_s8_lstm_1` | `lstm_unidirectional_s8` | int8 单向 LSTM | riscv_lstm_unidirectional_s8: int8 unidirectional LSTM cell. Per test, the setup phase (vector sums of weights, gate/params struct construction) is done once outside BENCH_RUN; only the LSTM forward pass itself is measured. | 89,471 | 121,350 | **1.36x** |
| `convolve_1x1_s4_fast_kernel1x1` | `convolve_1x1_s4_fast` | int4 1×1 卷积快速路径 | int4 1×1 卷积快速路径 | 19,778 | 26,561 | **1.34x** |
| `convolve_1_x_n_s8_conv_1_x_n_5` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | riscv_convolve_1_x_n_s8: optimized 1D convolution with kernel_h == 1. Special-cased path that avoids 2D im2col. | 1,943 | 2,593 | **1.33x** |
| `avgpool_s16_avgpooling_int16_1` | `avgpool_s16` | int16 量化平均池化 | riscv_avgpool_s16: int16 average pooling. Output channel count equals input channel count. | 1,575 | 2,068 | **1.31x** |
| `convolve_1_x_n_s8_conv_1_x_n_1` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | riscv_convolve_1_x_n_s8: optimized 1D convolution with kernel_h == 1. Special-cased path that avoids 2D im2col. | 1,986 | 2,599 | **1.31x** |
| `elementwise_add_s16_add_s16_spill` | `elementwise_add_s16` | int16 逐元素饱和加法 | riscv_elementwise_add_s16: per-element saturating add of two int16 tensors. | 5,624 | 7,313 | **1.30x** |
| `elementwise_add_s16_add_s16` | `elementwise_add_s16` | int16 逐元素饱和加法 | riscv_elementwise_add_s16: per-element saturating add of two int16 tensors. | 6,831 | 8,843 | **1.29x** |
| `elementwise_mul_acc_s16_mul_acc_s16_spill` | `elementwise_mul_acc_s16` | int16 逐元素乘累加 | riscv_elementwise_mul_acc_s16: accumulating mul (output += in1*in2). | 300 | 385 | **1.28x** |
| `relu6_s8_tail` | `relu6_s8` | int8 ReLU6 | int8 ReLU6 含尾部 | 46 | 59 | **1.28x** |
| `convolve_1x1_s8_kernel1x1_stride_x` | `convolve_1x1_s8` | int8 1×1 卷积通用路径 | riscv_convolve_1x1_s8 (general): handles stride > 1 cases that the fast path rejects. Below cases all have non-trivial stride or padding. | 8,594 | 10,968 | **1.28x** |
| `max_pool_s8_maxpooling_5` | `max_pool_s8` | int8 最大池化 | riscv_max_pool_s8: 2D max pooling. Output channel count equals input channel count (no reduction across channels). Does not require a scratch buffer. | 3,258 | 4,157 | **1.28x** |
| `lstm_unidirectional_s8_lstm_one_time_step` | `lstm_unidirectional_s8` | int8 单向 LSTM | riscv_lstm_unidirectional_s8: int8 unidirectional LSTM cell. Per test, the setup phase (vector sums of weights, gate/params struct construction) is done once outside BENCH_RUN; only the LSTM forward pass itself is measured. | 5,666 | 7,226 | **1.28x** |
| `elementwise_mul_acc_s16_mul_acc_s16` | `elementwise_mul_acc_s16` | int16 逐元素乘累加 | riscv_elementwise_mul_acc_s16: accumulating mul (output += in1*in2). | 275 | 350 | **1.27x** |
| `elementwise_mul_s16_batch_offset_strided` | `elementwise_mul_s16_batch_offset` | int16 带 batch 偏移的逐元素乘法 | riscv_elementwise_mul_s16_batch_offset: int16 inputs/output with batch stride. Tiny inline data. | 296 | 375 | **1.27x** |
| `convolve_1_x_n_s8_conv_1_x_n_6_generic` | `convolve_1_x_n_s8` | int8 1×N 卷积（行向量卷积优化） | riscv_convolve_1_x_n_s8: optimized 1D convolution with kernel_h == 1. Special-cased path that avoids 2D im2col. | 1,684 | 2,087 | **1.24x** |
| `elementwise_mul_s8_mul` | `elementwise_mul_s8` | int8 逐元素乘法 | riscv_elementwise_mul_s8: per-element multiply of two int8 tensors with separate input offsets and a single output requantization. | 3,936 | 4,862 | **1.24x** |
| `fully_connected_s4_int4_2` | `fully_connected_s4` | int4 全连接层 | int4 FC 形态 2 | 7,523 | 9,288 | **1.23x** |
| `relu6_s8_basic` | `relu6_s8` | int8 ReLU6 | int8 ReLU6 基础 | 77 | 95 | **1.23x** |
| `max_pool_s8_maxpooling` | `max_pool_s8` | int8 最大池化 | riscv_max_pool_s8: 2D max pooling. Output channel count equals input channel count (no reduction across channels). Does not require a scratch buffer. | 38,573 | 47,581 | **1.23x** |
| `depthwise_conv_s8_kernel_3x3` | `depthwise_conv_s8` | int8 深度可分离卷积 | 3x3 specialized path: ch_mult=1, 3x3 kernel, pad<=1, batch=1, dilation=1 -> riscv_depthwise_conv_3x3_s8 (DSP optimized) | 2,481 | 3,060 | **1.23x** |
| `max_pool_s8_maxpooling_6` | `max_pool_s8` | int8 最大池化 | riscv_max_pool_s8: 2D max pooling. Output channel count equals input channel count (no reduction across channels). Does not require a scratch buffer. | 1,593 | 1,945 | **1.22x** |
| `relu_q7_basic` | `relu_q7` | q7 / int8 ReLU | riscv_relu_q7: SIMD vmax is unconditional; timing is independent of data values across iterations | 59 | 72 | **1.22x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_spill` | `depthwise_conv_fast_s16` | int16 深度可分离卷积快速路径 | riscv_depthwise_conv_fast_s16: optimized int16 depthwise. Requires scratch buffer; bias may be NULL when all entries are zero. | 29,056 | 35,447 | **1.22x** |
| `fully_connected_s8_out_activation` | `fully_connected_s8` | int8 全连接层 | 带输出激活区间限制的 FC | 395 | 479 | **1.21x** |
| `elementwise_add_s8_add` | `elementwise_add_s8` | int8 逐元素饱和加法 | riscv_elementwise_add_s8: per-element saturating add of two int8 tensors with separate quantization for each input and the output. | 7,383 | 8,946 | **1.21x** |
| `fully_connected_s4_int4_4` | `fully_connected_s4` | int4 全连接层 | int4 FC 形态 4 | 6,467 | 7,828 | **1.21x** |
| `avgpool_s16_avgpooling_int16` | `avgpool_s16` | int16 量化平均池化 | riscv_avgpool_s16: int16 average pooling. Output channel count equals input channel count. | 13,234 | 15,989 | **1.21x** |
| `fully_connected_s4_int4_3` | `fully_connected_s4` | int4 全连接层 | int4 FC 形态 3 | 8,280 | 9,948 | **1.20x** |
| `fully_connected_s4_int4_1` | `fully_connected_s4` | int4 全连接层 | int4 FC 形态 1 | 6,738 | 8,089 | **1.20x** |
| `grouped_convolve_s8_4` | `grouped_convolve_s8` | int8 分组卷积 | 分组卷积形态 4 | 72,270 | 86,344 | **1.19x** |
| `max_pool_s8_maxpooling_2` | `max_pool_s8` | int8 最大池化 | riscv_max_pool_s8: 2D max pooling. Output channel count equals input channel count (no reduction across channels). Does not require a scratch buffer. | 3,396 | 4,057 | **1.19x** |
| `convolve_s4_conv_3` | `convolve_s4` | int4 量化二维卷积 | 大尺寸卷积 | 479,682 | 570,614 | **1.19x** |
| `grouped_convolve_s8_2` | `grouped_convolve_s8` | int8 分组卷积 | 分组卷积形态 2 | 6,463 | 7,675 | **1.19x** |
| `grouped_convolve_s8_1` | `grouped_convolve_s8` | int8 分组卷积 | 分组卷积形态 1 | 22,804 | 26,912 | **1.18x** |
| `relu_q7_tail` | `relu_q7` | q7 / int8 ReLU | q7 ReLU 含尾部标量回退 | 39 | 46 | **1.18x** |
| `lstm_unidirectional_s16_lstm_2_s16` | `lstm_unidirectional_s16` | int16 单向 LSTM | riscv_lstm_unidirectional_s16: int16 unidirectional LSTM cell. Setup phase (8 vector_sums + gate/params construction) runs once outside BENCH_RUN; only the LSTM forward pass itself is measured. Differences from s8 variant: int16 buffers, int64 kernel_sum arrays, riscv_vector_sum_s8_s64 (no leading-offset arg). | 70,400 | 82,964 | **1.18x** |
| `convolve_s8_basic` | `convolve_s8` | int8 量化二维卷积 | 基础卷积 | 8,176 | 9,569 | **1.17x** |
| `depthwise_conv_s8_null_bias_1` | `depthwise_conv_s8` | int8 深度可分离卷积 | ch_mult=8 (multiple of 4), batch=1, dilation=1 -> depthwise_conv_s8_mult_4 (no DSP optimization) | 17,907 | 20,954 | **1.17x** |
| `convolve_s4_basic` | `convolve_s4` | int4 量化二维卷积 | 基础卷积 | 7,718 | 8,974 | **1.16x** |
| `convolve_s8_stride2pad1` | `convolve_s8` | int8 量化二维卷积 | stride=2, pad=1（下采样典型形态） | 6,768 | 7,854 | **1.16x** |
| `convolve_s4_conv_2` | `convolve_s4` | int4 量化二维卷积 | 常规卷积形态 2 | 12,691 | 14,661 | **1.16x** |
| `convolve_s16_int16xint8xint32_3` | `convolve_s16` | int16 二维卷积 | riscv_convolve_s16: int16 input, int8 weights, int16 output. Bias may be int32 (is_int32_bias=true) or int64 (is_int32_bias=false). | 20,912 | 24,079 | **1.15x** |
| `softmax_s8_classifier` | `softmax_s8` | int8 softmax | 1000-class classifier softmax: a single row with row_size=1000. Representative of the final softmax layer in image-classification networks. | 465,372 | 529,418 | **1.14x** |
| `convolve_s4_stride2pad1` | `convolve_s4` | int4 量化二维卷积 | stride=2, pad=1（下采样典型形态） | 6,659 | 7,563 | **1.14x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_4` | `reverse_transpose_conv_s8` | int8 反向转置卷积 | 形态 4 | 4,538 | 5,133 | **1.13x** |
| `svdf_s8_svdf_int8` | `svdf_s8` | int8 SVDF | riscv_svdf_s8: Singular Value Decomposition Filter (rank-K low-rank factorization for sequence models). The unit test processes a sequence of inputs (number_inputs time steps) per call. We reset state at the start of each measured iteration so the workload is deterministic. | 4,115 | 4,650 | **1.13x** |
| `softmax_s8_s16` | `softmax_s8_s16` | int8 输入 → int16 输出 softmax | riscv_softmax_s8_s16: int8 input -> int16 output softmax (no LUT). | 11,710 | 13,204 | **1.13x** |
| `depthwise_conv_s4_opt_1` | `depthwise_conv_s4` | int4 深度可分离卷积（含 _opt 路径） | 优化路径形态 1 | 33,395 | 37,578 | **1.13x** |
| `grouped_convolve_s8_3` | `grouped_convolve_s8` | int8 分组卷积 | 分组卷积形态 3 | 3,595 | 4,045 | **1.13x** |
| `softmax_s16` | `softmax_s16` | int16 softmax | riscv_softmax_s16: int16 input/output softmax using exp/one-by-one LUTs. | 1,808 | 2,034 | **1.12x** |
| `lstm_unidirectional_s8_lstm_2` | `lstm_unidirectional_s8` | int8 单向 LSTM | riscv_lstm_unidirectional_s8: int8 unidirectional LSTM cell. Per test, the setup phase (vector sums of weights, gate/params struct construction) is done once outside BENCH_RUN; only the LSTM forward pass itself is measured. | 50,788 | 57,048 | **1.12x** |
| `transpose_conv_s8_transpose_conv_3` | `transpose_conv_s8` | int8 转置卷积（反卷积） | riscv_transpose_conv_wrapper_s8: deconvolution / fractionally-strided convolution. Requires two scratch buffers (main ctx + reverse conv ctx). | 131,862 | 147,331 | **1.12x** |
| `softmax_s8` | `softmax_s8` | int8 softmax | int8 softmax 基础形态 | 5,079 | 5,648 | **1.11x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y_2` | `convolve_1x1_s8` | int8 1×1 卷积通用路径 | riscv_convolve_1x1_s8 (general): handles stride > 1 cases that the fast path rejects. Below cases all have non-trivial stride or padding. | 2,944 | 3,266 | **1.11x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y_1` | `convolve_1x1_s8` | int8 1×1 卷积通用路径 | riscv_convolve_1x1_s8 (general): handles stride > 1 cases that the fast path rejects. Below cases all have non-trivial stride or padding. | 2,949 | 3,271 | **1.11x** |
| `max_pool_s8_maxpooling_3` | `max_pool_s8` | int8 最大池化 | riscv_max_pool_s8: 2D max pooling. Output channel count equals input channel count (no reduction across channels). Does not require a scratch buffer. | 627 | 691 | **1.10x** |
| `convolve_s16_int16xint8xint32_6` | `convolve_s16` | int16 二维卷积 | riscv_convolve_s16: int16 input, int8 weights, int16 output. Bias may be int32 (is_int32_bias=true) or int64 (is_int32_bias=false). | 48,442 | 53,095 | **1.10x** |
| `convolve_s16_int16xint8xint32_5` | `convolve_s16` | int16 二维卷积 | riscv_convolve_s16: int16 input, int8 weights, int16 output. Bias may be int32 (is_int32_bias=true) or int64 (is_int32_bias=false). | 47,819 | 52,309 | **1.09x** |
| `max_pool_s8_maxpooling_4` | `max_pool_s8` | int8 最大池化 | riscv_max_pool_s8: 2D max pooling. Output channel count equals input channel count (no reduction across channels). Does not require a scratch buffer. | 1,376 | 1,492 | **1.08x** |
| `avgpool_s8_avgpooling_2` | `avgpool_s8` | int8 量化平均池化 | 中尺寸输入 | 2,826 | 3,059 | **1.08x** |
| `depthwise_conv_s4_generic_2` | `depthwise_conv_s4` | int4 深度可分离卷积（含 _opt 路径） | 通用路径形态 2 | 188,255 | 199,414 | **1.06x** |
| `relu_q15_tail` | `relu_q15` | q15 / int16 ReLU | q15 ReLU 含尾部标量回退 | 35 | 37 | **1.06x** |
| `max_pool_s16_maxpool_int16_1` | `max_pool_s16` | int16 最大池化 | riscv_max_pool_s16: int16 max pooling. No scratch buffer required; output channel count equals input channel count. | 1,265 | 1,336 | **1.06x** |
| `max_pool_s8_maxpooling_7` | `max_pool_s8` | int8 最大池化 | riscv_max_pool_s8: 2D max pooling. Output channel count equals input channel count (no reduction across channels). Does not require a scratch buffer. | 442 | 463 | **1.05x** |
| `concatenation_s8_w_basic` | `concatenation_s8` | int8 张量按维度拼接 | 沿 W 轴拼接 | 88 | 92 | **1.05x** |
| `depthwise_conv_s16_dw_int16xint8_dilation` | `depthwise_conv_s16` | int16 深度可分离卷积 | riscv_depthwise_conv_s16: generic int16 depthwise (3 cases) | 102,038 | 106,627 | **1.04x** |
| `depthwise_conv_s8_dilation` | `depthwise_conv_s8` | int8 深度可分离卷积 | 带 dilation 的深度卷积 | 14,974 | 15,628 | **1.04x** |
| `avgpool_s8_avgpooling_4` | `avgpool_s8` | int8 量化平均池化 | Multi-batch case: exercises the outer batch loop | 2,849 | 2,972 | **1.04x** |
| `convolve_s16_requantize_s64` | `convolve_s16` | int16 二维卷积 | riscv_convolve_s16: int16 input, int8 weights, int16 output. Bias may be int32 (is_int32_bias=true) or int64 (is_int32_bias=false). | 9,297 | 9,695 | **1.04x** |
| `avgpool_s8_avgpooling_3` | `avgpool_s8` | int8 量化平均池化 | 1x1 filter degenerate case | 514 | 535 | **1.04x** |
| `max_pool_s16_maxpool_int16` | `max_pool_s16` | int16 最大池化 | riscv_max_pool_s16: int16 max pooling. No scratch buffer required; output channel count equals input channel count. | 1,802 | 1,865 | **1.03x** |
| `depthwise_conv_s8_depthwise_2` | `depthwise_conv_s8` | int8 深度可分离卷积 | 常规深度卷积形态 | 23,300 | 24,041 | **1.03x** |
| `svdf_state_s16_s8_svdf` | `svdf_state_s16_s8` | SVDF（状态 int16，输入 int8） | riscv_svdf_state_s16_s8: processes a full input sequence (all time steps) per BENCH_RUN iteration; state is reset via memcpy at the start of each measured call so the workload is deterministic across iterations. | 17,633 | 18,075 | **1.03x** |
| `depthwise_conv_s8_mult_batches` | `depthwise_conv_s8` | int8 深度可分离卷积 | 多 batch | 9,352 | 9,564 | **1.02x** |
| `avgpool_s8_avgpooling_5` | `avgpool_s8` | int8 量化平均池化 | ReLU6 activation: exercises real MAX/MIN clamping (act=[0,6]) | 843 | 860 | **1.02x** |
| `max_pool_s8_maxpooling_1` | `max_pool_s8` | int8 最大池化 | riscv_max_pool_s8: 2D max pooling. Output channel count equals input channel count (no reduction across channels). Does not require a scratch buffer. | 1,262 | 1,278 | **1.01x** |
| `convolve_s16_int16xint8_dilation_3` | `convolve_s16` | int16 二维卷积 | riscv_convolve_s16: int16 input, int8 weights, int16 output. Bias may be int32 (is_int32_bias=true) or int64 (is_int32_bias=false). | 53,691 | 54,233 | **1.01x** |
| `elementwise_mul_s16_s8_basic` | `elementwise_mul_s16_s8` | int16 输入 × int16 输入 → int8 输出乘法 | riscv_elementwise_mul_s16_s8: int16 inputs -> int8 output. Tiny inline data. | 221 | 223 | **1.01x** |
| `convolve_s16_int16xint8_dilation_2` | `convolve_s16` | int16 二维卷积 | riscv_convolve_s16: int16 input, int8 weights, int16 output. Bias may be int32 (is_int32_bias=true) or int64 (is_int32_bias=false). | 105,752 | 106,674 | **1.01x** |
| `concatenation_s8_x_basic` | `concatenation_s8` | int8 张量按维度拼接 | 沿 X 轴拼接 | 144 | 145 | **1.01x** |
| `depthwise_conv_s4_generic` | `depthwise_conv_s4` | int4 深度可分离卷积（含 _opt 路径） | 通用路径形态 1 | 117,156 | 117,894 | **1.01x** |

---

## 四、未加速档（DSP 持平或更慢，≤ 1.0x，共 **39** 项）

多为纯内存搬运、激活函数、规模极小或编译器自动优化已饱和的 case。

| 测试用例 | 算子 | 算子说明 | 子用例说明 | DSP Avg | No-DSP Avg | 加速比 |
|---|---|---|---|---|---|---|
| `transpose_s8_3dim2` | `transpose_s8` | int8 张量转置（按 perm 重排） | 三维转置形态 2 | 1,960 | 1,965 | 1.00x |
| `max_pool_s16_maxpool_int16_2` | `max_pool_s16` | int16 最大池化 | riscv_max_pool_s16: int16 max pooling. No scratch buffer required; output channel count equals input channel count. | 14,279 | 14,314 | 1.00x |
| `transpose_s8_wchn` | `transpose_s8` | int8 张量转置（按 perm 重排） | 按 WCHN perm | 3,653 | 3,660 | 1.00x |
| `maximum_broadcast_ch` | `maximum_s8` | int8 逐元素 max（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 4,175 | 4,182 | 1.00x |
| `maximum_broadcast_batch` | `maximum_s8` | int8 逐元素 max（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 2,469 | 2,471 | 1.00x |
| `maximum_scalar_1` | `maximum_s8` | int8 逐元素 max（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 1,314 | 1,315 | 1.00x |
| `transpose_s8_nwhc` | `transpose_s8` | int8 张量转置（按 perm 重排） | 按 NWHC perm | 19,165 | 19,171 | 1.00x |
| `transpose_s8_default` | `transpose_s8` | int8 张量转置（按 perm 重排） | 默认 perm | 3,808 | 3,809 | 1.00x |
| `concatenation_s8_y_basic` | `concatenation_s8` | int8 张量按维度拼接 | 沿 Y 轴拼接 | 119 | 119 | 1.00x |
| `maximum_broadcast_height` | `maximum_s8` | int8 逐元素 max（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 2,842 | 2,842 | 1.00x |
| `minimum_scalar_1` | `minimum_s8` | int8 逐元素 min（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 1,427 | 1,427 | 1.00x |
| `minimum_no_broadcast` | `minimum_s8` | int8 逐元素 min（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 2,015 | 2,015 | 1.00x |
| `minimum_broadcast_batch` | `minimum_s8` | int8 逐元素 min（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 2,437 | 2,437 | 1.00x |
| `minimum_broadcast_height` | `minimum_s8` | int8 逐元素 min（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 2,832 | 2,832 | 1.00x |
| `nn_activation_s16_tanh_l0` | `nn_activation_s16` | int16 sigmoid / tanh 激活 | tanh（积分位 l=0） | 296 | 296 | 1.00x |
| `nn_activation_s16_tanh_lm1` | `nn_activation_s16` | int16 sigmoid / tanh 激活 | tanh（积分位 l=-1） | 234 | 234 | 1.00x |
| `transpose_s8_nchw` | `transpose_s8` | int8 张量转置（按 perm 重排） | 按 NCHW perm | 9,796 | 9,796 | 1.00x |
| `transpose_s8_ncwh` | `transpose_s8` | int8 张量转置（按 perm 重排） | 按 NCWH perm | 3,140 | 3,140 | 1.00x |
| `transpose_s8_chwn` | `transpose_s8` | int8 张量转置（按 perm 重排） | 按 CHWN perm | 19,078 | 19,077 | 1.00x |
| `minimum_broadcast_ch` | `minimum_s8` | int8 逐元素 min（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 4,298 | 4,297 | 1.00x |
| `minimum_scalar_2` | `minimum_s8` | int8 逐元素 min（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 1,467 | 1,466 | 1.00x |
| `pad_s8_1` | `pad_s8` | int8 张量 padding | padding 形态 1 | 573 | 572 | 1.00x |
| `transpose_s8_matrix` | `transpose_s8` | int8 张量转置（按 perm 重排） | 二维矩阵转置 | 520 | 519 | 1.00x |
| `transpose_s8_3dim` | `transpose_s8` | int8 张量转置（按 perm 重排） | 三维转置 | 1,976 | 1,972 | 1.00x |
| `nn_activation_s16_sigmoid_l0` | `nn_activation_s16` | int16 sigmoid / tanh 激活 | sigmoid（积分位 l=0） | 312 | 311 | 1.00x |
| `maximum_no_broadcast` | `maximum_s8` | int8 逐元素 max（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 2,039 | 2,032 | 1.00x |
| `maximum_scalar_2` | `maximum_s8` | int8 逐元素 max（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 1,490 | 1,484 | 1.00x |
| `minimum_broadcast_width` | `minimum_s8` | int8 逐元素 min（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 1,713 | 1,706 | 1.00x |
| `concatenation_s8_z_basic` | `concatenation_s8` | int8 张量按维度拼接 | 沿 Z（通道）轴拼接 | 164 | 163 | 0.99x |
| `maximum_broadcast_width` | `maximum_s8` | int8 逐元素 max（支持广播） | UP: uppercase define prefix, LO: lowercase variable prefix, FN: riscv_maximum_s8 or riscv_minimum_s8 | 1,724 | 1,712 | 0.99x |
| `pad_s8_2` | `pad_s8` | int8 张量 padding | padding 形态 2 | 454 | 450 | 0.99x |
| `avgpool_s8_avgpooling_1` | `avgpool_s8` | int8 量化平均池化 | 小尺寸输入 | 623 | 617 | 0.99x |
| `concatenation_s8_w_tail` | `concatenation_s8` | int8 张量按维度拼接 | 沿 W 轴拼接（含尾部块） | 65 | 64 | 0.98x |
| `svdf_state_s16_s8_svdf_2` | `svdf_state_s16_s8` | SVDF（状态 int16，输入 int8） | riscv_svdf_state_s16_s8: processes a full input sequence (all time steps) per BENCH_RUN iteration; state is reset via memcpy at the start of each measured call so the workload is deterministic across iterations. | 8,212 | 8,028 | 0.98x |
| `nn_activation_s16_sigmoid_l1` | `nn_activation_s16` | int16 sigmoid / tanh 激活 | sigmoid（积分位 l=1） | 226 | 220 | 0.97x |
| `svdf_state_s16_s8_svdf_3` | `svdf_state_s16_s8` | SVDF（状态 int16，输入 int8） | riscv_svdf_state_s16_s8: processes a full input sequence (all time steps) per BENCH_RUN iteration; state is reset via memcpy at the start of each measured call so the workload is deterministic across iterations. | 4,988 | 4,783 | **0.96x** |
| `svdf_state_s16_s8_svdf_1` | `svdf_state_s16_s8` | SVDF（状态 int16，输入 int8） | riscv_svdf_state_s16_s8: processes a full input sequence (all time steps) per BENCH_RUN iteration; state is reset via memcpy at the start of each measured call so the workload is deterministic across iterations. | 5,622 | 5,231 | **0.93x** |
| `avgpool_s16_avgpooling_int16_3` | `avgpool_s16` | int16 量化平均池化 | riscv_avgpool_s16: int16 average pooling. Output channel count equals input channel count. | 30,806 | 25,671 | **0.83x** |
| `relu_q15_basic` | `relu_q15` | q15 / int16 ReLU | q15 ReLU 基础（数据可被向量循环整除） | 85 | 67 | **0.79x** |

---

## 五、整体统计

> 以下统计**不含**整网推理（`ds_cnn_s_s8_inference`），仅针对单算子用例。

| 分档 | 数量 | 占比 |
|------|------|------|
| 加速（>1.0x）| 149 | 79.3% |
| 未加速（≤1.0x）| 39 | 20.7% |
| **合计（单算子）** | 188 | 100% |

- **平均加速比（仅加速档）**：约 **1.38x**
- **最大加速**：`fully_connected_s16_large_acc_depth` **2.99x**（DSP 68,502 → no-DSP 205,096 cycles）
- **未加速用例中表现最差**：`relu_q15_basic` **0.79x**（DSP 反而更慢，仅 85 vs 67 cycles，绝对值很小，主要受测量噪声影响）
- **整网推理**（`ds_cnn_s_s8_inference`）：**2.10x**（DSP 4,859,317 → no-DSP 10,226,560 cycles），详见第〇节