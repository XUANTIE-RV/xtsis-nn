# R1S3P5 FPGA vs D133CBS 性能对比分析


对比 R1S3P5 XuanTie FPGA（带 misaligned trap handler）与 D133CBS 量产芯片的 benchmark 性能。
两者均使用 E907 CPU、相同编译器（GCC 14.3.0）、相同优化级别（-Ofast）。

---

## 一、整网推理（DS-CNN-S）

| 模式 | D133CBS (cycles) | R1S3P5 (cycles) | 变化 |
|---|---:|---:|---|
| DSP | 4,745,756 | 4,686,088 | 0.987x (-1.3%) |
| NoDSP | 10,461,584 | 10,434,875 | 0.997x (-0.3%) |

---

## 二、DSP 单算子对比

- 对比 case 数：**198**
- 变慢（>10%）：**43** 个
- 持平（±10%）：**148** 个
- 变快（>5%）：**7** 个

### 变慢的 case

| Case | Shape | D133CBS | R1S3P5 | 倍数 | 原因 |
|---|---|---:|---:|---|---|
| `depthwise_conv_s4_opt_2` | `in=6x6x19 filt=5x5 stride=1x1 out=2x2x19` | 21,003 | 241,286 | 11.49x | 大量非对齐 trap |
| `convolve_1x1_s8_fast_kernel1x1` | `in=7x5x19 filt=1x1 stride=1x1 out=7x5x7` | 25,150 | 227,946 | 9.06x | 大量非对齐 trap |
| `fully_connected_s16_fully_connected_int16` | `in=63 out=11` | 6,418 | 56,891 | 8.86x | 大量非对齐 trap |
| `transpose_conv_s8_transpose_conv_1` | `in=9x9x9 filt=6x6 stride=2x2 out=18x18x3` | 557,729 | 4,514,624 | 8.09x | 大量非对齐 trap |
| `transpose_conv_s8_transpose_conv_2` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,424 | 2,029,163 | 7.11x | 大量非对齐 trap |
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,413 | 2,024,849 | 7.09x | 大量非对齐 trap |
| `fully_connected_s4_int4_4` | `in=85 out=19` | 6,466 | 44,485 | 6.88x | 大量非对齐 trap |
| `convolve_1x1_s8_kernel1x1_stride_x_y` | `in=7x6x23 filt=1x1 stride=2x2 out=4x3x15` | 41,735 | 266,019 | 6.37x | 大量非对齐 trap |
| `minimum_broadcast_height` | `out=272` | 1,611 | 9,370 | 5.82x | 大量非对齐 trap |
| `convolve_1x1_s4_fast_kernel1x1` | `in=7x5x19 filt=1x1 stride=1x1 out=7x5x7` | 19,785 | 114,716 | 5.80x | 大量非对齐 trap |
| `maximum_broadcast_height` | `out=272` | 1,623 | 9,391 | 5.79x | 大量非对齐 trap |
| `minimum_broadcast_width` | `out=152` | 1,154 | 6,011 | 5.21x | 大量非对齐 trap |
| `maximum_broadcast_width` | `out=152` | 1,165 | 6,026 | 5.17x | 大量非对齐 trap |
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,764 | 3,697,657 | 4.87x | 大量非对齐 trap |
| `fully_connected_s4_int4_3` | `in=86 out=25` | 8,278 | 38,303 | 4.63x | 大量非对齐 trap |
| `fully_connected_s4_int4_1` | `in=82 out=21` | 6,734 | 30,568 | 4.54x | 大量非对齐 trap |
| `lstm_unidirectional_s8_lstm_1` | `in=22 hidden=11 steps=10 batch=1` | 89,493 | 367,656 | 4.11x | 大量非对齐 trap |
| `convolve_1x1_s8_kernel1x1_stride_x` | `in=7x4x9 filt=1x1 stride=3x1 out=3x4x5` | 8,362 | 33,432 | 4.00x | 大量非对齐 trap |
| `minimum_broadcast_batch` | `out=252` | 1,271 | 5,040 | 3.97x | 大量非对齐 trap |
| `maximum_broadcast_batch` | `out=252` | 1,287 | 5,010 | 3.89x | 大量非对齐 trap |
| `avgpool_s16_avgpooling_int16` | `in=6x4x17 filt=2x3 stride=2x1 out=3x4x17` | 9,052 | 31,498 | 3.48x | 大量非对齐 trap |
| `max_pool_s16_maxpool_int16_2` | `in=7x7x3 filt=3x3 stride=1x1 out=5x5x3` | 10,323 | 34,504 | 3.34x | 大量非对齐 trap |
| `depthwise_conv_s4_opt_1` | `in=1x23x22 filt=1x3 stride=1x1 out=1x21x22` | 33,402 | 108,913 | 3.26x | 大量非对齐 trap |
| `depthwise_conv_s8_kernel_3x3` | `in=4x5x5 filt=3x3 pad=1 stride=1 out=2x3x5` | 2,719 | 8,723 | 3.21x | 大量非对齐 trap |
| `lstm_unidirectional_s8_lstm_one_time_step` | `in=22 hidden=3 steps=1 batch=3` | 5,666 | 15,522 | 2.74x | 非对齐 trap 开销 |
| `lstm_unidirectional_s16_lstm_1_s16` | `in=22 hidden=11 steps=10 batch=1` | 141,833 | 377,443 | 2.66x | 非对齐 trap 开销 |
| `max_pool_s8_maxpooling_6` | `in=1x5x17 filt=3x4 stride=1x3 out=1x2x17` | 1,595 | 4,130 | 2.59x | 非对齐 trap 开销 |
| `depthwise_conv_s8_eq_in_out_ch` | `in=7x5x250 filt=2x2 out=7x5x250` | 694,937 | 1,725,610 | 2.48x | 非对齐 trap 开销 |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_spill` | `in=4x4x5 filt=3x3 stride=2x1 out=2x4x5` | 29,064 | 68,660 | 2.36x | 非对齐 trap 开销 |
| `convolve_s4_conv_2` | `in=6x3x2 filt=3x3 stride=1x1 out=6x3x4` | 12,737 | 29,866 | 2.34x | 非对齐 trap 开销 |
| `fully_connected_s8_out_activation` | `in=10 out=4` | 395 | 885 | 2.24x | 非对齐 trap 开销 |
| `max_pool_s8_maxpooling_2` | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 3,397 | 7,604 | 2.24x | 非对齐 trap 开销 |
| `reverse_transpose_conv_s8_reverse_transpose_conv_2` | `in=2x1x17 filt=1x1 stride=2x2 out=4x2x5` | 5,065 | 10,889 | 2.15x | 非对齐 trap 开销 |
| `avgpool_s8_avgpooling_2` | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 2,826 | 6,026 | 2.13x | 非对齐 trap 开销 |
| `convolve_1x1_s8_kernel1x1_stride_x_y_1` | `in=4x4x5 filt=1x1 stride=2x2 out=2x2x5` | 2,885 | 5,784 | 2.00x | 非对齐 trap 开销 |
| `convolve_1x1_s8_kernel1x1_stride_x_y_2` | `in=4x4x5 filt=1x1 stride=3x3 out=2x2x5` | 2,880 | 5,773 | 2.00x | 非对齐 trap 开销 |
| `lstm_unidirectional_s8_lstm_2` | `in=6 hidden=7 steps=9 batch=1` | 50,744 | 97,704 | 1.93x | 非对齐 trap 开销 |
| `lstm_unidirectional_s16_lstm_one_time_step_s16` | `in=22 hidden=3 steps=1 batch=3` | 8,754 | 16,178 | 1.85x | 非对齐 trap 开销 |
| `convolve_s8_conv_2` | `in=6x3x2 filt=3x3 stride=1x1 out=6x3x4` | 11,163 | 19,888 | 1.78x | 非对齐 trap 开销 |
| `transpose_conv_s8_transpose_conv_3` | `in=1x7x7 filt=5x1 stride=2x5 out=2x35x5` | 131,789 | 222,226 | 1.69x | 非对齐 trap 开销 |
| `lstm_unidirectional_s16_lstm_2_s16` | `in=6 hidden=7 steps=9 batch=1` | 70,371 | 118,272 | 1.68x | 非对齐 trap 开销 |
| `convolve_s4_stride2pad1` | `in=7x7x1 filt=3x3 stride=2x2 out=4x4x1` | 6,658 | 8,642 | 1.30x | 轻微差异 |
| `grouped_convolve_s8_3` | `in=3x2x2 filt=3x2 stride=2x2 out=2x1x4` | 3,602 | 4,060 | 1.13x | 轻微差异 |

### 变快的 case

| Case | Shape | D133CBS | R1S3P5 | 倍数 |
|---|---|---:|---:|---|
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 354,916 | 295,306 | 0.83x |
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 5,250,046 | 4,530,061 | 0.86x |
| `elementwise_mul_s16_typical` | `size=8000` | 216,061 | 192,068 | 0.89x |
| `concatenation_s8_w_tail` | `in=5x1x1x1` | 66 | 60 | 0.91x |
| `concatenation_s8_w_basic` | `in=3x2x1x2` | 97 | 90 | 0.93x |
| `elementwise_add_s16_typical` | `size=8000` | 457,129 | 433,433 | 0.95x |
| `concatenation_s8_y_basic` | `in=2x2x2x1` | 119 | 113 | 0.95x |

---

## 三、NoDSP 单算子对比

- 对比 case 数：**198**
- 变慢（>10%）：**4** 个
- 持平（±10%）：**187** 个
- 变快（>5%）：**7** 个

### 变慢的 case

| Case | Shape | D133CBS | R1S3P5 | 倍数 | 原因 |
|---|---|---:|---:|---|---|
| `depthwise_conv_s8_kernel_3x3` | `in=4x5x5 filt=3x3 pad=1 stride=1 out=2x3x5` | 3,372 | 9,417 | 2.79x | 非对齐 trap 开销 |
| `max_pool_s16_maxpool_int16_2` | `in=7x7x3 filt=3x3 stride=1x1 out=5x5x3` | 14,536 | 39,591 | 2.72x | 非对齐 trap 开销 |
| `max_pool_s8_maxpooling_6` | `in=1x5x17 filt=3x4 stride=1x3 out=1x2x17` | 1,954 | 4,602 | 2.36x | 非对齐 trap 开销 |
| `max_pool_s8_maxpooling_2` | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 4,071 | 8,551 | 2.10x | 非对齐 trap 开销 |

### 变快的 case

| Case | Shape | D133CBS | R1S3P5 | 倍数 |
|---|---|---:|---:|---|
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 533,055 | 466,153 | 0.87x |
| `elementwise_mul_s16_typical` | `size=8000` | 292,009 | 266,732 | 0.91x |
| `concatenation_s8_w_basic` | `in=3x2x1x2` | 95 | 87 | 0.92x |
| `concatenation_s8_y_basic` | `in=2x2x2x1` | 120 | 112 | 0.93x |
| `concatenation_s8_x_basic` | `in=2x2x1x2` | 144 | 135 | 0.94x |
| `elementwise_add_s16_typical` | `size=8000` | 601,513 | 565,391 | 0.94x |
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 14,194,800 | 13,413,720 | 0.94x |

---

## 四、总结

- **DSP**：平均 1.66x，中位数 1.00x（198 case）
- **NoDSP**：平均 1.03x，中位数 1.00x（198 case）

### 性能差异原因

1. **非对齐 trap 开销**（主要因素）：R1S3P5 FPGA 不支持硬件非对齐访问，每次非对齐 load/store
   触发 trap handler 软件模拟，额外开销约 50-200 cycles/次。对 int16 (s16) 和 int4 (s4) 算子影响
   最大，因为这些数据类型的 channel 维度常导致非 4 字节对齐的指针。
2. **FPGA vs 硅片微架构差异**：FPGA 的时钟频率、流水线深度、缓存行为可能与量产芯片不同。
3. **D133CBS 量产芯片无 trap 开销**：E907 硅片硬件原生支持非对齐访问，性能无损。
