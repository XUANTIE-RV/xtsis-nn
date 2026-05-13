# CMSIS-NN Benchmark — 全量测试数据

## 一、测试环境

| 项目 | 值 |
|---|---|
| 开发板 | D133CBS (ArtInChip) |
| CPU | E907 RISC-V, 480 MHz |
| DSP 扩展 | P extension (zpn0p9) |
| 编译器 | riscv64-unknown-elf-gcc 14.3.0 |
| 优化级别 | -Ofast |
| 迭代次数 | 5 (1 warmup + 5 measured) |
| 计时方式 | rdcycle 指令 (cycle-accurate) |

---

## 二、整网推理（DS-CNN-S）

| Case | Shape / 网络 | Min | Max | Avg | Iter | 延迟 @480 MHz | 模式 |
|---|---|---:|---:|---:|---:|---:|---|
| `ds_cnn_s_s8_inference` | DS-CNN-S int8 (KWS, 13 层级联) | 4,745,700 | 4,745,894 | **4,745,756** | 5 | **9.887 ms** | DSP 启用 |
| `ds_cnn_s_s8_inference` | DS-CNN-S int8 (KWS, 13 层级联) | 10,461,448 | 10,461,685 | 10,461,584 | 5 | 21.795 ms | DSP 关闭 |

**整网加速比（No-DSP avg / DSP avg）：**2.20x****

---

## 三、单算子全量数据

每个算子一节。每个 case 单独占一行，DSP 与 No-DSP 数据并排展示。

### avgpool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s16_avgpooling_int16` | `in=6x4x17 filt=2x3 stride=2x1 out=3x4x17` | 9,011 | 9,187 | **9,052** | 15,956 | 16,047 | 15,990 | 5 | **1.77x** |
| `avgpool_s16_avgpooling_int16_1` | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 1,889 | 2,001 | **1,921** | 2,050 | 2,139 | 2,072 | 5 | **1.08x** |
| `avgpool_s16_avgpooling_int16_2` | `in=9x1x20 filt=1x1 stride=2x1 out=5x1x20` | 2,739 | 2,978 | **2,797** | 4,688 | 4,738 | 4,704 | 5 | **1.68x** |
| `avgpool_s16_avgpooling_int16_3` | `in=22x12x8 filt=6x5 stride=9x5 out=3x3x8` | 13,467 | 14,058 | **13,659** | 25,521 | 25,914 | 25,672 | 5 | **1.88x** |
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,773 | 23,918 | **23,810** | 46,238 | 46,258 | 46,245 | 5 | **1.94x** |

### avgpool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s8_avgpooling` | `in=22x12x20 filt=6x5 stride=9x5 out=3x3x20` | 18,401 | 18,479 | **18,429** | 28,082 | 28,158 | 28,101 | 5 | **1.52x** |
| `avgpool_s8_avgpooling_1` | `in=9x5x3 filt=9x5 stride=1x2 out=1x1x3` | 607 | 675 | **626** | 600 | 708 | 629 | 5 | 1.00x |
| `avgpool_s8_avgpooling_2` | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 2,812 | 2,862 | **2,826** | 3,032 | 3,115 | 3,051 | 5 | **1.08x** |
| `avgpool_s8_avgpooling_3` | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 492 | 583 | **516** | 513 | 586 | 535 | 5 | 1.04x |
| `avgpool_s8_avgpooling_4` | `in=1x20x2 filt=1x3 stride=1x3 out=1x7x2` | 2,832 | 2,898 | **2,849** | 2,949 | 3,019 | 2,972 | 5 | 1.04x |
| `avgpool_s8_avgpooling_5` | `in=3x3x1 filt=1x3 stride=1x1 out=3x3x1` | 818 | 917 | **843** | 836 | 920 | 857 | 5 | 1.02x |
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,538 | 28,619 | **28,564** | 44,453 | 44,495 | 44,461 | 5 | **1.56x** |

### batch_matmul_s8 and s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,348 | **378,296** | 733,691 | 733,753 | 733,709 | 5 | **1.94x** |
| `batch_matmul_s8_2_adj01` | `lhs=32x16 rhs=24x16 out=32x24` | 378,269 | 378,337 | **378,289** | 733,682 | 733,753 | 733,703 | 5 | **1.94x** |
| `batch_matmul_s8_3_adj10` | `lhs=16x32 rhs=16x24 out=32x24` | 378,278 | 378,319 | **378,292** | 733,681 | 733,732 | 733,698 | 5 | **1.94x** |
| `batch_matmul_s8_4_adj11` | `lhs=16x32 rhs=24x16 out=32x24` | 378,275 | 378,333 | **378,292** | 733,681 | 733,731 | 733,698 | 5 | **1.94x** |
| `batch_matmul_s16_1_adj00` | `lhs=32x16 rhs=16x24 out=32x24` | 1,211,818 | 1,212,105 | **1,211,881** | 1,688,983 | 1,689,113 | 1,689,031 | 5 | **1.39x** |
| `batch_matmul_s16_2_adj01` | `lhs=32x16 rhs=24x16 out=32x24` | 1,211,774 | 1,220,052 | **1,213,438** | 1,682,411 | 1,682,801 | 1,682,534 | 5 | **1.39x** |

### concatenation_s8 (w/x/y/z)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `concatenation_s8_w_basic` | `in=3x2x1x2` | 88 | 122 | **97** | 86 | 120 | 95 | 5 | 0.98x |
| `concatenation_s8_w_tail` | `in=5x1x1x1` | 50 | 94 | **66** | 48 | 60 | 57 | 5 | **0.86x** |
| `concatenation_s8_x_basic` | `in=2x2x1x2` | 130 | 153 | **141** | 129 | 175 | 144 | 5 | 1.02x |
| `concatenation_s8_y_basic` | `in=2x2x2x1` | 100 | 151 | **119** | 100 | 153 | 120 | 5 | 1.01x |
| `concatenation_s8_z_basic` | `in=2x2x2x2` | 141 | 198 | **163** | 141 | 168 | 157 | 5 | 0.96x |
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,593 | 40,668 | **40,615** | 40,594 | 40,675 | 40,617 | 5 | 1.00x |

### convolve_1x1_s8_fast

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1x1_s8_fast_kernel1x1` | `in=7x5x19 filt=1x1 stride=1x1 out=7x5x7` | 25,118 | 25,242 | **25,150** | 46,081 | 46,121 | 46,095 | 5 | **1.83x** |
| `convolve_1x1_s8_kernel1x1_stride_x` | `in=7x4x9 filt=1x1 stride=3x1 out=3x4x5` | 8,339 | 8,424 | **8,362** | 10,949 | 11,052 | 10,975 | 5 | **1.31x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y` | `in=7x6x23 filt=1x1 stride=2x2 out=4x3x15` | 41,719 | 41,794 | **41,735** | 66,511 | 66,563 | 66,522 | 5 | **1.59x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y_1` | `in=4x4x5 filt=1x1 stride=2x2 out=2x2x5` | 2,874 | 2,924 | **2,885** | 3,259 | 3,336 | 3,276 | 5 | **1.14x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y_2` | `in=4x4x5 filt=1x1 stride=3x3 out=2x2x5` | 2,867 | 2,936 | **2,880** | 3,259 | 3,303 | 3,267 | 5 | **1.13x** |
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 553,602 | 553,656 | **553,620** | 1,570,710 | 1,570,757 | 1,570,729 | 5 | **2.84x** |

### convolve_1_x_n_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1_x_n_s8_conv_1_x_n_1` | `in=2x1x4 filt=3x1 stride=1x1 out=2x1x3` | 1,972 | 2,061 | **1,992** | 2,582 | 2,673 | 2,609 | 5 | **1.31x** |
| `convolve_1_x_n_s8_conv_1_x_n_2` | `in=296x1x4 filt=48x1 stride=2x1 out=125x1x3` | 305,588 | 305,907 | **305,838** | 590,499 | 590,610 | 590,523 | 5 | **1.93x** |
| `convolve_1_x_n_s8_conv_1_x_n_3` | `in=296x1x4 filt=48x1 stride=2x1 out=148x1x1` | 305,947 | 305,989 | **305,969** | 542,776 | 542,813 | 542,798 | 5 | **1.77x** |
| `convolve_1_x_n_s8_conv_1_x_n_4` | `in=16x1x4 filt=3x1 stride=2x1 out=8x1x4` | 3,450 | 3,538 | **3,470** | 4,936 | 5,004 | 4,951 | 5 | **1.43x** |
| `convolve_1_x_n_s8_conv_1_x_n_5` | `in=17x1x4 filt=3x1 stride=3x1 out=6x1x1` | 1,928 | 1,986 | **1,942** | 2,583 | 2,612 | 2,592 | 5 | **1.33x** |
| `convolve_1_x_n_s8_conv_1_x_n_6_generic` | `in=4x1x1 filt=8x1 stride=4x1 out=1x1x16` | 1,670 | 1,767 | **1,691** | 2,058 | 2,146 | 2,078 | 5 | **1.23x** |
| `convolve_1_x_n_s8_conv_1_x_n_7` | `in=148x1x20 filt=32x1 stride=1x1 out=148x1x15` | 3,583,505 | 3,583,575 | **3,583,547** | 9,841,756 | 9,842,246 | 9,842,024 | 5 | **2.75x** |
| `convolve_1_x_n_s8_conv_1_x_n_8` | `in=148x1x12 filt=48x1 stride=2x1 out=74x1x10` | 1,232,870 | 1,233,151 | **1,232,926** | 3,243,062 | 3,243,114 | 3,243,075 | 5 | **2.63x** |
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 5,249,959 | 5,250,245 | **5,250,046** | 14,193,722 | 14,195,564 | 14,194,800 | 5 | **2.70x** |

### convolve_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s16_int16xint8_dilation_2` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 105,673 | 105,908 | **105,730** | 106,615 | 106,728 | 106,683 | 5 | 1.01x |
| `convolve_s16_int16xint8_dilation_3` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 53,602 | 53,659 | **53,616** | 54,005 | 54,033 | 54,013 | 5 | 1.01x |
| `convolve_s16_requantize_s64` | `in=4x4x8 filt=2x2 stride=2x1 out=2x3x8` | 9,293 | 9,419 | **9,323** | 9,669 | 9,748 | 9,687 | 5 | 1.04x |
| `convolve_s16_int16xint8xint32_3` | `in=4x4x8 filt=2x2 stride=1x1 out=4x4x8` | 20,863 | 20,934 | **20,890** | 24,072 | 24,158 | 24,111 | 5 | **1.15x** |
| `convolve_s16_int16xint8xint32_5` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 47,785 | 47,844 | **47,817** | 52,347 | 52,439 | 52,378 | 5 | **1.10x** |
| `convolve_s16_int16xint8xint32_6` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 48,431 | 48,531 | **48,454** | 53,024 | 53,058 | 53,043 | 5 | **1.09x** |
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,520 | 2,819,273 | **2,818,850** | 3,443,156 | 3,443,457 | 3,443,229 | 5 | **1.22x** |

### convolve_s4 (and 1x1_s4_fast)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s4_basic` | `in=5x8x1 filt=2x4 stride=1x1 out=4x5x1` | 7,680 | 7,805 | **7,712** | 8,955 | 9,006 | 8,973 | 5 | **1.16x** |
| `convolve_s4_stride2pad1` | `in=7x7x1 filt=3x3 stride=2x2 out=4x4x1` | 6,643 | 6,685 | **6,658** | 7,548 | 7,618 | 7,568 | 5 | **1.14x** |
| `convolve_s4_conv_2` | `in=6x3x2 filt=3x3 stride=1x1 out=6x3x4` | 12,675 | 12,777 | **12,737** | 14,620 | 14,760 | 14,661 | 5 | **1.15x** |
| `convolve_s4_conv_3` | `in=10x49x3 filt=4x10 stride=1x2 out=10x25x1` | 479,776 | 479,828 | **479,812** | 570,476 | 570,553 | 570,501 | 5 | **1.19x** |
| `convolve_1x1_s4_fast_kernel1x1` | `in=7x5x19 filt=1x1 stride=1x1 out=7x5x7` | 19,757 | 19,865 | **19,785** | 26,525 | 26,637 | 26,557 | 5 | **1.34x** |
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,281 | 946,370 | **946,311** | 1,320,178 | 1,320,280 | 1,320,200 | 5 | **1.40x** |

### convolve_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s8_basic` | `in=5x8x1 filt=2x4 stride=1x1 out=4x5x1` | 8,160 | 8,210 | **8,173** | 9,544 | 9,593 | 9,558 | 5 | **1.17x** |
| `convolve_s8_stride2pad1` | `in=7x7x1 filt=3x3 stride=2x2 out=4x4x1` | 6,754 | 6,820 | **6,778** | 7,834 | 7,895 | 7,851 | 5 | **1.16x** |
| `convolve_s8_conv_2` | `in=6x3x2 filt=3x3 stride=1x1 out=6x3x4` | 11,139 | 11,237 | **11,163** | 15,465 | 15,538 | 15,485 | 5 | **1.39x** |
| `convolve_s8_conv_3` | `in=10x49x3 filt=4x10 stride=1x2 out=10x25x1` | 434,500 | 434,605 | **434,525** | 683,980 | 684,049 | 683,997 | 5 | **1.57x** |
| `grouped_convolve_s8_1` | `in=5x5x2 filt=2x2 stride=1x1 out=4x4x6` | 22,790 | 22,835 | **22,804** | 26,894 | 26,948 | 26,908 | 5 | **1.18x** |
| `grouped_convolve_s8_2` | `in=7x3x4 filt=1x2 stride=1x1 out=7x2x2` | 6,450 | 6,493 | **6,460** | 7,666 | 7,706 | 7,674 | 5 | **1.19x** |
| `grouped_convolve_s8_3` | `in=3x2x2 filt=3x2 stride=2x2 out=2x1x4` | 3,583 | 3,668 | **3,602** | 4,025 | 4,094 | 4,046 | 5 | **1.12x** |
| `grouped_convolve_s8_4` | `in=9x9x3 filt=2x2 stride=1x1 out=9x9x6` | 72,413 | 72,490 | **72,435** | 86,332 | 86,422 | 86,354 | 5 | **1.19x** |
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,036 | 645,243 | **645,131** | 1,278,213 | 1,278,261 | 1,278,224 | 5 | **1.98x** |

### depthwise_conv_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s16_dw_int16xint8` | `in=9x5x4 filt=3x4 stride=3x2 out=3x3x8` | 17,398 | 17,481 | **17,424** | 24,578 | 24,661 | 24,600 | 5 | **1.41x** |
| `depthwise_conv_s16_dw_int16xint8_dilation` | `in=9x5x4 filt=4x4 stride=1x1 out=9x5x8` | 100,036 | 101,647 | **100,880** | 106,619 | 106,687 | 106,633 | 5 | **1.06x** |
| `depthwise_conv_s16_dw_int16xint8_mult4` | `in=4x5x2 filt=3x4 stride=3x2 out=1x1x8` | 2,031 | 2,105 | **2,050** | 3,409 | 3,488 | 3,426 | 5 | **1.67x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast` | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 10,411 | 10,538 | **10,440** | 17,155 | 17,237 | 17,176 | 5 | **1.65x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_spill` | `in=4x4x5 filt=3x3 stride=2x1 out=2x4x5` | 29,039 | 29,133 | **29,064** | 35,433 | 35,469 | 35,440 | 5 | **1.22x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_stride` | `in=4x4x8 filt=2x2 stride=2x2 out=2x2x8` | 9,397 | 9,465 | **9,412** | 15,338 | 15,403 | 15,351 | 5 | **1.63x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_null_bias` | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 9,853 | 9,927 | **9,869** | 17,012 | 17,087 | 17,030 | 5 | **1.73x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_multiple_batches_uneven_buffers` | `in=5x5x8 filt=3x3 stride=1x1 out=3x3x8` | 49,270 | 49,322 | **49,281** | 75,564 | 75,627 | 75,580 | 5 | **1.53x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_test_bias` | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 10,410 | 10,475 | **10,423** | 17,155 | 17,191 | 17,162 | 5 | **1.65x** |
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,476,791 | 1,477,492 | **1,477,172** | 2,479,178 | 2,479,210 | 2,479,189 | 5 | **1.68x** |

### depthwise_conv_s4 (and _opt)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s4_generic` | `in=16x16x2 filt=8x8 stride=2x2 out=5x5x8` | 117,140 | 117,229 | **117,162** | 117,862 | 118,030 | 117,907 | 5 | 1.01x |
| `depthwise_conv_s4_generic_2` | `in=9x9x3 filt=6x5 stride=2x1 out=5x9x9` | 188,226 | 188,333 | **188,263** | 199,403 | 199,463 | 199,420 | 5 | **1.06x** |
| `depthwise_conv_s4_opt_1` | `in=1x23x22 filt=1x3 stride=1x1 out=1x21x22` | 33,363 | 33,523 | **33,402** | 37,556 | 37,651 | 37,579 | 5 | **1.13x** |
| `depthwise_conv_s4_opt_2` | `in=6x6x19 filt=5x5 stride=1x1 out=2x2x19` | 20,967 | 21,117 | **21,003** | 28,714 | 28,804 | 28,740 | 5 | **1.37x** |
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,713 | 759,832 | **759,764** | 1,116,533 | 1,116,768 | 1,116,624 | 5 | **1.47x** |

### depthwise_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s8_depthwise_2` | `in=6x5x3 filt=3x4 stride=2x2 ch_mult=3 out=3x3x9` | 23,266 | 23,379 | **23,299** | 24,016 | 24,106 | 24,043 | 5 | 1.03x |
| `depthwise_conv_s8_mult_batches` | `in=3x5x3 batch=2 filt=2x4 out=2x3x3` | 9,332 | 9,421 | **9,356** | 9,537 | 9,626 | 9,560 | 5 | 1.02x |
| `depthwise_conv_s8_dilation` | `in=7x7x1 filt=3x3 dilation=2x2 out=7x7x1` | 14,957 | 15,017 | **14,974** | 15,615 | 15,667 | 15,628 | 5 | 1.04x |
| `depthwise_conv_s8_kernel_3x3` | `in=4x5x5 filt=3x3 pad=1 stride=1 out=2x3x5` | 2,679 | 2,837 | **2,719** | 3,331 | 3,477 | 3,372 | 5 | **1.24x** |
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,922 | 446,205 | **445,980** | 695,193 | 695,302 | 695,216 | 5 | **1.56x** |
| `depthwise_conv_s8_eq_in_out_ch` | `in=7x5x250 filt=2x2 out=7x5x250` | 694,907 | 695,008 | **694,937** | 1,726,536 | 1,726,633 | 1,726,573 | 5 | **2.48x** |
| `depthwise_conv_s8_null_bias_1` | `in=4x5x2 filt=2x2 ch_mult=8 out=4x5x16` | 17,881 | 17,995 | **17,912** | 20,928 | 21,060 | 20,961 | 5 | **1.17x** |

### elementwise_add_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s16_add_s16` | `size=128` | 6,796 | 6,942 | **6,831** | 8,834 | 8,904 | 8,850 | 5 | **1.30x** |
| `elementwise_add_s16_add_s16_spill` | `size=105` | 5,593 | 5,672 | **5,628** | 7,286 | 7,352 | 7,308 | 5 | **1.30x** |
| `elementwise_add_s16_typical` | `size=8000` | 457,015 | 457,231 | **457,129** | 601,427 | 601,580 | 601,513 | 5 | **1.32x** |

### elementwise_add_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s8_add` | `size=128` | 7,363 | 7,434 | **7,379** | 8,934 | 8,995 | 8,947 | 5 | **1.21x** |
| `elementwise_add_s8_typical` | `size=8000` | 452,131 | 452,197 | **452,145** | 552,110 | 552,178 | 552,125 | 5 | **1.22x** |

### elementwise_mul_s16 (and variants)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s16_mul_s16` | `size=160` | 3,424 | 3,494 | **3,440** | 4,949 | 5,019 | 4,965 | 5 | **1.44x** |
| `elementwise_mul_s16_mul_s16_spill` | `size=245` | 5,212 | 5,254 | **5,228** | 7,545 | 7,578 | 7,560 | 5 | **1.45x** |
| `elementwise_mul_acc_s16_mul_acc_s16` | `size=8` | 254 | 302 | **270** | 332 | 410 | 355 | 5 | **1.31x** |
| `elementwise_mul_acc_s16_mul_acc_s16_spill` | `size=9` | 280 | 323 | **295** | 368 | 416 | 385 | 5 | **1.31x** |
| `elementwise_mul_s16_s8_basic` | `size=5` | 213 | 250 | **222** | 208 | 257 | 223 | 5 | 1.00x |
| `elementwise_mul_s16_batch_offset_strided` | `size=4 batches=2` | 283 | 359 | **303** | 364 | 405 | 375 | 5 | **1.24x** |
| `elementwise_mul_s16_typical` | `size=8000` | 216,050 | 216,075 | **216,061** | 291,927 | 292,061 | 292,009 | 5 | **1.35x** |

### elementwise_mul_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s8_mul` | `size=160` | 3,928 | 3,968 | **3,937** | 4,854 | 4,894 | 4,863 | 5 | **1.24x** |
| `elementwise_mul_s8_typical` | `size=8000` | 192,088 | 192,163 | **192,104** | 240,124 | 240,154 | 240,131 | 5 | **1.25x** |

### fully_connected_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s16_fully_connected_int16` | `in=63 out=11` | 6,386 | 6,501 | **6,418** | 16,499 | 16,617 | 16,533 | 5 | **2.58x** |
| `fully_connected_s16_fully_connected_int16_big` | `in=700 out=11` | 99,568 | 99,615 | **99,581** | 255,955 | 256,037 | 255,975 | 5 | **2.57x** |
| `fully_connected_s16_fc_int16_slow` | `in=560 out=11` | 68,489 | 68,532 | **68,497** | 205,084 | 205,161 | 205,102 | 5 | **2.99x** |
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,653 | **56,556** | 183,342 | 183,536 | 183,385 | 5 | **3.24x** |

### fully_connected_s4

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s4_int4_1` | `in=82 out=21` | 6,714 | 6,766 | **6,734** | 8,066 | 8,129 | 8,089 | 5 | **1.20x** |
| `fully_connected_s4_int4_2` | `in=84 out=23` | 7,499 | 7,562 | **7,520** | 9,272 | 9,318 | 9,282 | 5 | **1.23x** |
| `fully_connected_s4_int4_3` | `in=86 out=25` | 8,264 | 8,324 | **8,278** | 9,941 | 9,972 | 9,948 | 5 | **1.20x** |
| `fully_connected_s4_int4_4` | `in=85 out=19` | 6,434 | 6,556 | **6,466** | 7,782 | 7,880 | 7,810 | 5 | **1.21x** |
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,673 | **55,641** | 68,264 | 68,322 | 68,285 | 5 | **1.23x** |

### fully_connected_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s8` | `in=20 out=6` | 1,424 | 1,485 | **1,444** | 2,133 | 2,262 | 2,171 | 5 | **1.50x** |
| `fully_connected_s8_w_zp` | `in=20 out=6` | 1,518 | 1,570 | **1,541** | 2,508 | 2,605 | 2,539 | 5 | **1.65x** |
| `fully_connected_s8_out_activation` | `in=10 out=4` | 378 | 434 | **395** | 457 | 536 | 481 | 5 | **1.22x** |
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,557 | **24,506** | 57,381 | 57,477 | 57,401 | 5 | **2.34x** |

### lstm_unidirectional_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s16_lstm_1_s16` | `in=22 hidden=11 steps=10 batch=1` | 141,799 | 141,877 | **141,833** | 232,871 | 232,938 | 232,888 | 5 | **1.64x** |
| `lstm_unidirectional_s16_lstm_2_s16` | `in=6 hidden=7 steps=9 batch=1` | 70,335 | 70,458 | **70,371** | 82,872 | 82,975 | 82,895 | 5 | **1.18x** |
| `lstm_unidirectional_s16_lstm_one_time_step_s16` | `in=22 hidden=3 steps=1 batch=3` | 8,718 | 8,858 | **8,754** | 14,044 | 14,192 | 14,088 | 5 | **1.61x** |
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 465,385 | 465,551 | **465,437** | 1,063,359 | 1,063,649 | 1,063,422 | 5 | **2.28x** |

### lstm_unidirectional_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s8_lstm_1` | `in=22 hidden=11 steps=10 batch=1` | 89,479 | 89,528 | **89,493** | 121,295 | 121,345 | 121,309 | 5 | **1.36x** |
| `lstm_unidirectional_s8_lstm_2` | `in=6 hidden=7 steps=9 batch=1` | 50,706 | 50,822 | **50,744** | 57,072 | 57,152 | 57,101 | 5 | **1.13x** |
| `lstm_unidirectional_s8_lstm_one_time_step` | `in=22 hidden=3 steps=1 batch=3` | 5,645 | 5,727 | **5,666** | 7,192 | 7,306 | 7,220 | 5 | **1.27x** |
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 232,543 | 232,602 | **232,557** | 418,756 | 418,798 | 418,767 | 5 | **1.80x** |

### maximum_s8 and minimum_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `maximum_scalar_1` | `out=152` | 607 | 703 | **638** | 1,276 | 1,414 | 1,323 | 5 | **2.07x** |
| `maximum_scalar_2` | `out=152` | 610 | 664 | **634** | 1,443 | 1,590 | 1,482 | 5 | **2.34x** |
| `maximum_no_broadcast` | `out=216` | 926 | 986 | **948** | 2,003 | 2,109 | 2,038 | 5 | **2.15x** |
| `maximum_broadcast_batch` | `out=252` | 1,253 | 1,362 | **1,287** | 2,432 | 2,547 | 2,463 | 5 | **1.91x** |
| `maximum_broadcast_height` | `out=272` | 1,602 | 1,697 | **1,623** | 2,823 | 2,920 | 2,843 | 5 | **1.75x** |
| `maximum_broadcast_width` | `out=152` | 1,143 | 1,222 | **1,165** | 1,687 | 1,804 | 1,717 | 5 | **1.47x** |
| `maximum_broadcast_ch` | `out=384` | 2,009 | 2,092 | **2,030** | 4,077 | 4,446 | 4,162 | 5 | **2.05x** |
| `minimum_scalar_1` | `out=152` | 614 | 663 | **641** | 1,401 | 1,497 | 1,428 | 5 | **2.23x** |
| `minimum_scalar_2` | `out=152` | 607 | 653 | **617** | 1,439 | 1,555 | 1,468 | 5 | **2.38x** |
| `minimum_no_broadcast` | `out=216` | 926 | 988 | **942** | 2,003 | 2,050 | 2,014 | 5 | **2.14x** |
| `minimum_broadcast_batch` | `out=252` | 1,253 | 1,324 | **1,271** | 2,424 | 2,501 | 2,444 | 5 | **1.92x** |
| `minimum_broadcast_height` | `out=272` | 1,602 | 1,647 | **1,611** | 2,820 | 2,926 | 2,844 | 5 | **1.77x** |
| `minimum_broadcast_width` | `out=152` | 1,143 | 1,194 | **1,154** | 1,687 | 1,745 | 1,709 | 5 | **1.48x** |
| `minimum_broadcast_ch` | `out=384` | 2,008 | 2,050 | **2,017** | 4,238 | 4,518 | 4,296 | 5 | **2.13x** |
| `maximum_typical` | `out=8000` | 32,063 | 32,138 | **32,082** | 72,273 | 72,324 | 72,286 | 5 | **2.25x** |
| `minimum_typical` | `out=8000` | 32,063 | 32,106 | **32,076** | 72,275 | 72,321 | 72,286 | 5 | **2.25x** |

### max_pool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s16_maxpool_int16` | `in=4x3x2 filt=2x2 stride=2x2 out=2x1x2` | 1,361 | 1,405 | **1,375** | 1,825 | 1,929 | 1,852 | 5 | **1.35x** |
| `max_pool_s16_maxpool_int16_1` | `in=5x1x2 filt=3x3 stride=2x1 out=3x1x2` | 1,009 | 1,062 | **1,023** | 1,305 | 1,415 | 1,334 | 5 | **1.30x** |
| `max_pool_s16_maxpool_int16_2` | `in=7x7x3 filt=3x3 stride=1x1 out=5x5x3` | 10,280 | 10,383 | **10,323** | 14,448 | 14,792 | 14,536 | 5 | **1.41x** |
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 354,755 | 355,457 | **354,916** | 532,749 | 534,161 | 533,055 | 5 | **1.50x** |

### max_pool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s8_maxpooling` | `in=22x12x8 filt=6x5 stride=9x5 out=3x3x8` | 38,481 | 38,900 | **38,575** | 47,483 | 47,956 | 47,586 | 5 | **1.23x** |
| `max_pool_s8_maxpooling_1` | `in=9x5x3 filt=9x5 stride=1x2 out=1x1x3` | 1,235 | 1,348 | **1,261** | 1,259 | 1,373 | 1,284 | 5 | 1.02x |
| `max_pool_s8_maxpooling_2` | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 3,349 | 3,554 | **3,397** | 4,015 | 4,232 | 4,071 | 5 | **1.20x** |
| `max_pool_s8_maxpooling_3` | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 607 | 683 | **628** | 669 | 749 | 691 | 5 | **1.10x** |
| `max_pool_s8_maxpooling_4` | `in=1x20x2 filt=1x3 stride=1x3 out=1x7x2` | 1,348 | 1,453 | **1,378** | 1,459 | 1,544 | 1,488 | 5 | **1.08x** |
| `max_pool_s8_maxpooling_5` | `in=3x3x20 filt=1x1 stride=1x1 out=3x3x20` | 3,236 | 3,305 | **3,255** | 4,136 | 4,203 | 4,155 | 5 | **1.28x** |
| `max_pool_s8_maxpooling_6` | `in=1x5x17 filt=3x4 stride=1x3 out=1x2x17` | 1,553 | 1,708 | **1,595** | 1,902 | 2,099 | 1,954 | 5 | **1.23x** |
| `max_pool_s8_maxpooling_7` | `in=4x2x1 filt=2x2 stride=2x2 out=2x1x1` | 412 | 483 | **438** | 424 | 542 | 463 | 5 | **1.06x** |
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 308,342 | 308,981 | **308,475** | 379,196 | 379,716 | 379,306 | 5 | **1.23x** |

### nn_activation_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_activation_s16_sigmoid_l0` | `size=9` | 282 | 370 | **306** | 281 | 367 | 305 | 5 | 1.00x |
| `nn_activation_s16_sigmoid_l1` | `size=7` | 207 | 269 | **228** | 206 | 236 | 220 | 5 | 0.96x |
| `nn_activation_s16_tanh_l0` | `size=9` | 272 | 304 | **289** | 271 | 327 | 294 | 5 | 1.02x |
| `nn_activation_s16_tanh_lm1` | `size=7` | 228 | 254 | **235** | 228 | 256 | 235 | 5 | 1.00x |
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,125 | **216,082** | 216,038 | 216,128 | 216,083 | 5 | 1.00x |
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,199 | **152,113** | 152,038 | 152,199 | 152,113 | 5 | 1.00x |

### pad_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pad_s8_1` | `in=2x2x2` | 564 | 601 | **573** | 564 | 605 | 574 | 5 | 1.00x |
| `pad_s8_2` | `in=2x2x2` | 435 | 507 | **455** | 435 | 474 | 449 | 5 | 0.99x |
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 53,015 | 53,062 | **53,026** | 53,012 | 53,059 | 53,025 | 5 | 1.00x |

### relu_q7, relu_q15, relu6_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu_q7_basic` | `size=8` | 51 | 57 | **54** | 63 | 73 | 67 | 5 | **1.24x** |
| `relu_q7_tail` | `size=5` | 38 | 54 | **43** | 36 | 67 | 46 | 5 | **1.07x** |
| `relu_q15_basic` | `size=8` | 83 | 98 | **88** | 64 | 70 | 66 | 5 | **0.75x** |
| `relu_q15_tail` | `size=3` | 36 | 39 | **36** | 26 | 42 | 37 | 5 | 1.03x |
| `relu6_s8_basic` | `size=10` | 66 | 73 | **70** | 90 | 101 | 95 | 5 | **1.36x** |
| `relu6_s8_tail` | `size=5` | 45 | 48 | **46** | 50 | 62 | 59 | 5 | **1.28x** |
| `relu_q7_typical` | `size=8000` | 28,023 | 28,091 | **28,038** | 48,013 | 48,037 | 48,018 | 5 | **1.71x** |
| `relu6_s8_typical` | `size=8000` | 28,025 | 28,032 | **28,028** | 64,017 | 64,025 | 64,019 | 5 | **2.28x** |

### reverse_transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reverse_transpose_conv_s8_reverse_transpose_conv_1` | `in=3x5x32 filt=2x2 stride=1x1 out=3x5x2` | 18,601 | 18,835 | **18,676** | 37,464 | 37,653 | 37,507 | 5 | **2.01x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_2` | `in=2x1x17 filt=1x1 stride=2x2 out=4x2x5` | 5,032 | 5,169 | **5,065** | 7,266 | 7,356 | 7,299 | 5 | **1.44x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_3` | `in=2x2x17 filt=2x2 stride=1x2 out=2x4x17` | 24,560 | 24,687 | **24,591** | 45,012 | 45,139 | 45,038 | 5 | **1.83x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_4` | `in=2x2x1 filt=3x3 stride=2x1 out=5x4x1` | 4,510 | 4,594 | **4,537** | 5,115 | 5,243 | 5,147 | 5 | **1.13x** |
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,617 | 958,651 | **958,632** | 2,704,377 | 2,704,443 | 2,704,395 | 5 | **2.82x** |

### softmax_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s16` | `rows=3 cols=10` | 1,779 | 1,908 | **1,814** | 2,000 | 2,137 | 2,038 | 5 | **1.12x** |
| `softmax_s8_s16` | `rows=2 cols=12` | 11,536 | 11,775 | **11,591** | 13,150 | 13,404 | 13,209 | 5 | **1.14x** |
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,173 | **52,142** | 59,132 | 59,203 | 59,153 | 5 | **1.13x** |
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,275 | 441,333 | **441,310** | 511,625 | 511,708 | 511,647 | 5 | **1.16x** |

### softmax_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s8` | `rows=2 cols=5` | 4,999 | 5,182 | **5,041** | 5,603 | 5,847 | 5,659 | 5 | **1.12x** |
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,959 | 459,064 | **458,987** | 529,385 | 529,524 | 529,418 | 5 | **1.15x** |

### svdf_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_s8_svdf_int8` | `in=20 feat=12 time=2 rank=1` | 4,070 | 4,272 | **4,122** | 4,603 | 4,764 | 4,648 | 5 | **1.13x** |
| `svdf_s8_svdf_int8_2` | `in=40 feat=26 time=3 rank=2` | 24,967 | 25,165 | **25,010** | 38,340 | 38,547 | 38,386 | 5 | **1.53x** |
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,813 | 70,940 | **70,838** | 112,869 | 112,984 | 112,903 | 5 | **1.59x** |

### svdf_state_s16_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_state_s16_s8_svdf` | `in=3 feat=24 time=8 rank=8` | 17,582 | 17,900 | **17,660** | 18,028 | 18,308 | 18,088 | 5 | 1.02x |
| `svdf_state_s16_s8_svdf_1` | `in=7 feat=5 time=2 rank=1` | 5,591 | 5,850 | **5,652** | 5,197 | 5,467 | 5,260 | 5 | **0.93x** |
| `svdf_state_s16_s8_svdf_2` | `in=7 feat=10 time=2 rank=2` | 8,198 | 8,411 | **8,246** | 8,011 | 8,184 | 8,049 | 5 | 0.98x |
| `svdf_state_s16_s8_svdf_3` | `in=20 feat=12 time=2 rank=1` | 4,941 | 5,186 | **4,998** | 4,750 | 4,928 | 4,795 | 5 | 0.96x |
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,324 | 75,481 | **75,358** | 117,667 | 117,826 | 117,703 | 5 | **1.56x** |

### transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_conv_s8_transpose_conv_1` | `in=9x9x9 filt=6x6 stride=2x2 out=18x18x3` | 557,694 | 557,829 | **557,729** | 856,133 | 856,217 | 856,153 | 5 | **1.54x** |
| `transpose_conv_s8_transpose_conv_2` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,388 | 285,522 | **285,424** | 411,535 | 411,612 | 411,567 | 5 | **1.44x** |
| `transpose_conv_s8_transpose_conv_3` | `in=1x7x7 filt=5x1 stride=2x5 out=2x35x5` | 131,774 | 131,809 | **131,789** | 147,305 | 147,379 | 147,336 | 5 | **1.12x** |
| `transpose_conv_s8_transpose_conv_4` | `in=1x7x32 filt=3x3 stride=3x1 out=3x9x5` | 101,218 | 101,341 | **101,254** | 224,731 | 224,810 | 224,748 | 5 | **2.22x** |
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,395 | 285,480 | **285,413** | 411,488 | 411,581 | 411,511 | 5 | **1.44x** |

### transpose_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `default` | `size=792 ndim=4` | 3,787 | 3,846 | **3,809** | 3,787 | 3,868 | 3,807 | 5 | 1.00x |
| `wchn` | `size=756 ndim=4` | 3,643 | 3,725 | **3,659** | 3,643 | 3,666 | 3,648 | 5 | 1.00x |
| `nchw` | `size=2052 ndim=4` | 9,787 | 9,802 | **9,790** | 9,787 | 9,831 | 9,796 | 5 | 1.00x |
| `chwn` | `size=4080 ndim=4` | 19,069 | 19,115 | **19,078** | 19,069 | 19,117 | 19,079 | 5 | 1.00x |
| `matrix` | `size=100 ndim=2` | 492 | 559 | **523** | 492 | 536 | 518 | 5 | 0.99x |
| `ncwh` | `size=540 ndim=4` | 3,133 | 3,157 | **3,138** | 3,133 | 3,179 | 3,142 | 5 | 1.00x |
| `nwhc` | `size=3648 ndim=4` | 19,160 | 19,206 | **19,172** | 19,160 | 19,174 | 19,166 | 5 | 1.00x |
| `3dim` | `size=400 ndim=3` | 1,957 | 2,010 | **1,975** | 1,957 | 2,008 | 1,974 | 5 | 1.00x |
| `3dim2` | `size=400 ndim=3` | 1,956 | 1,999 | **1,965** | 1,956 | 1,998 | 1,965 | 5 | 1.00x |
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,458 | **33,422** | 33,410 | 33,458 | 33,422 | 5 | 1.00x |

---

## 四、统计

- 单算子 case 总数：**198**
- 加速档（>1.0x）：**178**
- 未加速档（≤1.0x）：**20**
- 加速档平均加速比：**1.46x**
- 最大加速：`fully_connected_s16_typical` **3.24x**
- 倒退最严重：`relu_q15_basic` **0.75x**
- 整网（`ds_cnn_s_s8_inference`）：**2.20x**
