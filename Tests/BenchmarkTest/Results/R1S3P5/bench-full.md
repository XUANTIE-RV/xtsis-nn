# CMSIS-NN Benchmark — R1S3P5 FPGA 全量测试数据


## 一、测试环境

| 项目 | 值 |
|---|---|
| 平台 | R1S3P5 XuanTie FPGA (smartl bitstream) |
| CPU | E907 RISC-V (FPGA), 2.526 MHz |
| DSP 扩展 | P extension (zpn0p9) |
| 编译器 | Xuantie-900-gcc V3.4.0 (GCC 14.3.0) |
| 优化级别 | -Ofast |
| 迭代次数 | 5 (1 warmup + 5 measured) |
| 计时方式 | rdcycle 指令 (cycle-accurate) |
| 非对齐访问 | 软件 trap handler 模拟（startup.S） |

---

## 二、整网推理（DS-CNN-S）

| Case | Shape / 网络 | Min | Max | Avg | Iter | 延迟 @2.526 MHz | 模式 |
|---|---|---:|---:|---:|---:|---:|---|
| `ds_cnn_s_s8_inference` | DS-CNN-S int8 (KWS, 13 层级联) | 4,685,998 | 4,686,350 | **4,686,088** | 5 | **1,854.9 ms** | DSP 启用 |
| `ds_cnn_s_s8_inference` | DS-CNN-S int8 (KWS, 13 层级联) | 10,434,807 | 10,435,083 | 10,434,875 | 5 | 4,130.5 ms | DSP 关闭 |

**整网加速比（No-DSP avg / DSP avg）：2.23x**

---

## 三、单算子全量数据

每个算子一节。每个 case 单独占一行，DSP 与 No-DSP 数据并排展示。

### avgpool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s16_avgpooling_int16` | `in=6x4x17 filt=2x3 stride=2x1 out=3x4x17` | 31,469 | 31,570 | **31,498** | 15,956 | 16,022 | 15,974 | 5 | 0.51x |
| `avgpool_s16_avgpooling_int16_1` | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 1,889 | 1,984 | **1,918** | 2,042 | 2,091 | 2,055 | 5 | **1.07x** |
| `avgpool_s16_avgpooling_int16_2` | `in=9x1x20 filt=1x1 stride=2x1 out=5x1x20` | 2,724 | 2,967 | **2,778** | 4,695 | 4,736 | 4,709 | 5 | **1.70x** |
| `avgpool_s16_avgpooling_int16_3` | `in=22x12x8 filt=6x5 stride=9x5 out=3x3x8` | 13,654 | 14,304 | **13,874** | 26,370 | 26,523 | 26,421 | 5 | **1.90x** |
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,783 | 23,901 | **23,813** | 46,224 | 46,237 | 46,231 | 5 | **1.94x** |

### avgpool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s8_avgpooling` | `in=22x12x20 filt=6x5 stride=9x5 out=3x3x20` | 18,422 | 18,477 | **18,444** | 28,159 | 28,221 | 28,179 | 5 | **1.53x** |
| `avgpool_s8_avgpooling_1` | `in=9x5x3 filt=9x5 stride=1x2 out=1x1x3` | 607 | 651 | **623** | 600 | 663 | 621 | 5 | 1.00x |
| `avgpool_s8_avgpooling_2` | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 6,016 | 6,038 | **6,026** | 3,026 | 3,101 | 3,042 | 5 | 0.50x |
| `avgpool_s8_avgpooling_3` | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 492 | 554 | **512** | 512 | 571 | 533 | 5 | 1.04x |
| `avgpool_s8_avgpooling_4` | `in=1x20x2 filt=1x3 stride=1x3 out=1x7x2` | 2,828 | 2,875 | **2,842** | 2,952 | 3,002 | 2,966 | 5 | 1.04x |
| `avgpool_s8_avgpooling_5` | `in=3x3x1 filt=1x3 stride=1x1 out=3x3x1` | 818 | 908 | **840** | 835 | 907 | 855 | 5 | 1.02x |
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,557 | 28,615 | **28,577** | 44,453 | 44,470 | 44,460 | 5 | **1.56x** |

### batch_matmul_s8 and s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,328 | **378,294** | 726,779 | 726,827 | 726,795 | 5 | **1.92x** |
| `batch_matmul_s8_2_adj01` | `lhs=32x16 rhs=24x16 out=32x24` | 378,269 | 378,318 | **378,287** | 726,770 | 726,817 | 726,788 | 5 | **1.92x** |
| `batch_matmul_s8_3_adj10` | `lhs=16x32 rhs=16x24 out=32x24` | 378,278 | 378,303 | **378,289** | 726,769 | 726,799 | 726,783 | 5 | **1.92x** |
| `batch_matmul_s8_4_adj11` | `lhs=16x32 rhs=24x16 out=32x24` | 378,275 | 378,307 | **378,287** | 726,769 | 726,803 | 726,784 | 5 | **1.92x** |
| `batch_matmul_s16_1_adj00` | `lhs=32x16 rhs=16x24 out=32x24` | 1,213,208 | 1,214,139 | **1,213,404** | 1,650,951 | 1,651,169 | 1,651,008 | 5 | **1.36x** |
| `batch_matmul_s16_2_adj01` | `lhs=32x16 rhs=24x16 out=32x24` | 1,210,011 | 1,211,058 | **1,210,227** | 1,645,078 | 1,645,485 | 1,645,282 | 5 | **1.36x** |

### concatenation_s8 (w/x/y/z)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `concatenation_s8_w_basic` | `in=3x2x1x2` | 85 | 98 | **90** | 83 | 93 | 87 | 5 | 0.97x |
| `concatenation_s8_w_tail` | `in=5x1x1x1` | 50 | 66 | **60** | 48 | 71 | 59 | 5 | 0.98x |
| `concatenation_s8_x_basic` | `in=2x2x1x2` | 126 | 154 | **138** | 125 | 145 | 135 | 5 | 0.98x |
| `concatenation_s8_y_basic` | `in=2x2x2x1` | 100 | 125 | **113** | 100 | 120 | 112 | 5 | 0.99x |
| `concatenation_s8_z_basic` | `in=2x2x2x2` | 141 | 181 | **161** | 141 | 189 | 162 | 5 | 1.01x |
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,263 | 40,294 | **40,277** | 40,263 | 40,284 | 40,275 | 5 | 1.00x |

### convolve_1x1_s8_fast

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1x1_s8_fast_kernel1x1` | `in=7x5x19 filt=1x1 stride=1x1 out=7x5x7` | 227,584 | 228,235 | **227,946** | 46,081 | 46,100 | 46,091 | 5 | 0.20x |
| `convolve_1x1_s8_kernel1x1_stride_x` | `in=7x4x9 filt=1x1 stride=3x1 out=3x4x5` | 33,408 | 33,476 | **33,432** | 10,834 | 10,891 | 10,852 | 5 | 0.32x |
| `convolve_1x1_s8_kernel1x1_stride_x_y` | `in=7x6x23 filt=1x1 stride=2x2 out=4x3x15` | 265,997 | 266,058 | **266,019** | 66,511 | 66,545 | 66,519 | 5 | 0.25x |
| `convolve_1x1_s8_kernel1x1_stride_x_y_1` | `in=4x4x5 filt=1x1 stride=2x2 out=2x2x5` | 5,770 | 5,829 | **5,784** | 3,259 | 3,296 | 3,268 | 5 | 0.57x |
| `convolve_1x1_s8_kernel1x1_stride_x_y_2` | `in=4x4x5 filt=1x1 stride=3x3 out=2x2x5` | 5,767 | 5,793 | **5,773** | 3,259 | 3,277 | 3,262 | 5 | 0.57x |
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 547,650 | 547,688 | **547,665** | 1,570,710 | 1,570,738 | 1,570,724 | 5 | **2.87x** |

### convolve_1_x_n_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1_x_n_s8_conv_1_x_n_1` | `in=2x1x4 filt=3x1 stride=1x1 out=2x1x3` | 1,973 | 1,997 | **1,982** | 2,572 | 2,604 | 2,584 | 5 | **1.30x** |
| `convolve_1_x_n_s8_conv_1_x_n_2` | `in=296x1x4 filt=48x1 stride=2x1 out=125x1x3` | 305,571 | 305,911 | **305,836** | 590,500 | 590,584 | 590,520 | 5 | **1.93x** |
| `convolve_1_x_n_s8_conv_1_x_n_3` | `in=296x1x4 filt=48x1 stride=2x1 out=148x1x1` | 305,951 | 305,989 | **305,969** | 542,775 | 542,859 | 542,810 | 5 | **1.77x** |
| `convolve_1_x_n_s8_conv_1_x_n_4` | `in=16x1x4 filt=3x1 stride=2x1 out=8x1x4` | 3,429 | 3,468 | **3,439** | 4,916 | 4,940 | 4,921 | 5 | **1.43x** |
| `convolve_1_x_n_s8_conv_1_x_n_5` | `in=17x1x4 filt=3x1 stride=3x1 out=6x1x1` | 1,913 | 1,945 | **1,920** | 2,540 | 2,559 | 2,548 | 5 | **1.33x** |
| `convolve_1_x_n_s8_conv_1_x_n_6_generic` | `in=4x1x1 filt=8x1 stride=4x1 out=1x1x16` | 1,660 | 1,728 | **1,674** | 2,057 | 2,128 | 2,073 | 5 | **1.24x** |
| `convolve_1_x_n_s8_conv_1_x_n_7` | `in=148x1x20 filt=32x1 stride=1x1 out=148x1x15` | 3,526,350 | 3,526,382 | **3,526,360** | 9,748,139 | 9,748,642 | 9,748,282 | 5 | **2.76x** |
| `convolve_1_x_n_s8_conv_1_x_n_8` | `in=148x1x12 filt=48x1 stride=2x1 out=74x1x10` | 1,232,193 | 1,232,249 | **1,232,211** | 3,243,222 | 3,243,330 | 3,243,268 | 5 | **2.63x** |
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 4,529,994 | 4,530,127 | **4,530,061** | 13,412,243 | 13,415,928 | 13,413,720 | 5 | **2.96x** |

### convolve_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s16_int16xint8_dilation_2` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 105,302 | 105,382 | **105,344** | 106,327 | 106,433 | 106,362 | 5 | 1.01x |
| `convolve_s16_int16xint8_dilation_3` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 53,335 | 53,390 | **53,374** | 53,856 | 53,904 | 53,871 | 5 | 1.01x |
| `convolve_s16_requantize_s64` | `in=4x4x8 filt=2x2 stride=2x1 out=2x3x8` | 9,221 | 9,278 | **9,240** | 9,606 | 9,642 | 9,617 | 5 | 1.04x |
| `convolve_s16_int16xint8xint32_3` | `in=4x4x8 filt=2x2 stride=1x1 out=4x4x8` | 20,720 | 20,741 | **20,732** | 24,008 | 24,038 | 24,026 | 5 | **1.16x** |
| `convolve_s16_int16xint8xint32_5` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 47,723 | 47,779 | **47,741** | 52,125 | 52,177 | 52,156 | 5 | **1.09x** |
| `convolve_s16_int16xint8xint32_6` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 48,361 | 48,424 | **48,393** | 52,788 | 52,792 | 52,788 | 5 | **1.09x** |
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,714 | 2,819,217 | **2,818,938** | 3,443,142 | 3,443,252 | 3,443,193 | 5 | **1.22x** |

### convolve_s4 (and 1x1_s4_fast)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s4_basic` | `in=5x8x1 filt=2x4 stride=1x1 out=4x5x1` | 7,680 | 7,731 | **7,700** | 8,955 | 8,984 | 8,970 | 5 | **1.16x** |
| `convolve_s4_stride2pad1` | `in=7x7x1 filt=3x3 stride=2x2 out=4x4x1` | 8,627 | 8,663 | **8,642** | 7,500 | 7,525 | 7,513 | 5 | 0.87x |
| `convolve_s4_conv_2` | `in=6x3x2 filt=3x3 stride=1x1 out=6x3x4` | 29,823 | 29,880 | **29,866** | 14,535 | 14,634 | 14,586 | 5 | 0.49x |
| `convolve_s4_conv_3` | `in=10x49x3 filt=4x10 stride=1x2 out=10x25x1` | 476,432 | 477,548 | **476,797** | 570,648 | 571,937 | 571,386 | 5 | **1.20x** |
| `convolve_1x1_s4_fast_kernel1x1` | `in=7x5x19 filt=1x1 stride=1x1 out=7x5x7` | 114,705 | 114,744 | **114,716** | 26,505 | 26,622 | 26,533 | 5 | 0.23x |
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,641 | 946,697 | **946,655** | 1,319,567 | 1,319,635 | 1,319,588 | 5 | **1.39x** |

### convolve_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s8_basic` | `in=5x8x1 filt=2x4 stride=1x1 out=4x5x1` | 8,160 | 8,183 | **8,167** | 9,544 | 9,566 | 9,552 | 5 | **1.17x** |
| `convolve_s8_stride2pad1` | `in=7x7x1 filt=3x3 stride=2x2 out=4x4x1` | 6,758 | 6,790 | **6,773** | 7,830 | 7,842 | 7,836 | 5 | **1.16x** |
| `convolve_s8_conv_2` | `in=6x3x2 filt=3x3 stride=1x1 out=6x3x4` | 19,875 | 19,930 | **19,888** | 15,431 | 15,458 | 15,441 | 5 | 0.78x |
| `convolve_s8_conv_3` | `in=10x49x3 filt=4x10 stride=1x2 out=10x25x1` | 432,726 | 432,749 | **432,735** | 682,724 | 682,758 | 682,743 | 5 | **1.58x** |
| `grouped_convolve_s8_1` | `in=5x5x2 filt=2x2 stride=1x1 out=4x4x6` | 22,735 | 22,751 | **22,741** | 26,970 | 27,003 | 26,981 | 5 | **1.19x** |
| `grouped_convolve_s8_2` | `in=7x3x4 filt=1x2 stride=1x1 out=7x2x2` | 6,440 | 6,467 | **6,445** | 7,664 | 7,680 | 7,668 | 5 | **1.19x** |
| `grouped_convolve_s8_3` | `in=3x2x2 filt=3x2 stride=2x2 out=2x1x4` | 4,053 | 4,068 | **4,060** | 3,978 | 4,015 | 3,991 | 5 | 0.98x |
| `grouped_convolve_s8_4` | `in=9x9x3 filt=2x2 stride=1x1 out=9x9x6` | 71,861 | 71,901 | **71,880** | 85,999 | 86,052 | 86,017 | 5 | **1.20x** |
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 644,230 | 644,458 | **644,406** | 1,278,370 | 1,278,413 | 1,278,380 | 5 | **1.98x** |

### depthwise_conv_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s16_dw_int16xint8` | `in=9x5x4 filt=3x4 stride=3x2 out=3x3x8` | 17,385 | 17,435 | **17,401** | 24,575 | 24,619 | 24,589 | 5 | **1.41x** |
| `depthwise_conv_s16_dw_int16xint8_dilation` | `in=9x5x4 filt=4x4 stride=1x1 out=9x5x8` | 101,110 | 101,700 | **101,337** | 106,595 | 106,616 | 106,602 | 5 | **1.05x** |
| `depthwise_conv_s16_dw_int16xint8_mult4` | `in=4x5x2 filt=3x4 stride=3x2 out=1x1x8` | 2,031 | 2,084 | **2,046** | 3,409 | 3,447 | 3,417 | 5 | **1.67x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast` | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 10,303 | 10,364 | **10,321** | 17,152 | 17,177 | 17,161 | 5 | **1.66x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_spill` | `in=4x4x5 filt=3x3 stride=2x1 out=2x4x5` | 68,645 | 68,672 | **68,660** | 35,412 | 35,427 | 35,415 | 5 | 0.52x |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_stride` | `in=4x4x8 filt=2x2 stride=2x2 out=2x2x8` | 9,301 | 9,348 | **9,313** | 15,335 | 15,362 | 15,340 | 5 | **1.65x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_null_bias` | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 9,744 | 9,770 | **9,752** | 17,008 | 17,038 | 17,017 | 5 | **1.74x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_multiple_batches_uneven_buffers` | `in=5x5x8 filt=3x3 stride=1x1 out=3x3x8` | 48,541 | 48,560 | **48,549** | 75,564 | 75,582 | 75,572 | 5 | **1.56x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_test_bias` | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 10,302 | 10,320 | **10,305** | 17,152 | 17,167 | 17,155 | 5 | **1.66x** |
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,471,013 | 1,471,570 | **1,471,353** | 2,476,615 | 2,476,623 | 2,476,616 | 5 | **1.68x** |

### depthwise_conv_s4 (and _opt)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s4_generic` | `in=16x16x2 filt=8x8 stride=2x2 out=5x5x8` | 117,140 | 117,188 | **117,154** | 117,862 | 117,940 | 117,890 | 5 | 1.01x |
| `depthwise_conv_s4_generic_2` | `in=9x9x3 filt=6x5 stride=2x1 out=5x9x9` | 188,126 | 188,165 | **188,142** | 199,284 | 199,298 | 199,291 | 5 | **1.06x** |
| `depthwise_conv_s4_opt_1` | `in=1x23x22 filt=1x3 stride=1x1 out=1x21x22` | 108,886 | 109,011 | **108,913** | 37,535 | 37,588 | 37,552 | 5 | 0.34x |
| `depthwise_conv_s4_opt_2` | `in=6x6x19 filt=5x5 stride=1x1 out=2x2x19` | 241,272 | 241,339 | **241,286** | 28,714 | 28,790 | 28,736 | 5 | 0.12x |
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 3,697,600 | 3,697,804 | **3,697,657** | 1,116,235 | 1,116,479 | 1,116,412 | 5 | 0.30x |

### depthwise_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s8_depthwise_2` | `in=6x5x3 filt=3x4 stride=2x2 ch_mult=3 out=3x3x9` | 23,257 | 23,327 | **23,281** | 23,991 | 24,062 | 24,017 | 5 | 1.03x |
| `depthwise_conv_s8_mult_batches` | `in=3x5x3 batch=2 filt=2x4 out=2x3x3` | 9,314 | 9,382 | **9,339** | 9,519 | 9,583 | 9,541 | 5 | 1.02x |
| `depthwise_conv_s8_dilation` | `in=7x7x1 filt=3x3 dilation=2x2 out=7x7x1` | 14,913 | 14,940 | **14,924** | 15,572 | 15,602 | 15,582 | 5 | 1.04x |
| `depthwise_conv_s8_kernel_3x3` | `in=4x5x5 filt=3x3 pad=1 stride=1 out=2x3x5` | 8,685 | 8,828 | **8,723** | 9,386 | 9,505 | 9,417 | 5 | **1.08x** |
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,714 | 445,957 | **445,766** | 695,193 | 695,250 | 695,214 | 5 | **1.56x** |
| `depthwise_conv_s8_eq_in_out_ch` | `in=7x5x250 filt=2x2 out=7x5x250` | 1,725,374 | 1,725,693 | **1,725,610** | 1,720,681 | 1,720,741 | 1,720,703 | 5 | 1.00x |
| `depthwise_conv_s8_null_bias_1` | `in=4x5x2 filt=2x2 ch_mult=8 out=4x5x16` | 17,806 | 17,882 | **17,829** | 20,888 | 20,967 | 20,911 | 5 | **1.17x** |

### elementwise_add_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s16_add_s16` | `size=128` | 6,794 | 6,881 | **6,819** | 8,834 | 8,857 | 8,841 | 5 | **1.30x** |
| `elementwise_add_s16_add_s16_spill` | `size=105` | 5,587 | 5,643 | **5,600** | 7,286 | 7,314 | 7,299 | 5 | **1.30x** |
| `elementwise_add_s16_typical` | `size=8000` | 433,307 | 433,587 | **433,433** | 565,354 | 565,434 | 565,391 | 5 | **1.30x** |

### elementwise_add_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s8_add` | `size=128` | 7,363 | 7,387 | **7,370** | 8,934 | 8,948 | 8,938 | 5 | **1.21x** |
| `elementwise_add_s8_typical` | `size=8000` | 452,131 | 452,160 | **452,138** | 552,109 | 552,125 | 552,113 | 5 | **1.22x** |

### elementwise_mul_s16 (and variants)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s16_mul_s16` | `size=160` | 3,424 | 3,448 | **3,431** | 4,949 | 4,972 | 4,956 | 5 | **1.44x** |
| `elementwise_mul_s16_mul_s16_spill` | `size=245` | 5,212 | 5,239 | **5,224** | 7,545 | 7,572 | 7,556 | 5 | **1.45x** |
| `elementwise_mul_acc_s16_mul_acc_s16` | `size=8` | 254 | 279 | **266** | 332 | 364 | 347 | 5 | **1.30x** |
| `elementwise_mul_acc_s16_mul_acc_s16_spill` | `size=9` | 280 | 301 | **291** | 368 | 392 | 380 | 5 | **1.31x** |
| `elementwise_mul_s16_s8_basic` | `size=5` | 213 | 228 | **217** | 208 | 234 | 219 | 5 | 1.01x |
| `elementwise_mul_s16_batch_offset_strided` | `size=4 batches=2` | 283 | 312 | **294** | 364 | 382 | 371 | 5 | **1.26x** |
| `elementwise_mul_s16_typical` | `size=8000` | 192,048 | 192,141 | **192,068** | 266,650 | 266,827 | 266,732 | 5 | **1.39x** |

### elementwise_mul_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s8_mul` | `size=160` | 3,928 | 3,944 | **3,932** | 4,854 | 4,866 | 4,857 | 5 | **1.24x** |
| `elementwise_mul_s8_typical` | `size=8000` | 192,088 | 192,111 | **192,094** | 240,062 | 240,083 | 240,067 | 5 | **1.25x** |

### fully_connected_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s16_fully_connected_int16` | `in=63 out=11` | 56,881 | 56,921 | **56,891** | 16,502 | 16,570 | 16,527 | 5 | 0.29x |
| `fully_connected_s16_fully_connected_int16_big` | `in=700 out=11` | 99,568 | 99,601 | **99,586** | 255,952 | 255,991 | 255,965 | 5 | **2.57x** |
| `fully_connected_s16_fc_int16_slow` | `in=560 out=11` | 68,493 | 68,515 | **68,497** | 205,084 | 205,124 | 205,092 | 5 | **2.99x** |
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,587 | **56,543** | 183,345 | 183,408 | 183,362 | 5 | **3.24x** |

### fully_connected_s4

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s4_int4_1` | `in=82 out=21` | 30,546 | 30,593 | **30,568** | 8,066 | 8,116 | 8,088 | 5 | 0.26x |
| `fully_connected_s4_int4_2` | `in=84 out=23` | 7,499 | 7,541 | **7,515** | 9,272 | 9,301 | 9,279 | 5 | **1.23x** |
| `fully_connected_s4_int4_3` | `in=86 out=25` | 38,294 | 38,332 | **38,303** | 9,940 | 9,952 | 9,944 | 5 | 0.26x |
| `fully_connected_s4_int4_4` | `in=85 out=19` | 44,463 | 44,530 | **44,485** | 7,782 | 7,891 | 7,814 | 5 | 0.18x |
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,665 | **55,641** | 68,216 | 68,256 | 68,234 | 5 | **1.23x** |

### fully_connected_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s8` | `in=20 out=6` | 1,424 | 1,458 | **1,440** | 2,133 | 2,186 | 2,157 | 5 | **1.50x** |
| `fully_connected_s8_w_zp` | `in=20 out=6` | 1,518 | 1,554 | **1,538** | 2,508 | 2,553 | 2,530 | 5 | **1.64x** |
| `fully_connected_s8_out_activation` | `in=10 out=4` | 875 | 901 | **885** | 457 | 519 | 479 | 5 | 0.54x |
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,537 | **24,503** | 57,387 | 57,432 | 57,396 | 5 | **2.34x** |

### lstm_unidirectional_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s16_lstm_1_s16` | `in=22 hidden=11 steps=10 batch=1` | 377,430 | 377,475 | **377,443** | 233,339 | 233,391 | 233,353 | 5 | 0.62x |
| `lstm_unidirectional_s16_lstm_2_s16` | `in=6 hidden=7 steps=9 batch=1` | 118,262 | 118,297 | **118,272** | 82,716 | 82,739 | 82,722 | 5 | 0.70x |
| `lstm_unidirectional_s16_lstm_one_time_step_s16` | `in=22 hidden=3 steps=1 batch=3` | 16,138 | 16,276 | **16,178** | 14,255 | 14,431 | 14,311 | 5 | 0.88x |
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 465,248 | 465,456 | **465,311** | 1,063,570 | 1,064,256 | 1,063,716 | 5 | **2.29x** |

### lstm_unidirectional_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s8_lstm_1` | `in=22 hidden=11 steps=10 batch=1` | 367,636 | 367,671 | **367,656** | 121,268 | 121,320 | 121,283 | 5 | 0.33x |
| `lstm_unidirectional_s8_lstm_2` | `in=6 hidden=7 steps=9 batch=1` | 97,683 | 97,738 | **97,704** | 57,008 | 57,074 | 57,033 | 5 | 0.58x |
| `lstm_unidirectional_s8_lstm_one_time_step` | `in=22 hidden=3 steps=1 batch=3` | 15,499 | 15,579 | **15,522** | 7,186 | 7,280 | 7,213 | 5 | 0.46x |
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 232,206 | 232,232 | **232,214** | 418,758 | 418,774 | 418,763 | 5 | **1.80x** |

### maximum_s8 and minimum_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `maximum_scalar_1` | `out=152` | 607 | 645 | **629** | 1,305 | 1,387 | 1,337 | 5 | **2.13x** |
| `maximum_scalar_2` | `out=152` | 618 | 641 | **631** | 1,444 | 1,621 | 1,490 | 5 | **2.36x** |
| `maximum_no_broadcast` | `out=216` | 926 | 967 | **945** | 2,003 | 2,070 | 2,032 | 5 | **2.15x** |
| `maximum_broadcast_batch` | `out=252` | 4,982 | 5,061 | **5,010** | 2,432 | 2,527 | 2,459 | 5 | 0.49x |
| `maximum_broadcast_height` | `out=272` | 9,364 | 9,485 | **9,391** | 2,828 | 2,908 | 2,846 | 5 | 0.30x |
| `maximum_broadcast_width` | `out=152` | 6,006 | 6,064 | **6,026** | 1,690 | 1,760 | 1,711 | 5 | 0.28x |
| `maximum_broadcast_ch` | `out=384` | 2,009 | 2,100 | **2,035** | 3,943 | 4,375 | 4,035 | 5 | **1.98x** |
| `minimum_scalar_1` | `out=152` | 608 | 654 | **620** | 1,407 | 1,445 | 1,421 | 5 | **2.29x** |
| `minimum_scalar_2` | `out=152` | 607 | 647 | **619** | 1,446 | 1,539 | 1,471 | 5 | **2.38x** |
| `minimum_no_broadcast` | `out=216` | 926 | 967 | **938** | 2,001 | 2,037 | 2,012 | 5 | **2.14x** |
| `minimum_broadcast_batch` | `out=252` | 5,029 | 5,078 | **5,040** | 2,424 | 2,455 | 2,433 | 5 | 0.48x |
| `minimum_broadcast_height` | `out=272` | 9,357 | 9,389 | **9,370** | 2,822 | 2,843 | 2,829 | 5 | 0.30x |
| `minimum_broadcast_width` | `out=152` | 5,998 | 6,042 | **6,011** | 1,690 | 1,733 | 1,702 | 5 | 0.28x |
| `minimum_broadcast_ch` | `out=384` | 2,009 | 2,029 | **2,013** | 4,142 | 4,482 | 4,217 | 5 | **2.09x** |
| `maximum_typical` | `out=8000` | 32,063 | 32,089 | **32,073** | 72,144 | 72,168 | 72,151 | 5 | **2.25x** |
| `minimum_typical` | `out=8000` | 32,063 | 32,129 | **32,081** | 72,107 | 72,165 | 72,132 | 5 | **2.25x** |

### max_pool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s16_maxpool_int16` | `in=4x3x2 filt=2x2 stride=2x2 out=2x1x2` | 1,361 | 1,391 | **1,372** | 1,825 | 1,913 | 1,852 | 5 | **1.35x** |
| `max_pool_s16_maxpool_int16_1` | `in=5x1x2 filt=3x3 stride=2x1 out=3x1x2` | 996 | 1,040 | **1,008** | 1,293 | 1,411 | 1,325 | 5 | **1.31x** |
| `max_pool_s16_maxpool_int16_2` | `in=7x7x3 filt=3x3 stride=1x1 out=5x5x3` | 34,482 | 34,544 | **34,504** | 39,484 | 39,873 | 39,591 | 5 | **1.15x** |
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 295,219 | 295,344 | **295,306** | 465,869 | 467,231 | 466,153 | 5 | **1.58x** |

### max_pool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s8_maxpooling` | `in=22x12x8 filt=6x5 stride=9x5 out=3x3x8` | 38,361 | 38,934 | **38,494** | 47,356 | 47,993 | 47,499 | 5 | **1.23x** |
| `max_pool_s8_maxpooling_1` | `in=9x5x3 filt=9x5 stride=1x2 out=1x1x3` | 1,228 | 1,325 | **1,252** | 1,250 | 1,340 | 1,272 | 5 | 1.02x |
| `max_pool_s8_maxpooling_2` | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 7,547 | 7,748 | **7,604** | 8,510 | 8,686 | 8,551 | 5 | **1.12x** |
| `max_pool_s8_maxpooling_3` | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 610 | 661 | **627** | 668 | 725 | 689 | 5 | **1.10x** |
| `max_pool_s8_maxpooling_4` | `in=1x20x2 filt=1x3 stride=1x3 out=1x7x2` | 1,351 | 1,443 | **1,374** | 1,458 | 1,547 | 1,483 | 5 | **1.08x** |
| `max_pool_s8_maxpooling_5` | `in=3x3x20 filt=1x1 stride=1x1 out=3x3x20` | 3,264 | 3,312 | **3,279** | 4,154 | 4,204 | 4,171 | 5 | **1.27x** |
| `max_pool_s8_maxpooling_6` | `in=1x5x17 filt=3x4 stride=1x3 out=1x2x17` | 4,086 | 4,251 | **4,130** | 4,558 | 4,727 | 4,602 | 5 | **1.11x** |
| `max_pool_s8_maxpooling_7` | `in=4x2x1 filt=2x2 stride=2x2 out=2x1x1` | 400 | 475 | **425** | 420 | 500 | 447 | 5 | **1.05x** |
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 306,285 | 307,016 | **306,436** | 377,052 | 377,796 | 377,205 | 5 | **1.23x** |

### nn_activation_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_activation_s16_sigmoid_l0` | `size=9` | 279 | 312 | **294** | 278 | 310 | 293 | 5 | 1.00x |
| `nn_activation_s16_sigmoid_l1` | `size=7` | 207 | 243 | **223** | 206 | 236 | 220 | 5 | 0.99x |
| `nn_activation_s16_tanh_l0` | `size=9` | 272 | 313 | **291** | 271 | 311 | 290 | 5 | 1.00x |
| `nn_activation_s16_tanh_lm1` | `size=7` | 223 | 231 | **226** | 223 | 226 | 224 | 5 | 0.99x |
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,060 | **216,048** | 216,038 | 216,061 | 216,048 | 5 | 1.00x |
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,071 | **152,056** | 152,038 | 152,071 | 152,056 | 5 | 1.00x |

### pad_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pad_s8_1` | `in=2x2x2` | 563 | 579 | **567** | 564 | 581 | 567 | 5 | 1.00x |
| `pad_s8_2` | `in=2x2x2` | 434 | 488 | **452** | 433 | 479 | 448 | 5 | 0.99x |
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 52,844 | 52,881 | **52,857** | 52,843 | 52,883 | 52,857 | 5 | 1.00x |

### relu_q7, relu_q15, relu6_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu_q7_basic` | `size=8` | 51 | 54 | **53** | 62 | 67 | 64 | 5 | **1.21x** |
| `relu_q7_tail` | `size=5` | 38 | 47 | **41** | 39 | 64 | 48 | 5 | **1.17x** |
| `relu_q15_basic` | `size=8` | 83 | 90 | **87** | 61 | 78 | 66 | 5 | 0.76x |
| `relu_q15_tail` | `size=3` | 36 | 45 | **37** | 26 | 52 | 39 | 5 | **1.05x** |
| `relu6_s8_basic` | `size=10` | 66 | 72 | **70** | 90 | 104 | 95 | 5 | **1.36x** |
| `relu6_s8_tail` | `size=5` | 45 | 48 | **46** | 50 | 64 | 60 | 5 | **1.30x** |
| `relu_q7_typical` | `size=8000` | 28,023 | 28,042 | **28,030** | 48,014 | 48,052 | 48,024 | 5 | **1.71x** |
| `relu6_s8_typical` | `size=8000` | 28,025 | 28,043 | **28,030** | 64,017 | 64,027 | 64,020 | 5 | **2.28x** |

### reverse_transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reverse_transpose_conv_s8_reverse_transpose_conv_1` | `in=3x5x32 filt=2x2 stride=1x1 out=3x5x2` | 18,569 | 18,776 | **18,637** | 37,450 | 37,647 | 37,504 | 5 | **2.01x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_2` | `in=2x1x17 filt=1x1 stride=2x2 out=4x2x5` | 10,866 | 10,959 | **10,889** | 7,389 | 7,467 | 7,420 | 5 | 0.68x |
| `reverse_transpose_conv_s8_reverse_transpose_conv_3` | `in=2x2x17 filt=2x2 stride=1x2 out=2x4x17` | 24,778 | 24,919 | **24,833** | 45,294 | 45,400 | 45,319 | 5 | **1.82x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_4` | `in=2x2x1 filt=3x3 stride=2x1 out=5x4x1` | 4,503 | 4,555 | **4,523** | 5,113 | 5,173 | 5,135 | 5 | **1.14x** |
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,580 | 958,675 | **958,622** | 2,704,269 | 2,704,317 | 2,704,279 | 5 | **2.82x** |

### softmax_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s16` | `rows=3 cols=10` | 1,769 | 1,877 | **1,798** | 1,990 | 2,106 | 2,021 | 5 | **1.12x** |
| `softmax_s8_s16` | `rows=2 cols=12` | 11,524 | 11,775 | **11,581** | 13,146 | 13,397 | 13,205 | 5 | **1.14x** |
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,156 | **52,140** | 59,132 | 59,165 | 59,147 | 5 | **1.13x** |
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,228 | 441,344 | **441,305** | 511,623 | 512,018 | 511,841 | 5 | **1.16x** |

### softmax_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s8` | `rows=2 cols=5` | 5,156 | 5,307 | **5,190** | 5,604 | 5,807 | 5,651 | 5 | **1.09x** |
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,948 | 459,041 | **458,976** | 529,374 | 529,511 | 529,408 | 5 | **1.15x** |

### svdf_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_s8_svdf_int8` | `in=20 feat=12 time=2 rank=1` | 4,070 | 4,154 | **4,100** | 4,595 | 4,646 | 4,617 | 5 | **1.13x** |
| `svdf_s8_svdf_int8_2` | `in=40 feat=26 time=3 rank=2` | 24,811 | 24,898 | **24,833** | 38,336 | 38,439 | 38,363 | 5 | **1.54x** |
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,778 | 70,810 | **70,784** | 112,873 | 112,916 | 112,885 | 5 | **1.59x** |

### svdf_state_s16_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_state_s16_s8_svdf` | `in=3 feat=24 time=8 rank=8` | 17,547 | 17,738 | **17,596** | 17,986 | 18,133 | 18,018 | 5 | 1.02x |
| `svdf_state_s16_s8_svdf_1` | `in=7 feat=5 time=2 rank=1` | 5,583 | 5,706 | **5,618** | 5,181 | 5,307 | 5,217 | 5 | 0.93x |
| `svdf_state_s16_s8_svdf_2` | `in=7 feat=10 time=2 rank=2` | 8,194 | 8,273 | **8,216** | 8,005 | 8,068 | 8,024 | 5 | 0.98x |
| `svdf_state_s16_s8_svdf_3` | `in=20 feat=12 time=2 rank=1` | 4,916 | 5,029 | **4,948** | 4,740 | 4,781 | 4,760 | 5 | 0.96x |
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,366 | 75,421 | **75,379** | 117,677 | 117,737 | 117,694 | 5 | **1.56x** |

### transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_conv_s8_transpose_conv_1` | `in=9x9x9 filt=6x6 stride=2x2 out=18x18x3` | 4,514,469 | 4,514,827 | **4,514,624** | 851,018 | 851,091 | 851,041 | 5 | 0.19x |
| `transpose_conv_s8_transpose_conv_2` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 2,029,138 | 2,029,209 | **2,029,163** | 411,566 | 411,691 | 411,599 | 5 | 0.20x |
| `transpose_conv_s8_transpose_conv_3` | `in=1x7x7 filt=5x1 stride=2x5 out=2x35x5` | 222,184 | 222,256 | **222,226** | 147,245 | 147,276 | 147,262 | 5 | 0.66x |
| `transpose_conv_s8_transpose_conv_4` | `in=1x7x32 filt=3x3 stride=3x1 out=3x9x5` | 101,229 | 101,291 | **101,242** | 224,760 | 224,817 | 224,773 | 5 | **2.22x** |
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 2,024,839 | 2,024,881 | **2,024,849** | 411,533 | 411,623 | 411,554 | 5 | 0.20x |

### transpose_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `default` | `size=792 ndim=4` | 3,787 | 3,832 | **3,801** | 3,787 | 3,831 | 3,801 | 5 | 1.00x |
| `wchn` | `size=756 ndim=4` | 3,643 | 3,660 | **3,646** | 3,643 | 3,657 | 3,645 | 5 | 1.00x |
| `nchw` | `size=2052 ndim=4` | 9,787 | 9,796 | **9,789** | 9,787 | 9,813 | 9,792 | 5 | 1.00x |
| `chwn` | `size=4080 ndim=4` | 19,069 | 19,088 | **19,073** | 19,069 | 19,089 | 19,073 | 5 | 1.00x |
| `matrix` | `size=100 ndim=2` | 486 | 548 | **517** | 486 | 549 | 517 | 5 | 1.00x |
| `ncwh` | `size=540 ndim=4` | 3,133 | 3,148 | **3,136** | 3,133 | 3,149 | 3,136 | 5 | 1.00x |
| `nwhc` | `size=3648 ndim=4` | 19,187 | 19,217 | **19,209** | 19,211 | 19,217 | 19,214 | 5 | 1.00x |
| `3dim` | `size=400 ndim=3` | 1,956 | 1,991 | **1,972** | 1,956 | 1,994 | 1,973 | 5 | 1.00x |
| `3dim2` | `size=400 ndim=3` | 1,959 | 1,979 | **1,964** | 1,959 | 1,980 | 1,965 | 5 | 1.00x |
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,481 | **33,427** | 33,410 | 33,463 | 33,423 | 5 | 1.00x |

---

## 四、统计

- 单算子 case 总数（DSP+NoDSP 配对）：**197**
- 加速档（>1.0x）：**133**
- 未加速档（≤1.0x）：**64**
- 平均加速比：**1.23x**
- 最大加速：`fully_connected_s16_typical` **3.24x**
- 最小加速：`depthwise_conv_s4_opt_2` **0.12x**
- 整网（`ds_cnn_s_s8_inference`）：**2.23x**

---

## 五、平台说明

R1S3P5 FPGA 的 E907 实现不支持硬件非对齐内存访问（与 D133CBS 量产芯片不同）。
GCC 为 `-mcpu=e907fdp`/`e907fd` 定义了 `__riscv_misaligned_slow`，
导致编译器生成直接 word/halfword load/store 指令访问可能非对齐的地址。
通过在 `Platform/R1S3P5/startup.S` 中添加 misaligned load/store trap handler，
以软件方式模拟非对齐访问，解决了所有相关崩溃，性能影响可忽略。
