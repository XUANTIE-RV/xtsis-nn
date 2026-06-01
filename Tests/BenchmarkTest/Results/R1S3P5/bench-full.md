# xtsis-nn Benchmark — R1S3P5 FPGA Full Data


## 1. Test Environment

| Item | Value |
|---|---|
| Platform | R1S3P5 XuanTie FPGA (smartl bitstream) |
| CPU | E907 RISC-V (FPGA), 2.526 MHz |
| DSP extension | P extension (zpn0p9) |
| Compiler | Xuantie-900-gcc V3.4.0 (GCC 14.3.0) |
| Optimization level | -Ofast |
| Iterations | 5 (1 warmup + 5 measured) |
| Timing | rdcycle instruction (cycle-accurate) |

---

## 2. End-to-End Inference (DS-CNN-S)

| Case | Mode | Min | Max | Avg | Iter | Latency @480 MHz |
|---|---|---:|---:|---:|---:|---:|
| `ds_cnn_s_s8_inference` | DSP enabled | 4,690,898 | 4,691,949 | **4,691,408** | 5 | **9.774 ms** |
| `ds_cnn_s_s8_inference` | DSP disabled | 10,434,878 | 10,435,127 | 10,435,003 | 5 | 21.740 ms |

**End-to-end speedup (No-DSP avg / DSP avg): 2.22x**

---

## 3. Per-Operator Full Data

One section per operator. Each case occupies a separate row with DSP and No-DSP data side by side.

### avgpool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s16_avgpooling_int16` | `in=6x4x17 filt=2x3 stride=2x1 out=3x4x17` | 8,959 | 9,186 | **9,012** | 15,956 | 16,022 | 15,974 | 5 | **1.77x** |
| `avgpool_s16_avgpooling_int16_1` | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 1,889 | 1,987 | **1,920** | 2,042 | 2,098 | 2,056 | 5 | **1.07x** |
| `avgpool_s16_avgpooling_int16_2` | `in=9x1x20 filt=1x1 stride=2x1 out=5x1x20` | 2,724 | 2,958 | **2,776** | 4,695 | 4,736 | 4,709 | 5 | **1.70x** |
| `avgpool_s16_avgpooling_int16_3` | `in=22x12x8 filt=6x5 stride=9x5 out=3x3x8` | 13,654 | 14,298 | **13,870** | 26,370 | 26,526 | 26,422 | 5 | **1.90x** |
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,780 | 23,897 | **23,812** | 46,235 | 46,245 | 46,238 | 5 | **1.94x** |

### avgpool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s8_avgpooling` | `in=22x12x20 filt=6x5 stride=9x5 out=3x3x20` | 18,400 | 18,476 | **18,430** | 28,069 | 28,184 | 28,148 | 5 | **1.53x** |
| `avgpool_s8_avgpooling_1` | `in=9x5x3 filt=9x5 stride=1x2 out=1x1x3` | 607 | 651 | **623** | 600 | 663 | 621 | 5 | 1.00x |
| `avgpool_s8_avgpooling_2` | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 2,812 | 2,843 | **2,823** | 3,026 | 3,101 | 3,042 | 5 | **1.08x** |
| `avgpool_s8_avgpooling_3` | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 492 | 554 | **512** | 512 | 571 | 533 | 5 | 1.04x |
| `avgpool_s8_avgpooling_4` | `in=1x20x2 filt=1x3 stride=1x3 out=1x7x2` | 2,828 | 2,875 | **2,842** | 2,952 | 3,002 | 2,966 | 5 | 1.04x |
| `avgpool_s8_avgpooling_5` | `in=3x3x1 filt=1x3 stride=1x1 out=3x3x1` | 818 | 905 | **840** | 835 | 907 | 855 | 5 | 1.02x |
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,557 | 28,612 | **28,576** | 44,453 | 44,470 | 44,459 | 5 | **1.56x** |

### batch_matmul_s8 and s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,328 | **378,294** | 726,779 | 726,827 | 726,795 | 5 | **1.92x** |
| `batch_matmul_s8_2_adj01` | `lhs=32x16 rhs=24x16 out=32x24` | 378,269 | 378,318 | **378,287** | 726,770 | 726,817 | 726,788 | 5 | **1.92x** |
| `batch_matmul_s8_3_adj10` | `lhs=16x32 rhs=16x24 out=32x24` | 378,278 | 378,303 | **378,289** | 726,769 | 726,799 | 726,783 | 5 | **1.92x** |
| `batch_matmul_s8_4_adj11` | `lhs=16x32 rhs=24x16 out=32x24` | 378,275 | 378,307 | **378,287** | 726,769 | 726,803 | 726,784 | 5 | **1.92x** |
| `batch_matmul_s16_1_adj00` | `lhs=32x16 rhs=16x24 out=32x24` | 1,209,964 | 1,210,016 | **1,209,984** | 1,650,915 | 1,651,071 | 1,650,997 | 5 | **1.36x** |
| `batch_matmul_s16_2_adj01` | `lhs=32x16 rhs=24x16 out=32x24` | 1,209,923 | 1,213,610 | **1,210,667** | 1,645,696 | 1,645,922 | 1,645,752 | 5 | **1.36x** |

### concatenation_s8 (w/x/y/z)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `concatenation_s8_w_basic` | `in=3x2x1x2` | 85 | 100 | **90** | 83 | 98 | 88 | 5 | 0.98x |
| `concatenation_s8_w_tail` | `in=5x1x1x1` | 50 | 68 | **60** | 48 | 72 | 60 | 5 | 1.00x |
| `concatenation_s8_x_basic` | `in=2x2x1x2` | 126 | 146 | **136** | 125 | 145 | 135 | 5 | 0.99x |
| `concatenation_s8_y_basic` | `in=2x2x2x1` | 100 | 127 | **113** | 100 | 120 | 112 | 5 | 0.99x |
| `concatenation_s8_z_basic` | `in=2x2x2x2` | 141 | 187 | **162** | 141 | 181 | 161 | 5 | 0.99x |
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,263 | 40,296 | **40,277** | 40,263 | 40,289 | 40,276 | 5 | 1.00x |

### convolve_1x1_s8_fast

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1x1_s8_fast_kernel1x1` | `in=7x5x19 filt=1x1 stride=1x1 out=7x5x7` | 25,117 | 25,194 | **25,141** | 46,081 | 46,100 | 46,091 | 5 | **1.83x** |
| `convolve_1x1_s8_kernel1x1_stride_x` | `in=7x4x9 filt=1x1 stride=3x1 out=3x4x5` | 8,339 | 8,399 | **8,359** | 10,834 | 10,891 | 10,852 | 5 | **1.30x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y` | `in=7x6x23 filt=1x1 stride=2x2 out=4x3x15` | 41,719 | 41,750 | **41,726** | 66,511 | 66,545 | 66,519 | 5 | **1.59x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y_1` | `in=4x4x5 filt=1x1 stride=2x2 out=2x2x5` | 2,874 | 2,914 | **2,884** | 3,259 | 3,296 | 3,268 | 5 | **1.13x** |
| `convolve_1x1_s8_kernel1x1_stride_x_y_2` | `in=4x4x5 filt=1x1 stride=3x3 out=2x2x5` | 2,867 | 2,887 | **2,871** | 3,259 | 3,277 | 3,262 | 5 | **1.14x** |
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 547,650 | 547,684 | **547,665** | 1,570,710 | 1,570,847 | 1,570,748 | 5 | **2.87x** |

### convolve_1_x_n_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1_x_n_s8_conv_1_x_n_1` | `in=2x1x4 filt=3x1 stride=1x1 out=2x1x3` | 1,973 | 1,997 | **1,982** | 2,572 | 2,604 | 2,584 | 5 | **1.30x** |
| `convolve_1_x_n_s8_conv_1_x_n_2` | `in=296x1x4 filt=48x1 stride=2x1 out=125x1x3` | 305,571 | 305,911 | **305,836** | 590,500 | 590,584 | 590,520 | 5 | **1.93x** |
| `convolve_1_x_n_s8_conv_1_x_n_3` | `in=296x1x4 filt=48x1 stride=2x1 out=148x1x1` | 305,951 | 305,989 | **305,969** | 542,775 | 542,859 | 542,811 | 5 | **1.77x** |
| `convolve_1_x_n_s8_conv_1_x_n_4` | `in=16x1x4 filt=3x1 stride=2x1 out=8x1x4` | 3,429 | 3,468 | **3,439** | 4,916 | 4,938 | 4,920 | 5 | **1.43x** |
| `convolve_1_x_n_s8_conv_1_x_n_5` | `in=17x1x4 filt=3x1 stride=3x1 out=6x1x1` | 1,913 | 1,945 | **1,920** | 2,540 | 2,559 | 2,548 | 5 | **1.33x** |
| `convolve_1_x_n_s8_conv_1_x_n_6_generic` | `in=4x1x1 filt=8x1 stride=4x1 out=1x1x16` | 1,660 | 1,728 | **1,674** | 2,057 | 2,128 | 2,073 | 5 | **1.24x** |
| `convolve_1_x_n_s8_conv_1_x_n_7` | `in=148x1x20 filt=32x1 stride=1x1 out=148x1x15` | 3,554,275 | 3,554,955 | **3,554,417** | 9,789,309 | 9,789,753 | 9,789,578 | 5 | **2.75x** |
| `convolve_1_x_n_s8_conv_1_x_n_8` | `in=148x1x12 filt=48x1 stride=2x1 out=74x1x10` | 1,232,165 | 1,232,253 | **1,232,203** | 3,243,200 | 3,243,330 | 3,243,264 | 5 | **2.63x** |
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 4,529,429 | 4,529,955 | **4,529,649** | 13,412,243 | 13,415,928 | 13,413,720 | 5 | **2.96x** |

### convolve_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s16_int16xint8_dilation_2` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 105,302 | 105,382 | **105,344** | 106,327 | 106,433 | 106,362 | 5 | 1.01x |
| `convolve_s16_int16xint8_dilation_3` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 53,335 | 53,390 | **53,374** | 53,856 | 53,904 | 53,871 | 5 | 1.01x |
| `convolve_s16_requantize_s64` | `in=4x4x8 filt=2x2 stride=2x1 out=2x3x8` | 9,221 | 9,278 | **9,240** | 9,606 | 9,642 | 9,617 | 5 | 1.04x |
| `convolve_s16_int16xint8xint32_3` | `in=4x4x8 filt=2x2 stride=1x1 out=4x4x8` | 20,720 | 20,741 | **20,732** | 24,008 | 24,038 | 24,026 | 5 | **1.16x** |
| `convolve_s16_int16xint8xint32_5` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 47,723 | 47,779 | **47,741** | 52,125 | 52,177 | 52,156 | 5 | **1.09x** |
| `convolve_s16_int16xint8xint32_6` | `in=7x8x3 filt=2x4 stride=1x1 out=7x8x4` | 48,361 | 48,424 | **48,393** | 52,788 | 52,792 | 52,788 | 5 | **1.09x** |
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,714 | 2,819,247 | **2,818,959** | 3,443,142 | 3,443,326 | 3,443,207 | 5 | **1.22x** |

### convolve_s4 (and 1x1_s4_fast)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s4_basic` | `in=5x8x1 filt=2x4 stride=1x1 out=4x5x1` | 7,680 | 7,731 | **7,700** | 8,955 | 8,984 | 8,970 | 5 | **1.16x** |
| `convolve_s4_stride2pad1` | `in=7x7x1 filt=3x3 stride=2x2 out=4x4x1` | 6,637 | 6,674 | **6,650** | 7,500 | 7,525 | 7,513 | 5 | **1.13x** |
| `convolve_s4_conv_2` | `in=6x3x2 filt=3x3 stride=1x1 out=6x3x4` | 12,534 | 12,580 | **12,559** | 14,534 | 14,623 | 14,578 | 5 | **1.16x** |
| `convolve_s4_conv_3` | `in=10x49x3 filt=4x10 stride=1x2 out=10x25x1` | 476,429 | 477,666 | **476,756** | 570,648 | 571,937 | 571,386 | 5 | **1.20x** |
| `convolve_1x1_s4_fast_kernel1x1` | `in=7x5x19 filt=1x1 stride=1x1 out=7x5x7` | 19,757 | 19,832 | **19,777** | 26,505 | 26,622 | 26,533 | 5 | **1.34x** |
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,430 | 946,497 | **946,481** | 1,319,567 | 1,319,635 | 1,319,588 | 5 | **1.39x** |

### convolve_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s8_basic` | `in=5x8x1 filt=2x4 stride=1x1 out=4x5x1` | 8,160 | 8,183 | **8,167** | 9,544 | 9,566 | 9,552 | 5 | **1.17x** |
| `convolve_s8_stride2pad1` | `in=7x7x1 filt=3x3 stride=2x2 out=4x4x1` | 6,758 | 6,790 | **6,773** | 7,830 | 7,842 | 7,836 | 5 | **1.16x** |
| `convolve_s8_conv_2` | `in=6x3x2 filt=3x3 stride=1x1 out=6x3x4` | 11,147 | 11,182 | **11,156** | 15,431 | 15,458 | 15,441 | 5 | **1.38x** |
| `convolve_s8_conv_3` | `in=10x49x3 filt=4x10 stride=1x2 out=10x25x1` | 432,726 | 432,749 | **432,735** | 682,724 | 682,764 | 682,746 | 5 | **1.58x** |
| `grouped_convolve_s8_1` | `in=5x5x2 filt=2x2 stride=1x1 out=4x4x6` | 22,735 | 22,751 | **22,741** | 26,970 | 27,003 | 26,981 | 5 | **1.19x** |
| `grouped_convolve_s8_2` | `in=7x3x4 filt=1x2 stride=1x1 out=7x2x2` | 6,443 | 6,477 | **6,449** | 7,664 | 7,680 | 7,668 | 5 | **1.19x** |
| `grouped_convolve_s8_3` | `in=3x2x2 filt=3x2 stride=2x2 out=2x1x4` | 3,524 | 3,553 | **3,535** | 3,978 | 4,015 | 3,991 | 5 | **1.13x** |
| `grouped_convolve_s8_4` | `in=9x9x3 filt=2x2 stride=1x1 out=9x9x6` | 71,619 | 71,664 | **71,637** | 85,999 | 86,052 | 86,017 | 5 | **1.20x** |
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,129 | 645,225 | **645,204** | 1,278,370 | 1,278,413 | 1,278,380 | 5 | **1.98x** |

### depthwise_conv_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s16_dw_int16xint8` | `in=9x5x4 filt=3x4 stride=3x2 out=3x3x8` | 17,385 | 17,435 | **17,401** | 24,575 | 24,616 | 24,589 | 5 | **1.41x** |
| `depthwise_conv_s16_dw_int16xint8_dilation` | `in=9x5x4 filt=4x4 stride=1x1 out=9x5x8` | 101,110 | 101,700 | **101,336** | 106,595 | 106,616 | 106,602 | 5 | **1.05x** |
| `depthwise_conv_s16_dw_int16xint8_mult4` | `in=4x5x2 filt=3x4 stride=3x2 out=1x1x8` | 2,031 | 2,085 | **2,046** | 3,409 | 3,447 | 3,417 | 5 | **1.67x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast` | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 10,303 | 10,364 | **10,321** | 17,152 | 17,182 | 17,162 | 5 | **1.66x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_spill` | `in=4x4x5 filt=3x3 stride=2x1 out=2x4x5` | 29,032 | 29,064 | **29,041** | 35,412 | 35,427 | 35,415 | 5 | **1.22x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_stride` | `in=4x4x8 filt=2x2 stride=2x2 out=2x2x8` | 9,302 | 9,348 | **9,311** | 15,335 | 15,362 | 15,340 | 5 | **1.65x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_null_bias` | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 9,744 | 9,774 | **9,753** | 17,008 | 17,033 | 17,016 | 5 | **1.74x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_multiple_batches_uneven_buffers` | `in=5x5x8 filt=3x3 stride=1x1 out=3x3x8` | 48,541 | 48,560 | **48,549** | 75,564 | 75,582 | 75,571 | 5 | **1.56x** |
| `depthwise_conv_fast_s16_dw_int16xint8_fast_test_bias` | `in=4x4x8 filt=2x2 stride=1x1 out=3x3x8` | 10,302 | 10,320 | **10,305** | 17,152 | 17,166 | 17,154 | 5 | **1.66x** |
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,471,005 | 1,471,565 | **1,471,349** | 2,476,630 | 2,476,642 | 2,476,632 | 5 | **1.68x** |

### depthwise_conv_s4 (and _opt)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s4_generic` | `in=16x16x2 filt=8x8 stride=2x2 out=5x5x8` | 117,140 | 117,188 | **117,154** | 117,862 | 117,940 | 117,890 | 5 | 1.01x |
| `depthwise_conv_s4_generic_2` | `in=9x9x3 filt=6x5 stride=2x1 out=5x9x9` | 188,126 | 188,200 | **188,144** | 199,284 | 199,298 | 199,291 | 5 | **1.06x** |
| `depthwise_conv_s4_opt_1` | `in=1x23x22 filt=1x3 stride=1x1 out=1x21x22` | 33,305 | 33,427 | **33,335** | 37,535 | 37,588 | 37,552 | 5 | **1.13x** |
| `depthwise_conv_s4_opt_2` | `in=6x6x19 filt=5x5 stride=1x1 out=2x2x19` | 22,077 | 22,187 | **22,103** | 28,714 | 28,790 | 28,737 | 5 | **1.30x** |
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,686 | 759,762 | **759,709** | 1,116,444 | 1,116,501 | 1,116,466 | 5 | **1.47x** |

### depthwise_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s8_depthwise_2` | `in=6x5x3 filt=3x4 stride=2x2 ch_mult=3 out=3x3x9` | 23,257 | 23,327 | **23,281** | 23,991 | 24,062 | 24,017 | 5 | 1.03x |
| `depthwise_conv_s8_mult_batches` | `in=3x5x3 batch=2 filt=2x4 out=2x3x3` | 9,314 | 9,382 | **9,339** | 9,519 | 9,583 | 9,541 | 5 | 1.02x |
| `depthwise_conv_s8_dilation` | `in=7x7x1 filt=3x3 dilation=2x2 out=7x7x1` | 14,913 | 14,940 | **14,924** | 15,572 | 15,602 | 15,582 | 5 | 1.04x |
| `depthwise_conv_s8_kernel_3x3` | `in=4x5x5 filt=3x3 pad=1 stride=1 out=2x3x5` | 2,679 | 2,790 | **2,709** | 3,331 | 3,446 | 3,365 | 5 | **1.24x** |
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,714 | 445,954 | **445,765** | 695,197 | 695,250 | 695,215 | 5 | **1.56x** |
| `depthwise_conv_s8_eq_in_out_ch` | `in=7x5x250 filt=2x2 out=7x5x250` | 584,207 | 584,348 | **584,258** | 1,722,767 | 1,722,825 | 1,722,789 | 5 | **2.95x** |
| `depthwise_conv_s8_null_bias_1` | `in=4x5x2 filt=2x2 ch_mult=8 out=4x5x16` | 17,806 | 17,883 | **17,829** | 20,888 | 20,967 | 20,911 | 5 | **1.17x** |

### elementwise_add_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s16_add_s16` | `size=128` | 6,400 | 6,521 | **6,437** | 8,505 | 8,527 | 8,511 | 5 | **1.32x** |
| `elementwise_add_s16_add_s16_spill` | `size=105` | 5,317 | 5,346 | **5,331** | 7,019 | 7,046 | 7,031 | 5 | **1.32x** |
| `elementwise_add_s16_typical` | `size=8000` | 398,730 | 398,825 | **398,763** | 524,390 | 524,423 | 524,397 | 5 | **1.32x** |

### elementwise_add_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s8_add` | `size=128` | 7,075 | 7,100 | **7,082** | 8,934 | 8,948 | 8,938 | 5 | **1.26x** |
| `elementwise_add_s8_typical` | `size=8000` | 434,131 | 434,161 | **434,138** | 552,109 | 552,129 | 552,114 | 5 | **1.27x** |

### elementwise_mul_s16 (and variants)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s16_mul_s16` | `size=160` | 2,940 | 2,967 | **2,948** | 4,385 | 4,411 | 4,392 | 5 | **1.49x** |
| `elementwise_mul_s16_mul_s16_spill` | `size=245` | 4,476 | 4,503 | **4,488** | 6,687 | 6,714 | 6,698 | 5 | **1.49x** |
| `elementwise_mul_acc_s16_mul_acc_s16` | `size=8` | 228 | 254 | **241** | 302 | 333 | 316 | 5 | **1.31x** |
| `elementwise_mul_acc_s16_mul_acc_s16_spill` | `size=9` | 254 | 276 | **266** | 338 | 361 | 349 | 5 | **1.31x** |
| `elementwise_mul_s16_s8_basic` | `size=5` | 203 | 216 | **207** | 208 | 234 | 219 | 5 | **1.06x** |
| `elementwise_mul_s16_batch_offset_strided` | `size=4 batches=2` | 255 | 282 | **265** | 335 | 355 | 343 | 5 | **1.29x** |
| `elementwise_mul_s16_typical` | `size=8000` | 144,162 | 144,280 | **144,225** | 216,173 | 216,258 | 216,214 | 5 | **1.50x** |

### elementwise_mul_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s8_mul` | `size=160` | 3,637 | 3,654 | **3,642** | 4,854 | 4,867 | 4,857 | 5 | **1.33x** |
| `elementwise_mul_s8_typical` | `size=8000` | 178,084 | 178,112 | **178,091** | 240,062 | 240,073 | 240,065 | 5 | **1.35x** |

### fully_connected_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s16_fully_connected_int16` | `in=63 out=11` | 6,350 | 6,421 | **6,376** | 16,502 | 16,570 | 16,527 | 5 | **2.59x** |
| `fully_connected_s16_fully_connected_int16_big` | `in=700 out=11` | 99,568 | 99,595 | **99,578** | 255,952 | 255,990 | 255,965 | 5 | **2.57x** |
| `fully_connected_s16_fc_int16_slow` | `in=560 out=11` | 68,493 | 68,511 | **68,496** | 205,084 | 205,124 | 205,092 | 5 | **2.99x** |
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,591 | **56,545** | 183,349 | 183,408 | 183,363 | 5 | **3.24x** |

### fully_connected_s4

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s4_int4_1` | `in=82 out=21` | 6,714 | 6,746 | **6,732** | 8,066 | 8,116 | 8,088 | 5 | **1.20x** |
| `fully_connected_s4_int4_2` | `in=84 out=23` | 7,499 | 7,544 | **7,517** | 9,272 | 9,301 | 9,279 | 5 | **1.23x** |
| `fully_connected_s4_int4_3` | `in=86 out=25` | 8,264 | 8,303 | **8,273** | 9,940 | 9,952 | 9,944 | 5 | **1.20x** |
| `fully_connected_s4_int4_4` | `in=85 out=19` | 6,435 | 6,548 | **6,466** | 7,782 | 7,882 | 7,812 | 5 | **1.21x** |
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,654 | **55,639** | 68,216 | 68,255 | 68,234 | 5 | **1.23x** |

### fully_connected_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s8` | `in=20 out=6` | 1,424 | 1,458 | **1,440** | 2,133 | 2,186 | 2,157 | 5 | **1.50x** |
| `fully_connected_s8_w_zp` | `in=20 out=6` | 1,518 | 1,554 | **1,538** | 2,508 | 2,553 | 2,530 | 5 | **1.64x** |
| `fully_connected_s8_out_activation` | `in=10 out=4` | 378 | 411 | **390** | 457 | 519 | 479 | 5 | **1.23x** |
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,537 | **24,503** | 57,387 | 57,432 | 57,396 | 5 | **2.34x** |

### lstm_unidirectional_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s16_lstm_1_s16` | `in=22 hidden=11 steps=10 batch=1` | 140,935 | 141,005 | **140,956** | 232,030 | 232,155 | 232,058 | 5 | **1.65x** |
| `lstm_unidirectional_s16_lstm_2_s16` | `in=6 hidden=7 steps=9 batch=1` | 69,625 | 69,680 | **69,641** | 82,021 | 82,059 | 82,030 | 5 | **1.18x** |
| `lstm_unidirectional_s16_lstm_one_time_step_s16` | `in=22 hidden=3 steps=1 batch=3` | 8,619 | 8,744 | **8,654** | 13,932 | 14,095 | 13,981 | 5 | **1.62x** |
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 462,332 | 462,529 | **462,384** | 1,059,571 | 1,060,483 | 1,059,762 | 5 | **2.29x** |

### lstm_unidirectional_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s8_lstm_1` | `in=22 hidden=11 steps=10 batch=1` | 88,787 | 88,842 | **88,806** | 120,480 | 120,537 | 120,495 | 5 | **1.36x** |
| `lstm_unidirectional_s8_lstm_2` | `in=6 hidden=7 steps=9 batch=1` | 50,250 | 50,303 | **50,267** | 56,579 | 56,634 | 56,600 | 5 | **1.13x** |
| `lstm_unidirectional_s8_lstm_one_time_step` | `in=22 hidden=3 steps=1 batch=3` | 5,556 | 5,625 | **5,576** | 7,122 | 7,217 | 7,149 | 5 | **1.28x** |
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 229,727 | 229,751 | **229,735** | 416,437 | 416,457 | 416,444 | 5 | **1.81x** |

### maximum_s8 and minimum_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `maximum_scalar_1` | `out=152` | 312 | 343 | **326** | 1,305 | 1,387 | 1,337 | 5 | **4.10x** |
| `maximum_scalar_2` | `out=152` | 300 | 340 | **322** | 1,444 | 1,621 | 1,490 | 5 | **4.63x** |
| `maximum_no_broadcast` | `out=216` | 443 | 488 | **464** | 2,003 | 2,070 | 2,032 | 5 | **4.38x** |
| `maximum_broadcast_batch` | `out=252` | 710 | 817 | **741** | 2,432 | 2,527 | 2,459 | 5 | **3.32x** |
| `maximum_broadcast_height` | `out=272` | 1,048 | 1,115 | **1,064** | 2,828 | 2,908 | 2,846 | 5 | **2.67x** |
| `maximum_broadcast_width` | `out=152` | 864 | 930 | **882** | 1,690 | 1,760 | 1,711 | 5 | **1.94x** |
| `maximum_broadcast_ch` | `out=384` | 1,262 | 1,316 | **1,278** | 3,943 | 4,391 | 4,038 | 5 | **3.16x** |
| `minimum_scalar_1` | `out=152` | 303 | 338 | **313** | 1,407 | 1,445 | 1,421 | 5 | **4.54x** |
| `minimum_scalar_2` | `out=152` | 300 | 342 | **312** | 1,446 | 1,532 | 1,469 | 5 | **4.71x** |
| `minimum_no_broadcast` | `out=216` | 443 | 488 | **456** | 2,001 | 2,037 | 2,012 | 5 | **4.41x** |
| `minimum_broadcast_batch` | `out=252` | 710 | 752 | **720** | 2,424 | 2,455 | 2,433 | 5 | **3.38x** |
| `minimum_broadcast_height` | `out=272` | 1,052 | 1,066 | **1,057** | 2,822 | 2,843 | 2,829 | 5 | **2.68x** |
| `minimum_broadcast_width` | `out=152` | 862 | 900 | **870** | 1,690 | 1,733 | 1,702 | 5 | **1.96x** |
| `minimum_broadcast_ch` | `out=384` | 1,262 | 1,279 | **1,265** | 4,142 | 4,477 | 4,215 | 5 | **3.33x** |
| `maximum_typical` | `out=8000` | 14,164 | 14,190 | **14,174** | 72,129 | 72,153 | 72,136 | 5 | **5.09x** |
| `minimum_typical` | `out=8000` | 14,129 | 14,184 | **14,163** | 72,111 | 72,127 | 72,116 | 5 | **5.09x** |

### max_pool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s16_maxpool_int16` | `in=4x3x2 filt=2x2 stride=2x2 out=2x1x2` | 1,131 | 1,146 | **1,137** | 1,627 | 1,676 | 1,641 | 5 | **1.44x** |
| `max_pool_s16_maxpool_int16_1` | `in=5x1x2 filt=3x3 stride=2x1 out=3x1x2` | 846 | 896 | **860** | 1,163 | 1,280 | 1,192 | 5 | **1.39x** |
| `max_pool_s16_maxpool_int16_2` | `in=7x7x3 filt=3x3 stride=1x1 out=5x5x3` | 7,594 | 7,681 | **7,623** | 12,318 | 12,616 | 12,392 | 5 | **1.63x** |
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 191,644 | 191,698 | **191,665** | 368,493 | 368,640 | 368,533 | 5 | **1.92x** |

### max_pool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s8_maxpooling` | `in=22x12x8 filt=6x5 stride=9x5 out=3x3x8` | 31,383 | 31,992 | **31,518** | 40,286 | 41,053 | 40,455 | 5 | **1.28x** |
| `max_pool_s8_maxpooling_1` | `in=9x5x3 filt=9x5 stride=1x2 out=1x1x3` | 1,231 | 1,347 | **1,256** | 1,249 | 1,357 | 1,274 | 5 | 1.01x |
| `max_pool_s8_maxpooling_2` | `in=12x1x5 filt=3x1 stride=1x2 out=12x1x5` | 2,884 | 3,091 | **2,938** | 3,573 | 3,768 | 3,620 | 5 | **1.23x** |
| `max_pool_s8_maxpooling_3` | `in=9x1x2 filt=1x1 stride=2x1 out=5x1x2` | 548 | 604 | **566** | 617 | 669 | 637 | 5 | **1.13x** |
| `max_pool_s8_maxpooling_4` | `in=1x20x2 filt=1x3 stride=1x3 out=1x7x2` | 1,311 | 1,398 | **1,337** | 1,381 | 1,480 | 1,405 | 5 | **1.05x** |
| `max_pool_s8_maxpooling_5` | `in=3x3x20 filt=1x1 stride=1x1 out=3x3x20` | 2,862 | 2,914 | **2,877** | 3,723 | 3,778 | 3,741 | 5 | **1.30x** |
| `max_pool_s8_maxpooling_6` | `in=1x5x17 filt=3x4 stride=1x3 out=1x2x17` | 1,379 | 1,539 | **1,421** | 1,710 | 1,901 | 1,762 | 5 | **1.24x** |
| `max_pool_s8_maxpooling_7` | `in=4x2x1 filt=2x2 stride=2x2 out=2x1x1` | 397 | 455 | **418** | 401 | 478 | 428 | 5 | 1.02x |
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 261,599 | 261,626 | **261,606** | 327,710 | 327,826 | 327,736 | 5 | **1.25x** |

### nn_activation_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_activation_s16_sigmoid_l0` | `size=9` | 279 | 321 | **294** | 278 | 321 | 293 | 5 | 1.00x |
| `nn_activation_s16_sigmoid_l1` | `size=7` | 207 | 245 | **223** | 206 | 236 | 220 | 5 | 0.99x |
| `nn_activation_s16_tanh_l0` | `size=9` | 272 | 305 | **289** | 271 | 313 | 290 | 5 | 1.00x |
| `nn_activation_s16_tanh_lm1` | `size=7` | 223 | 231 | **226** | 223 | 233 | 226 | 5 | 1.00x |
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,065 | **216,049** | 216,038 | 216,064 | 216,049 | 5 | 1.00x |
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,067 | **152,055** | 152,038 | 152,068 | 152,055 | 5 | 1.00x |

### pad_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pad_s8_1` | `in=2x2x2` | 563 | 579 | **567** | 564 | 584 | 568 | 5 | 1.00x |
| `pad_s8_2` | `in=2x2x2` | 434 | 487 | **452** | 433 | 468 | 445 | 5 | 0.98x |
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 52,844 | 52,881 | **52,857** | 52,843 | 52,878 | 52,856 | 5 | 1.00x |

### relu_q7, relu_q15, relu6_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu_q7_basic` | `size=8` | 31 | 34 | **33** | 62 | 67 | 64 | 5 | **1.94x** |
| `relu_q7_tail` | `size=5` | 27 | 36 | **30** | 39 | 64 | 48 | 5 | **1.60x** |
| `relu_q15_basic` | `size=8` | 44 | 57 | **50** | 61 | 67 | 64 | 5 | **1.28x** |
| `relu_q15_tail` | `size=3` | 26 | 26 | **26** | 26 | 41 | 36 | 5 | **1.38x** |
| `relu6_s8_basic` | `size=10` | 49 | 54 | **53** | 90 | 104 | 95 | 5 | **1.79x** |
| `relu6_s8_tail` | `size=5` | 34 | 39 | **36** | 50 | 64 | 60 | 5 | **1.67x** |
| `relu_q7_typical` | `size=8000` | 10,021 | 10,033 | **10,025** | 48,014 | 48,043 | 48,022 | 5 | **4.79x** |
| `relu_q15_typical` | `size=8000` | 20,021 | 20,038 | **20,026** | 48,013 | 48,023 | 48,017 | 5 | **2.40x** |
| `relu6_s8_typical` | `size=8000` | 12,023 | 12,038 | **12,027** | 64,017 | 64,027 | 64,020 | 5 | **5.32x** |

### reverse_transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reverse_transpose_conv_s8_reverse_transpose_conv_1` | `in=3x5x32 filt=2x2 stride=1x1 out=3x5x2` | 18,569 | 18,776 | **18,637** | 37,450 | 37,647 | 37,504 | 5 | **2.01x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_2` | `in=2x1x17 filt=1x1 stride=2x2 out=4x2x5` | 5,060 | 5,126 | **5,074** | 7,389 | 7,467 | 7,420 | 5 | **1.46x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_3` | `in=2x2x17 filt=2x2 stride=1x2 out=2x4x17` | 24,779 | 24,925 | **24,835** | 45,294 | 45,400 | 45,319 | 5 | **1.82x** |
| `reverse_transpose_conv_s8_reverse_transpose_conv_4` | `in=2x2x1 filt=3x3 stride=2x1 out=5x4x1` | 4,503 | 4,555 | **4,523** | 5,113 | 5,173 | 5,135 | 5 | **1.14x** |
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,811 | 958,906 | **958,853** | 2,704,269 | 2,704,317 | 2,704,279 | 5 | **2.82x** |

### softmax_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s16` | `rows=3 cols=10` | 1,769 | 1,877 | **1,798** | 1,990 | 2,106 | 2,021 | 5 | **1.12x** |
| `softmax_s8_s16` | `rows=2 cols=12` | 11,524 | 11,775 | **11,581** | 13,146 | 13,397 | 13,205 | 5 | **1.14x** |
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,156 | **52,140** | 59,132 | 59,165 | 59,147 | 5 | **1.13x** |
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,228 | 441,344 | **441,305** | 511,623 | 512,018 | 511,841 | 5 | **1.16x** |

### softmax_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s8` | `rows=2 cols=5` | 4,999 | 5,160 | **5,036** | 5,604 | 5,807 | 5,651 | 5 | **1.12x** |
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,948 | 459,041 | **458,977** | 529,374 | 529,511 | 529,408 | 5 | **1.15x** |

### svdf_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_s8_svdf_int8` | `in=20 feat=12 time=2 rank=1` | 4,070 | 4,154 | **4,100** | 4,595 | 4,646 | 4,619 | 5 | **1.13x** |
| `svdf_s8_svdf_int8_2` | `in=40 feat=26 time=3 rank=2` | 24,809 | 24,896 | **24,832** | 38,336 | 38,439 | 38,363 | 5 | **1.54x** |
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,778 | 70,810 | **70,784** | 112,873 | 112,916 | 112,885 | 5 | **1.59x** |

### svdf_state_s16_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_state_s16_s8_svdf` | `in=3 feat=24 time=8 rank=8` | 17,547 | 17,749 | **17,599** | 17,986 | 18,133 | 18,018 | 5 | 1.02x |
| `svdf_state_s16_s8_svdf_1` | `in=7 feat=5 time=2 rank=1` | 5,583 | 5,706 | **5,618** | 5,181 | 5,307 | 5,217 | 5 | 0.93x |
| `svdf_state_s16_s8_svdf_2` | `in=7 feat=10 time=2 rank=2` | 8,194 | 8,273 | **8,216** | 8,005 | 8,068 | 8,024 | 5 | 0.98x |
| `svdf_state_s16_s8_svdf_3` | `in=20 feat=12 time=2 rank=1` | 4,939 | 5,059 | **4,973** | 4,740 | 4,798 | 4,764 | 5 | 0.96x |
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,366 | 75,421 | **75,379** | 117,677 | 117,737 | 117,694 | 5 | **1.56x** |

### transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_conv_s8_transpose_conv_1` | `in=9x9x9 filt=6x6 stride=2x2 out=18x18x3` | 552,982 | 553,080 | **553,011** | 851,018 | 851,091 | 851,041 | 5 | **1.54x** |
| `transpose_conv_s8_transpose_conv_2` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,388 | 285,490 | **285,417** | 411,570 | 411,681 | 411,603 | 5 | **1.44x** |
| `transpose_conv_s8_transpose_conv_3` | `in=1x7x7 filt=5x1 stride=2x5 out=2x35x5` | 137,837 | 137,863 | **137,849** | 147,245 | 147,276 | 147,262 | 5 | **1.07x** |
| `transpose_conv_s8_transpose_conv_4` | `in=1x7x32 filt=3x3 stride=3x1 out=3x9x5` | 101,224 | 101,284 | **101,240** | 224,760 | 224,818 | 224,773 | 5 | **2.22x** |
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,393 | 285,437 | **285,406** | 411,533 | 411,623 | 411,554 | 5 | **1.44x** |

### transpose_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `default` | `size=792 ndim=4` | 3,787 | 3,830 | **3,800** | 3,787 | 3,833 | 3,801 | 5 | 1.00x |
| `wchn` | `size=756 ndim=4` | 3,643 | 3,660 | **3,646** | 3,643 | 3,657 | 3,645 | 5 | 1.00x |
| `nchw` | `size=2052 ndim=4` | 9,787 | 9,806 | **9,791** | 9,787 | 9,810 | 9,791 | 5 | 1.00x |
| `chwn` | `size=4080 ndim=4` | 19,069 | 19,086 | **19,073** | 19,069 | 19,091 | 19,074 | 5 | 1.00x |
| `matrix` | `size=100 ndim=2` | 486 | 531 | **513** | 486 | 533 | 513 | 5 | 1.00x |
| `ncwh` | `size=540 ndim=4` | 3,133 | 3,145 | **3,135** | 3,133 | 3,152 | 3,136 | 5 | 1.00x |
| `nwhc` | `size=3648 ndim=4` | 19,166 | 19,171 | **19,167** | 19,164 | 19,169 | 19,166 | 5 | 1.00x |
| `3dim` | `size=400 ndim=3` | 1,956 | 1,995 | **1,974** | 1,956 | 1,994 | 1,973 | 5 | 1.00x |
| `3dim2` | `size=400 ndim=3` | 1,959 | 1,976 | **1,963** | 1,956 | 1,977 | 1,961 | 5 | 1.00x |
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,419 | **33,414** | 33,410 | 33,421 | 33,415 | 5 | 1.00x |
---

## 4. Statistics

- Total per-operator cases (DSP + NoDSP paired): **199**
- Accelerated (>1.0x): **170**
- Non-accelerated (≤1.0x): **29**
- Average speedup (incl. non-accelerated): **1.63x**
- Average speedup of accelerated cases: **1.74x**
- Max speedup: `relu6_s8_typical` **5.32x**
- Min speedup: `svdf_state_s16_s8_svdf_1` **0.93x**
- End-to-end (`ds_cnn_s_s8_inference`): **2.22x**

---

