# xtsis-nn Benchmark — R1S3P5 FPGA Typical-Shape Data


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

## 3. Per-Operator Typical-Shape Data (grouped by operator)

One section per operator, showing only the operator's `_typical` case. DSP and No-DSP data side by side.

### avgpool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,780 | 23,897 | **23,812** | 46,235 | 46,245 | 46,238 | 5 | **1.94x** |

### avgpool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,557 | 28,612 | **28,576** | 44,453 | 44,470 | 44,459 | 5 | **1.56x** |

### batch_matmul_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,328 | **378,294** | 726,779 | 726,827 | 726,795 | 5 | **1.92x** |

### concatenation_s8_z

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,263 | 40,296 | **40,277** | 40,263 | 40,289 | 40,276 | 5 | 1.00x |

### convolve_1x1_s8_fast

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 547,650 | 547,684 | **547,665** | 1,570,710 | 1,570,847 | 1,570,748 | 5 | **2.87x** |

### convolve_1_x_n_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 4,529,429 | 4,529,955 | **4,529,649** | 13,412,243 | 13,415,928 | 13,413,720 | 5 | **2.96x** |

### convolve_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,714 | 2,819,247 | **2,818,959** | 3,443,142 | 3,443,326 | 3,443,207 | 5 | **1.22x** |

### convolve_s4

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,430 | 946,497 | **946,481** | 1,319,567 | 1,319,635 | 1,319,588 | 5 | **1.39x** |

### convolve_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,129 | 645,225 | **645,204** | 1,278,370 | 1,278,413 | 1,278,380 | 5 | **1.98x** |

### depthwise_conv_fast_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,471,005 | 1,471,565 | **1,471,349** | 2,476,630 | 2,476,642 | 2,476,632 | 5 | **1.68x** |

### depthwise_conv_s4_opt

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,686 | 759,762 | **759,709** | 1,116,444 | 1,116,501 | 1,116,466 | 5 | **1.47x** |

### depthwise_conv_s8_kernel_3x3

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,714 | 445,954 | **445,765** | 695,197 | 695,250 | 695,215 | 5 | **1.56x** |

### elementwise_add_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s16_typical` | `size=8000` | 398,730 | 398,825 | **398,763** | 524,390 | 524,423 | 524,397 | 5 | **1.32x** |

### elementwise_add_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s8_typical` | `size=8000` | 434,131 | 434,161 | **434,138** | 552,109 | 552,129 | 552,114 | 5 | **1.27x** |

### elementwise_mul_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s16_typical` | `size=8000` | 144,162 | 144,280 | **144,225** | 216,173 | 216,258 | 216,214 | 5 | **1.50x** |

### elementwise_mul_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s8_typical` | `size=8000` | 178,084 | 178,112 | **178,091** | 240,062 | 240,073 | 240,065 | 5 | **1.35x** |

### fully_connected_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,591 | **56,545** | 183,349 | 183,408 | 183,363 | 5 | **3.24x** |

### fully_connected_s4

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,654 | **55,639** | 68,216 | 68,255 | 68,234 | 5 | **1.23x** |

### fully_connected_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,537 | **24,503** | 57,387 | 57,432 | 57,396 | 5 | **2.34x** |

### lstm_unidirectional_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 462,332 | 462,529 | **462,384** | 1,059,571 | 1,060,483 | 1,059,762 | 5 | **2.29x** |

### lstm_unidirectional_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 229,727 | 229,751 | **229,735** | 416,437 | 416,457 | 416,444 | 5 | **1.81x** |

### maximum

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `maximum_typical` | `out=8000` | 14,164 | 14,190 | **14,174** | 72,129 | 72,153 | 72,136 | 5 | **5.09x** |

### minimum

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `minimum_typical` | `out=8000` | 14,129 | 14,184 | **14,163** | 72,111 | 72,127 | 72,116 | 5 | **5.09x** |

### max_pool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 191,644 | 191,698 | **191,665** | 368,493 | 368,640 | 368,533 | 5 | **1.92x** |

### max_pool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 261,599 | 261,626 | **261,606** | 327,710 | 327,826 | 327,736 | 5 | **1.25x** |

### nn_activation_s16_sigmoid

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,065 | **216,049** | 216,038 | 216,064 | 216,049 | 5 | 1.00x |

### nn_activation_s16_tanh

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,067 | **152,055** | 152,038 | 152,068 | 152,055 | 5 | 1.00x |

### pad_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 52,844 | 52,881 | **52,857** | 52,843 | 52,878 | 52,856 | 5 | 1.00x |

### relu_q7

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu_q7_typical` | `size=8000` | 10,021 | 10,033 | **10,025** | 48,014 | 48,043 | 48,022 | 5 | **4.79x** |

### relu_q15

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu_q15_typical` | `size=8000` | 20,021 | 20,038 | **20,026** | 48,013 | 48,023 | 48,017 | 5 | **2.40x** |

### relu6_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu6_s8_typical` | `size=8000` | 12,023 | 12,038 | **12,027** | 64,017 | 64,027 | 64,020 | 5 | **5.32x** |

### reverse_transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,811 | 958,906 | **958,853** | 2,704,269 | 2,704,317 | 2,704,279 | 5 | **2.82x** |

### softmax_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,156 | **52,140** | 59,132 | 59,165 | 59,147 | 5 | **1.13x** |

### softmax_s8_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,228 | 441,344 | **441,305** | 511,623 | 512,018 | 511,841 | 5 | **1.16x** |

### softmax_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,948 | 459,041 | **458,977** | 529,374 | 529,511 | 529,408 | 5 | **1.15x** |

### svdf_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,778 | 70,810 | **70,784** | 112,873 | 112,916 | 112,885 | 5 | **1.59x** |

### svdf_state_s16_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,366 | 75,421 | **75,379** | 117,677 | 117,737 | 117,694 | 5 | **1.56x** |

### transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,393 | 285,437 | **285,406** | 411,533 | 411,623 | 411,554 | 5 | **1.44x** |

### transpose_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,419 | **33,414** | 33,410 | 33,421 | 33,415 | 5 | 1.00x |

## 4. Typical-Shape Summary (sorted by speedup descending, 39 items)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu6_s8_typical` | `size=8000` | 12,023 | 12,038 | **12,027** | 64,017 | 64,027 | 64,020 | 5 | **5.32x** |
| `minimum_typical` | `out=8000` | 14,129 | 14,184 | **14,163** | 72,111 | 72,127 | 72,116 | 5 | **5.09x** |
| `maximum_typical` | `out=8000` | 14,164 | 14,190 | **14,174** | 72,129 | 72,153 | 72,136 | 5 | **5.09x** |
| `relu_q7_typical` | `size=8000` | 10,021 | 10,033 | **10,025** | 48,014 | 48,043 | 48,022 | 5 | **4.79x** |
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,591 | **56,545** | 183,349 | 183,408 | 183,363 | 5 | **3.24x** |
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 4,529,429 | 4,529,955 | **4,529,649** | 13,412,243 | 13,415,928 | 13,413,720 | 5 | **2.96x** |
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 547,650 | 547,684 | **547,665** | 1,570,710 | 1,570,847 | 1,570,748 | 5 | **2.87x** |
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,811 | 958,906 | **958,853** | 2,704,269 | 2,704,317 | 2,704,279 | 5 | **2.82x** |
| `relu_q15_typical` | `size=8000` | 20,021 | 20,038 | **20,026** | 48,013 | 48,023 | 48,017 | 5 | **2.40x** |
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,537 | **24,503** | 57,387 | 57,432 | 57,396 | 5 | **2.34x** |
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 462,332 | 462,529 | **462,384** | 1,059,571 | 1,060,483 | 1,059,762 | 5 | **2.29x** |
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,129 | 645,225 | **645,204** | 1,278,370 | 1,278,413 | 1,278,380 | 5 | **1.98x** |
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,780 | 23,897 | **23,812** | 46,235 | 46,245 | 46,238 | 5 | **1.94x** |
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 191,644 | 191,698 | **191,665** | 368,493 | 368,640 | 368,533 | 5 | **1.92x** |
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,328 | **378,294** | 726,779 | 726,827 | 726,795 | 5 | **1.92x** |
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 229,727 | 229,751 | **229,735** | 416,437 | 416,457 | 416,444 | 5 | **1.81x** |
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,471,005 | 1,471,565 | **1,471,349** | 2,476,630 | 2,476,642 | 2,476,632 | 5 | **1.68x** |
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,778 | 70,810 | **70,784** | 112,873 | 112,916 | 112,885 | 5 | **1.59x** |
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,366 | 75,421 | **75,379** | 117,677 | 117,737 | 117,694 | 5 | **1.56x** |
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,714 | 445,954 | **445,765** | 695,197 | 695,250 | 695,215 | 5 | **1.56x** |
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,557 | 28,612 | **28,576** | 44,453 | 44,470 | 44,459 | 5 | **1.56x** |
| `elementwise_mul_s16_typical` | `size=8000` | 144,162 | 144,280 | **144,225** | 216,173 | 216,258 | 216,214 | 5 | **1.50x** |
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,686 | 759,762 | **759,709** | 1,116,444 | 1,116,501 | 1,116,466 | 5 | **1.47x** |
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,393 | 285,437 | **285,406** | 411,533 | 411,623 | 411,554 | 5 | **1.44x** |
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,430 | 946,497 | **946,481** | 1,319,567 | 1,319,635 | 1,319,588 | 5 | **1.39x** |
| `elementwise_mul_s8_typical` | `size=8000` | 178,084 | 178,112 | **178,091** | 240,062 | 240,073 | 240,065 | 5 | **1.35x** |
| `elementwise_add_s16_typical` | `size=8000` | 398,730 | 398,825 | **398,763** | 524,390 | 524,423 | 524,397 | 5 | **1.32x** |
| `elementwise_add_s8_typical` | `size=8000` | 434,131 | 434,161 | **434,138** | 552,109 | 552,129 | 552,114 | 5 | **1.27x** |
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 261,599 | 261,626 | **261,606** | 327,710 | 327,826 | 327,736 | 5 | **1.25x** |
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,654 | **55,639** | 68,216 | 68,255 | 68,234 | 5 | **1.23x** |
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,714 | 2,819,247 | **2,818,959** | 3,443,142 | 3,443,326 | 3,443,207 | 5 | **1.22x** |
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,228 | 441,344 | **441,305** | 511,623 | 512,018 | 511,841 | 5 | **1.16x** |
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,948 | 459,041 | **458,977** | 529,374 | 529,511 | 529,408 | 5 | **1.15x** |
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,156 | **52,140** | 59,132 | 59,165 | 59,147 | 5 | **1.13x** |
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,419 | **33,414** | 33,410 | 33,421 | 33,415 | 5 | 1.00x |
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,065 | **216,049** | 216,038 | 216,064 | 216,049 | 5 | 1.00x |
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,067 | **152,055** | 152,038 | 152,068 | 152,055 | 5 | 1.00x |
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 52,844 | 52,881 | **52,857** | 52,843 | 52,878 | 52,856 | 5 | 1.00x |
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,263 | 40,296 | **40,277** | 40,263 | 40,289 | 40,276 | 5 | 1.00x |

---

## 5. Statistics

- Total typical-shape cases: **39**
- Accelerated (>1.0x): **34**
- Non-accelerated (≤1.0x): **5**
- Average speedup of accelerated cases: **2.17x**
- Max speedup: `relu6_s8_typical` **5.32x**
- End-to-end (`ds_cnn_s_s8_inference`): **2.22x**
