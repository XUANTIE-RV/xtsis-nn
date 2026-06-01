# xtsis-nn Benchmark — Typical-Shape Data

## 1. Test Environment

| Item | Value |
|---|---|
| Board | D133CBS (ArtInChip) |
| CPU | E907 RISC-V, 480 MHz |
| DSP extension | P extension (zpn0p9) |
| Compiler | riscv64-unknown-elf-gcc 14.3.0 |
| Optimization level | -Ofast |
| Iterations | 5 (1 warmup + 5 measured) |
| Timing | rdcycle instruction (cycle-accurate) |

---

## 2. End-to-End Inference (DS-CNN-S)

| Case | Mode | Min | Max | Avg | Iter | Latency @480 MHz |
|---|---|---:|---:|---:|---:|---:|
| `ds_cnn_s_s8_inference` | DSP enabled | 4,744,188 | 4,744,365 | **4,744,241** | 5 | **9.884 ms** |
| `ds_cnn_s_s8_inference` | DSP disabled | 10,461,453 | 10,461,677 | 10,461,580 | 5 | 21.795 ms |

**End-to-end speedup (No-DSP avg / DSP avg): 2.21x**

---

## 3. Per-Operator Typical-Shape Data (grouped by operator)

One section per operator, showing only the operator's `_typical` case. DSP and No-DSP data side by side.

### avgpool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,773 | 23,916 | **23,810** | 46,238 | 46,259 | 46,245 | 5 | **1.94x** |

### avgpool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,538 | 28,618 | **28,563** | 44,453 | 44,494 | 44,461 | 5 | **1.56x** |

### batch_matmul_s8 and s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,348 | **378,296** | 733,691 | 733,753 | 733,709 | 5 | **1.94x** |

### concatenation_s8 (w/x/y/z)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,593 | 40,668 | **40,615** | 40,594 | 40,672 | 40,617 | 5 | 1.00x |

### convolve_1x1_s8_fast

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 553,602 | 553,656 | **553,620** | 1,570,710 | 1,570,756 | 1,570,729 | 5 | **2.84x** |

### convolve_1_x_n_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 5,249,400 | 5,249,537 | **5,249,471** | 14,193,229 | 14,195,171 | 14,194,383 | 5 | **2.70x** |

### convolve_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,520 | 2,819,270 | **2,818,849** | 3,443,156 | 3,443,459 | 3,443,230 | 5 | **1.22x** |

### convolve_s4 (and 1x1_s4_fast)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,281 | 946,371 | **946,311** | 1,320,178 | 1,320,279 | 1,320,200 | 5 | **1.40x** |

### convolve_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,036 | 645,243 | **645,131** | 1,278,213 | 1,278,260 | 1,278,224 | 5 | **1.98x** |

### depthwise_conv_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,476,801 | 1,477,432 | **1,477,288** | 2,479,182 | 2,479,219 | 2,479,191 | 5 | **1.68x** |

### depthwise_conv_s4 (and _opt)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,713 | 759,832 | **759,764** | 1,116,511 | 1,116,766 | 1,116,614 | 5 | **1.47x** |

### depthwise_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,922 | 446,208 | **445,981** | 695,193 | 695,303 | 695,215 | 5 | **1.56x** |

### elementwise_add_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s16_typical` | `size=8000` | 395,089 | 395,219 | **395,119** | 525,292 | 525,399 | 525,315 | 5 | **1.33x** |

### elementwise_add_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s8_typical` | `size=8000` | 434,131 | 434,197 | **434,145** | 552,112 | 552,180 | 552,127 | 5 | **1.27x** |

### elementwise_mul_s16 (and variants)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s16_typical` | `size=8000` | 144,779 | 145,067 | **144,926** | 216,738 | 216,999 | 216,851 | 5 | **1.50x** |

### elementwise_mul_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s8_typical` | `size=8000` | 178,084 | 178,161 | **178,101** | 240,123 | 240,154 | 240,130 | 5 | **1.35x** |

### fully_connected_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,653 | **56,556** | 183,342 | 183,531 | 183,384 | 5 | **3.24x** |

### fully_connected_s4

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,675 | **55,642** | 68,264 | 68,322 | 68,285 | 5 | **1.23x** |

### fully_connected_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,558 | **24,506** | 57,381 | 57,477 | 57,401 | 5 | **2.34x** |

### lstm_unidirectional_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 462,451 | 462,628 | **462,508** | 1,059,717 | 1,059,917 | 1,059,764 | 5 | **2.29x** |

### lstm_unidirectional_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 230,065 | 230,121 | **230,078** | 416,444 | 416,494 | 416,457 | 5 | **1.81x** |

### maximum_s8 and minimum_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `maximum_typical` | `out=8000` | 14,330 | 14,408 | **14,350** | 72,277 | 72,332 | 72,290 | 5 | **5.04x** |
| `minimum_typical` | `out=8000` | 14,316 | 14,375 | **14,341** | 72,273 | 72,321 | 72,287 | 5 | **5.04x** |

### max_pool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 256,320 | 256,450 | **256,376** | 435,616 | 436,330 | 435,780 | 5 | **1.70x** |

### max_pool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 263,186 | 263,933 | **263,342** | 329,904 | 330,564 | 330,042 | 5 | **1.25x** |

### nn_activation_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,125 | **216,081** | 216,038 | 216,128 | 216,083 | 5 | 1.00x |
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,199 | **152,113** | 152,038 | 152,199 | 152,113 | 5 | 1.00x |

### pad_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 53,015 | 53,062 | **53,026** | 53,015 | 53,057 | 53,025 | 5 | 1.00x |

### relu_q7, relu_q15, relu6_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu_q7_typical` | `size=8000` | 10,021 | 10,055 | **10,030** | 48,013 | 48,037 | 48,018 | 5 | **4.79x** |
| `relu_q15_typical` | `size=8000` | 20,021 | 20,062 | **20,031** | 48,012 | 48,046 | 48,019 | 5 | **2.40x** |
| `relu6_s8_typical` | `size=8000` | 12,023 | 12,061 | **12,032** | 64,017 | 64,046 | 64,023 | 5 | **5.32x** |

### reverse_transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,617 | 958,651 | **958,632** | 2,704,377 | 2,704,443 | 2,704,395 | 5 | **2.82x** |

### softmax_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,173 | **52,142** | 59,132 | 59,203 | 59,153 | 5 | **1.13x** |
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,275 | 441,333 | **441,310** | 511,625 | 511,707 | 511,647 | 5 | **1.16x** |

### softmax_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,959 | 459,063 | **458,987** | 529,385 | 529,524 | 529,418 | 5 | **1.15x** |

### svdf_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,813 | 70,941 | **70,838** | 112,869 | 112,987 | 112,904 | 5 | **1.59x** |

### svdf_state_s16_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,324 | 75,483 | **75,359** | 117,667 | 117,829 | 117,704 | 5 | **1.56x** |

### transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,395 | 285,480 | **285,413** | 411,488 | 411,581 | 411,511 | 5 | **1.44x** |

### transpose_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,461 | **33,423** | 33,410 | 33,458 | 33,422 | 5 | 1.00x |

---

## 4. Typical-Shape Summary (sorted by speedup descending, 39 items)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu6_s8_typical` | `size=8000` | 12,023 | 12,061 | **12,032** | 64,017 | 64,046 | 64,023 | 5 | **5.32x** |
| `minimum_typical` | `out=8000` | 14,316 | 14,375 | **14,341** | 72,273 | 72,321 | 72,287 | 5 | **5.04x** |
| `maximum_typical` | `out=8000` | 14,330 | 14,408 | **14,350** | 72,277 | 72,332 | 72,290 | 5 | **5.04x** |
| `relu_q7_typical` | `size=8000` | 10,021 | 10,055 | **10,030** | 48,013 | 48,037 | 48,018 | 5 | **4.79x** |
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,653 | **56,556** | 183,342 | 183,531 | 183,384 | 5 | **3.24x** |
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 553,602 | 553,656 | **553,620** | 1,570,710 | 1,570,756 | 1,570,729 | 5 | **2.84x** |
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,617 | 958,651 | **958,632** | 2,704,377 | 2,704,443 | 2,704,395 | 5 | **2.82x** |
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 5,249,400 | 5,249,537 | **5,249,471** | 14,193,229 | 14,195,171 | 14,194,383 | 5 | **2.70x** |
| `relu_q15_typical` | `size=8000` | 20,021 | 20,062 | **20,031** | 48,012 | 48,046 | 48,019 | 5 | **2.40x** |
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,558 | **24,506** | 57,381 | 57,477 | 57,401 | 5 | **2.34x** |
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 462,451 | 462,628 | **462,508** | 1,059,717 | 1,059,917 | 1,059,764 | 5 | **2.29x** |
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,036 | 645,243 | **645,131** | 1,278,213 | 1,278,260 | 1,278,224 | 5 | **1.98x** |
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,773 | 23,916 | **23,810** | 46,238 | 46,259 | 46,245 | 5 | **1.94x** |
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,348 | **378,296** | 733,691 | 733,753 | 733,709 | 5 | **1.94x** |
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 230,065 | 230,121 | **230,078** | 416,444 | 416,494 | 416,457 | 5 | **1.81x** |
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 256,320 | 256,450 | **256,376** | 435,616 | 436,330 | 435,780 | 5 | **1.70x** |
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,476,801 | 1,477,432 | **1,477,288** | 2,479,182 | 2,479,219 | 2,479,191 | 5 | **1.68x** |
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,813 | 70,941 | **70,838** | 112,869 | 112,987 | 112,904 | 5 | **1.59x** |
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,324 | 75,483 | **75,359** | 117,667 | 117,829 | 117,704 | 5 | **1.56x** |
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,922 | 446,208 | **445,981** | 695,193 | 695,303 | 695,215 | 5 | **1.56x** |
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,538 | 28,618 | **28,563** | 44,453 | 44,494 | 44,461 | 5 | **1.56x** |
| `elementwise_mul_s16_typical` | `size=8000` | 144,779 | 145,067 | **144,926** | 216,738 | 216,999 | 216,851 | 5 | **1.50x** |
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,713 | 759,832 | **759,764** | 1,116,511 | 1,116,766 | 1,116,614 | 5 | **1.47x** |
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,395 | 285,480 | **285,413** | 411,488 | 411,581 | 411,511 | 5 | **1.44x** |
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,281 | 946,371 | **946,311** | 1,320,178 | 1,320,279 | 1,320,200 | 5 | **1.40x** |
| `elementwise_mul_s8_typical` | `size=8000` | 178,084 | 178,161 | **178,101** | 240,123 | 240,154 | 240,130 | 5 | **1.35x** |
| `elementwise_add_s16_typical` | `size=8000` | 395,089 | 395,219 | **395,119** | 525,292 | 525,399 | 525,315 | 5 | **1.33x** |
| `elementwise_add_s8_typical` | `size=8000` | 434,131 | 434,197 | **434,145** | 552,112 | 552,180 | 552,127 | 5 | **1.27x** |
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 263,186 | 263,933 | **263,342** | 329,904 | 330,564 | 330,042 | 5 | **1.25x** |
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,675 | **55,642** | 68,264 | 68,322 | 68,285 | 5 | **1.23x** |
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,520 | 2,819,270 | **2,818,849** | 3,443,156 | 3,443,459 | 3,443,230 | 5 | **1.22x** |
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,275 | 441,333 | **441,310** | 511,625 | 511,707 | 511,647 | 5 | **1.16x** |
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,959 | 459,063 | **458,987** | 529,385 | 529,524 | 529,418 | 5 | **1.15x** |
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,173 | **52,142** | 59,132 | 59,203 | 59,153 | 5 | **1.13x** |
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,593 | 40,668 | **40,615** | 40,594 | 40,672 | 40,617 | 5 | 1.00x |
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,125 | **216,081** | 216,038 | 216,128 | 216,083 | 5 | 1.00x |
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,199 | **152,113** | 152,038 | 152,199 | 152,113 | 5 | 1.00x |
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 53,015 | 53,062 | **53,026** | 53,015 | 53,057 | 53,025 | 5 | 1.00x |
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,461 | **33,423** | 33,410 | 33,458 | 33,422 | 5 | 1.00x |

---

## 5. Statistics

- Total typical-shape cases: **39**
- Accelerated (>1.0x): **34**
- Non-accelerated (≤1.0x): **5**
- Average speedup of accelerated cases: **2.15x**
- Max speedup: `relu6_s8_typical` **5.32x**
- End-to-end (`ds_cnn_s_s8_inference`): **2.21x**
