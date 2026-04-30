# CMSIS-NN Benchmark — 典型形态测试数据（Typical）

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

## 三、单算子典型形态数据（按算子分节）

每个算子一节，仅展示该算子的 `_typical` 用例。DSP 与 No-DSP 数据并排。

### avgpool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 58,880 | 58,916 | **58,889** | 46,238 | 46,256 | 46,245 | 5 | **0.79x** |

### avgpool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,538 | 28,619 | **28,564** | 44,453 | 44,495 | 44,461 | 5 | **1.56x** |

### batch_matmul_s8 and s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,348 | **378,296** | 733,691 | 733,753 | 733,709 | 5 | **1.94x** |

### concatenation_s8 (w/x/y/z)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,593 | 40,668 | **40,615** | 40,594 | 40,675 | 40,617 | 5 | 1.00x |

### convolve_1x1_s8_fast

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 553,602 | 553,656 | **553,620** | 1,570,710 | 1,570,757 | 1,570,729 | 5 | **2.84x** |

### convolve_1_x_n_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 5,249,959 | 5,250,245 | **5,250,046** | 14,193,722 | 14,195,564 | 14,194,800 | 5 | **2.70x** |

### convolve_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,520 | 2,819,273 | **2,818,850** | 3,443,156 | 3,443,457 | 3,443,229 | 5 | **1.22x** |

### convolve_s4 (and 1x1_s4_fast)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,281 | 946,370 | **946,311** | 1,320,178 | 1,320,280 | 1,320,200 | 5 | **1.40x** |

### convolve_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,036 | 645,243 | **645,131** | 1,278,213 | 1,278,261 | 1,278,224 | 5 | **1.98x** |

### depthwise_conv_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,476,791 | 1,477,492 | **1,477,172** | 2,479,178 | 2,479,210 | 2,479,189 | 5 | **1.68x** |

### depthwise_conv_s4 (and _opt)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,713 | 759,832 | **759,764** | 1,116,533 | 1,116,768 | 1,116,624 | 5 | **1.47x** |

### depthwise_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,922 | 446,205 | **445,980** | 695,193 | 695,302 | 695,216 | 5 | **1.56x** |

### elementwise_add_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s16_typical` | `size=8000` | 457,015 | 457,231 | **457,129** | 601,427 | 601,580 | 601,513 | 5 | **1.32x** |

### elementwise_add_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s8_typical` | `size=8000` | 452,131 | 452,197 | **452,145** | 552,110 | 552,178 | 552,125 | 5 | **1.22x** |

### elementwise_mul_s16 (and variants)

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s16_typical` | `size=8000` | 216,050 | 216,075 | **216,061** | 291,927 | 292,061 | 292,009 | 5 | **1.35x** |

### elementwise_mul_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s8_typical` | `size=8000` | 192,088 | 192,163 | **192,104** | 240,124 | 240,154 | 240,131 | 5 | **1.25x** |

### fully_connected_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,653 | **56,556** | 183,342 | 183,536 | 183,385 | 5 | **3.24x** |

### fully_connected_s4

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,673 | **55,641** | 68,264 | 68,322 | 68,285 | 5 | **1.23x** |

### fully_connected_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,557 | **24,506** | 57,381 | 57,477 | 57,401 | 5 | **2.34x** |

### lstm_unidirectional_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 465,385 | 465,551 | **465,437** | 1,063,359 | 1,063,649 | 1,063,422 | 5 | **2.28x** |

### lstm_unidirectional_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 232,543 | 232,602 | **232,557** | 418,756 | 418,798 | 418,767 | 5 | **1.80x** |

### maximum_s8 and minimum_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `maximum_typical` | `out=8000` | 72,274 | 72,361 | **72,295** | 72,273 | 72,324 | 72,286 | 5 | 1.00x |
| `minimum_typical` | `out=8000` | 72,273 | 72,312 | **72,284** | 72,275 | 72,324 | 72,288 | 5 | 1.00x |

### max_pool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 515,507 | 515,586 | **515,535** | 538,689 | 539,998 | 538,962 | 5 | 1.05x |

### max_pool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 308,342 | 308,981 | **308,475** | 379,196 | 379,716 | 379,306 | 5 | **1.23x** |

### nn_activation_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,125 | **216,082** | 216,038 | 216,128 | 216,083 | 5 | 1.00x |
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,199 | **152,113** | 152,038 | 152,199 | 152,113 | 5 | 1.00x |

### pad_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 53,015 | 53,062 | **53,026** | 53,012 | 53,059 | 53,025 | 5 | 1.00x |

### relu_q7, relu_q15, relu6_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu_q7_typical` | `size=8000` | 28,023 | 28,091 | **28,038** | 48,013 | 48,037 | 48,018 | 5 | **1.71x** |
| `relu6_s8_typical` | `size=8000` | 28,025 | 28,032 | **28,028** | 64,017 | 64,025 | 64,019 | 5 | **2.28x** |

### reverse_transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,617 | 958,651 | **958,632** | 2,704,377 | 2,704,443 | 2,704,395 | 5 | **2.82x** |

### softmax_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,173 | **52,142** | 59,132 | 59,203 | 59,153 | 5 | **1.13x** |
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,275 | 441,333 | **441,310** | 511,625 | 511,708 | 511,647 | 5 | **1.16x** |

### softmax_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,959 | 459,064 | **458,987** | 529,385 | 529,524 | 529,418 | 5 | **1.15x** |

### svdf_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,813 | 70,940 | **70,838** | 112,869 | 112,984 | 112,903 | 5 | **1.59x** |

### svdf_state_s16_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,324 | 75,481 | **75,358** | 117,667 | 117,826 | 117,703 | 5 | **1.56x** |

### transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,395 | 285,480 | **285,413** | 411,488 | 411,581 | 411,511 | 5 | **1.44x** |

### transpose_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,458 | **33,422** | 33,410 | 33,458 | 33,422 | 5 | 1.00x |

---

## 四、典型形态总览表（按加速比降序，共 38 项）

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,653 | **56,556** | 183,342 | 183,536 | 183,385 | 5 | **3.24x** |
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 553,602 | 553,656 | **553,620** | 1,570,710 | 1,570,757 | 1,570,729 | 5 | **2.84x** |
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,617 | 958,651 | **958,632** | 2,704,377 | 2,704,443 | 2,704,395 | 5 | **2.82x** |
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 5,249,959 | 5,250,245 | **5,250,046** | 14,193,722 | 14,195,564 | 14,194,800 | 5 | **2.70x** |
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,557 | **24,506** | 57,381 | 57,477 | 57,401 | 5 | **2.34x** |
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 465,385 | 465,551 | **465,437** | 1,063,359 | 1,063,649 | 1,063,422 | 5 | **2.28x** |
| `relu6_s8_typical` | `size=8000` | 28,025 | 28,032 | **28,028** | 64,017 | 64,025 | 64,019 | 5 | **2.28x** |
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 645,036 | 645,243 | **645,131** | 1,278,213 | 1,278,261 | 1,278,224 | 5 | **1.98x** |
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,348 | **378,296** | 733,691 | 733,753 | 733,709 | 5 | **1.94x** |
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 232,543 | 232,602 | **232,557** | 418,756 | 418,798 | 418,767 | 5 | **1.80x** |
| `relu_q7_typical` | `size=8000` | 28,023 | 28,091 | **28,038** | 48,013 | 48,037 | 48,018 | 5 | **1.71x** |
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,476,791 | 1,477,492 | **1,477,172** | 2,479,178 | 2,479,210 | 2,479,189 | 5 | **1.68x** |
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,813 | 70,940 | **70,838** | 112,869 | 112,984 | 112,903 | 5 | **1.59x** |
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,324 | 75,481 | **75,358** | 117,667 | 117,826 | 117,703 | 5 | **1.56x** |
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,922 | 446,205 | **445,980** | 695,193 | 695,302 | 695,216 | 5 | **1.56x** |
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,538 | 28,619 | **28,564** | 44,453 | 44,495 | 44,461 | 5 | **1.56x** |
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 759,713 | 759,832 | **759,764** | 1,116,533 | 1,116,768 | 1,116,624 | 5 | **1.47x** |
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 285,395 | 285,480 | **285,413** | 411,488 | 411,581 | 411,511 | 5 | **1.44x** |
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,281 | 946,370 | **946,311** | 1,320,178 | 1,320,280 | 1,320,200 | 5 | **1.40x** |
| `elementwise_mul_s16_typical` | `size=8000` | 216,050 | 216,075 | **216,061** | 291,927 | 292,061 | 292,009 | 5 | **1.35x** |
| `elementwise_add_s16_typical` | `size=8000` | 457,015 | 457,231 | **457,129** | 601,427 | 601,580 | 601,513 | 5 | **1.32x** |
| `elementwise_mul_s8_typical` | `size=8000` | 192,088 | 192,163 | **192,104** | 240,124 | 240,154 | 240,131 | 5 | **1.25x** |
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 308,342 | 308,981 | **308,475** | 379,196 | 379,716 | 379,306 | 5 | **1.23x** |
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,673 | **55,641** | 68,264 | 68,322 | 68,285 | 5 | **1.23x** |
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,520 | 2,819,273 | **2,818,850** | 3,443,156 | 3,443,457 | 3,443,229 | 5 | **1.22x** |
| `elementwise_add_s8_typical` | `size=8000` | 452,131 | 452,197 | **452,145** | 552,110 | 552,178 | 552,125 | 5 | **1.22x** |
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,275 | 441,333 | **441,310** | 511,625 | 511,708 | 511,647 | 5 | **1.16x** |
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,959 | 459,064 | **458,987** | 529,385 | 529,524 | 529,418 | 5 | **1.15x** |
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,173 | **52,142** | 59,132 | 59,203 | 59,153 | 5 | **1.13x** |
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 515,507 | 515,586 | **515,535** | 538,689 | 539,998 | 538,962 | 5 | 1.05x |
| `minimum_typical` | `out=8000` | 72,273 | 72,312 | **72,284** | 72,275 | 72,324 | 72,288 | 5 | 1.00x |
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,593 | 40,668 | **40,615** | 40,594 | 40,675 | 40,617 | 5 | 1.00x |
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,125 | **216,082** | 216,038 | 216,128 | 216,083 | 5 | 1.00x |
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,199 | **152,113** | 152,038 | 152,199 | 152,113 | 5 | 1.00x |
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,458 | **33,422** | 33,410 | 33,458 | 33,422 | 5 | 1.00x |
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 53,015 | 53,062 | **53,026** | 53,012 | 53,059 | 53,025 | 5 | 1.00x |
| `maximum_typical` | `out=8000` | 72,274 | 72,361 | **72,295** | 72,273 | 72,324 | 72,286 | 5 | 1.00x |
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 58,880 | 58,916 | **58,889** | 46,238 | 46,256 | 46,245 | 5 | **0.79x** |

---

## 五、统计

- 典型形态 case 总数：**38**
- 加速档（>1.0x）：**33**
- 未加速档（≤1.0x）：**5**
- 加速档平均加速比：**1.65x**
- 最大加速：`fully_connected_s16_typical` **3.24x**
- 倒退最严重：`avgpool_s16_typical` **0.79x**
- 整网（`ds_cnn_s_s8_inference`）：**2.20x**
