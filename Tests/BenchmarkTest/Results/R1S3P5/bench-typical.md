# CMSIS-NN Benchmark — R1S3P5 FPGA 典型形态测试数据（Typical）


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
- 整网（`ds_cnn_s_s8_inference`）：**2.23x**

**整网加速比（No-DSP avg / DSP avg）：2.23x**

---

## 三、单算子典型形态数据（按算子分节）

每个算子一节，仅展示该算子的 `_typical` 用例。DSP 与 No-DSP 数据并排。

### avgpool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,783 | 23,901 | **23,813** | 46,224 | 46,237 | 46,231 | 5 | **1.94x** |

### avgpool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,557 | 28,615 | **28,577** | 44,453 | 44,470 | 44,460 | 5 | **1.56x** |

### batch_matmul_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,328 | **378,294** | 726,779 | 726,827 | 726,795 | 5 | **1.92x** |

### concatenation_s8_z

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,263 | 40,294 | **40,277** | 40,263 | 40,284 | 40,275 | 5 | 1.00x |

### convolve_1x1_s8_fast

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 547,650 | 547,688 | **547,665** | 1,570,710 | 1,570,738 | 1,570,724 | 5 | **2.87x** |

### convolve_1_x_n_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 4,529,994 | 4,530,127 | **4,530,061** | 13,412,243 | 13,415,928 | 13,413,720 | 5 | **2.96x** |

### convolve_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,714 | 2,819,217 | **2,818,938** | 3,443,142 | 3,443,252 | 3,443,193 | 5 | **1.22x** |

### convolve_s4

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,641 | 946,697 | **946,655** | 1,319,567 | 1,319,635 | 1,319,588 | 5 | **1.39x** |

### convolve_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 644,230 | 644,458 | **644,406** | 1,278,370 | 1,278,413 | 1,278,380 | 5 | **1.98x** |

### depthwise_conv_fast_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,471,013 | 1,471,570 | **1,471,353** | 2,476,615 | 2,476,623 | 2,476,616 | 5 | **1.68x** |

### depthwise_conv_s4_opt

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 3,697,600 | 3,697,804 | **3,697,657** | 1,116,235 | 1,116,479 | 1,116,412 | 5 | 0.30x |

### depthwise_conv_s8_kernel_3x3

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,714 | 445,957 | **445,766** | 695,193 | 695,250 | 695,214 | 5 | **1.56x** |

### elementwise_add_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s16_typical` | `size=8000` | 433,307 | 433,587 | **433,433** | 565,354 | 565,434 | 565,391 | 5 | **1.30x** |

### elementwise_add_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_add_s8_typical` | `size=8000` | 452,131 | 452,160 | **452,138** | 552,109 | 552,125 | 552,113 | 5 | **1.22x** |

### elementwise_mul_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s16_typical` | `size=8000` | 192,048 | 192,141 | **192,068** | 266,650 | 266,827 | 266,732 | 5 | **1.39x** |

### elementwise_mul_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `elementwise_mul_s8_typical` | `size=8000` | 192,088 | 192,111 | **192,094** | 240,062 | 240,083 | 240,067 | 5 | **1.25x** |

### fully_connected_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,587 | **56,543** | 183,345 | 183,408 | 183,362 | 5 | **3.24x** |

### fully_connected_s4

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,665 | **55,641** | 68,216 | 68,256 | 68,234 | 5 | **1.23x** |

### fully_connected_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,537 | **24,503** | 57,387 | 57,432 | 57,396 | 5 | **2.34x** |

### lstm_unidirectional_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 465,248 | 465,456 | **465,311** | 1,063,570 | 1,064,256 | 1,063,716 | 5 | **2.29x** |

### lstm_unidirectional_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 232,206 | 232,232 | **232,214** | 418,758 | 418,774 | 418,763 | 5 | **1.80x** |

### maximum

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `maximum_typical` | `out=8000` | 32,063 | 32,089 | **32,073** | 72,144 | 72,168 | 72,151 | 5 | **2.25x** |

### minimum

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `minimum_typical` | `out=8000` | 32,063 | 32,129 | **32,081** | 72,107 | 72,165 | 72,132 | 5 | **2.25x** |

### max_pool_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 295,219 | 295,344 | **295,306** | 465,869 | 467,231 | 466,153 | 5 | **1.58x** |

### max_pool_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 306,285 | 307,016 | **306,436** | 377,052 | 377,796 | 377,205 | 5 | **1.23x** |

### nn_activation_s16_sigmoid

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,060 | **216,048** | 216,038 | 216,061 | 216,048 | 5 | 1.00x |

### nn_activation_s16_tanh

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,071 | **152,056** | 152,038 | 152,071 | 152,056 | 5 | 1.00x |

### pad_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 52,844 | 52,881 | **52,857** | 52,843 | 52,883 | 52,857 | 5 | 1.00x |

### relu_q7

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu_q7_typical` | `size=8000` | 28,023 | 28,042 | **28,030** | 48,014 | 48,052 | 48,024 | 5 | **1.71x** |

### relu6_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu6_s8_typical` | `size=8000` | 28,025 | 28,043 | **28,030** | 64,017 | 64,027 | 64,020 | 5 | **2.28x** |

### reverse_transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,580 | 958,675 | **958,622** | 2,704,269 | 2,704,317 | 2,704,279 | 5 | **2.82x** |

### softmax_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,156 | **52,140** | 59,132 | 59,165 | 59,147 | 5 | **1.13x** |

### softmax_s8_s16

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,228 | 441,344 | **441,305** | 511,623 | 512,018 | 511,841 | 5 | **1.16x** |

### softmax_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,948 | 459,041 | **458,976** | 529,374 | 529,511 | 529,408 | 5 | **1.15x** |

### svdf_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,778 | 70,810 | **70,784** | 112,873 | 112,916 | 112,885 | 5 | **1.59x** |

### svdf_state_s16_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,366 | 75,421 | **75,379** | 117,677 | 117,737 | 117,694 | 5 | **1.56x** |

### transpose_conv_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 2,024,839 | 2,024,881 | **2,024,849** | 411,533 | 411,623 | 411,554 | 5 | 0.20x |

### transpose_s8

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,481 | **33,427** | 33,410 | 33,463 | 33,423 | 5 | 1.00x |

## 四、典型形态总览表（按加速比降序，共 38 项）

| Case | Shape | DSP Min | DSP Max | DSP Avg | No-DSP Min | No-DSP Max | No-DSP Avg | Iter | 加速比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fully_connected_s16_typical` | `in=256 out=64` | 56,522 | 56,587 | **56,543** | 183,345 | 183,408 | 183,362 | 5 | **3.24x** |
| `convolve_1_x_n_s8_typical` | `in=128x1x64 filt=9x1 stride=1x1 out=128x1x64` | 4,529,994 | 4,530,127 | **4,530,061** | 13,412,243 | 13,415,928 | 13,413,720 | 5 | **2.96x** |
| `convolve_1x1_s8_fast_typical` | `in=25x5x64 filt=1x1 stride=1x1 out=25x5x64` | 547,650 | 547,688 | **547,665** | 1,570,710 | 1,570,738 | 1,570,724 | 5 | **2.87x** |
| `reverse_transpose_conv_s8_typical` | `in=5x5x32 filt=4x4 stride=2x2 out=10x10x16` | 958,580 | 958,675 | **958,622** | 2,704,269 | 2,704,317 | 2,704,279 | 5 | **2.82x** |
| `fully_connected_s8_typical` | `in=256 out=64` | 24,490 | 24,537 | **24,503** | 57,387 | 57,432 | 57,396 | 5 | **2.34x** |
| `lstm_unidirectional_s16_typical` | `in=32 hidden=32 steps=10 batch=1` | 465,248 | 465,456 | **465,311** | 1,063,570 | 1,064,256 | 1,063,716 | 5 | **2.29x** |
| `relu6_s8_typical` | `size=8000` | 28,025 | 28,043 | **28,030** | 64,017 | 64,027 | 64,020 | 5 | **2.28x** |
| `maximum_typical` | `out=8000` | 32,063 | 32,089 | **32,073** | 72,144 | 72,168 | 72,151 | 5 | **2.25x** |
| `minimum_typical` | `out=8000` | 32,063 | 32,129 | **32,081** | 72,107 | 72,165 | 72,132 | 5 | **2.25x** |
| `convolve_s8_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 644,230 | 644,458 | **644,406** | 1,278,370 | 1,278,413 | 1,278,380 | 5 | **1.98x** |
| `avgpool_s16_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 23,783 | 23,901 | **23,813** | 46,224 | 46,237 | 46,231 | 5 | **1.94x** |
| `batch_matmul_s8_typical` | `lhs=32x16 rhs=16x24 out=32x24` | 378,273 | 378,328 | **378,294** | 726,779 | 726,827 | 726,795 | 5 | **1.92x** |
| `lstm_unidirectional_s8_typical` | `in=32 hidden=32 steps=10 batch=1` | 232,206 | 232,232 | **232,214** | 418,758 | 418,774 | 418,763 | 5 | **1.80x** |
| `relu_q7_typical` | `size=8000` | 28,023 | 28,042 | **28,030** | 48,014 | 48,052 | 48,024 | 5 | **1.71x** |
| `depthwise_conv_fast_s16_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 1,471,013 | 1,471,570 | **1,471,353** | 2,476,615 | 2,476,623 | 2,476,616 | 5 | **1.68x** |
| `svdf_s8_typical` | `in=64 feat=32 time=4 rank=1` | 70,778 | 70,810 | **70,784** | 112,873 | 112,916 | 112,885 | 5 | **1.59x** |
| `max_pool_s16_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 295,219 | 295,344 | **295,306** | 465,869 | 467,231 | 466,153 | 5 | **1.58x** |
| `avgpool_s8_typical` | `in=25x5x64 filt=25x5 stride=1x1 out=1x1x64` | 28,557 | 28,615 | **28,577** | 44,453 | 44,470 | 44,460 | 5 | **1.56x** |
| `depthwise_conv_s8_kernel_3x3_typical` | `in=25x5x64 filt=3x3 pad=1 stride=1 out=25x5x64` | 445,714 | 445,957 | **445,766** | 695,193 | 695,250 | 695,214 | 5 | **1.56x** |
| `svdf_state_s16_s8_typical` | `in=64 feat=32 time=4 rank=1` | 75,366 | 75,421 | **75,379** | 117,677 | 117,737 | 117,694 | 5 | **1.56x** |
| `convolve_s4_typical` | `in=10x49x1 filt=4x10 stride=2x2 out=5x25x64` | 946,641 | 946,697 | **946,655** | 1,319,567 | 1,319,635 | 1,319,588 | 5 | **1.39x** |
| `elementwise_mul_s16_typical` | `size=8000` | 192,048 | 192,141 | **192,068** | 266,650 | 266,827 | 266,732 | 5 | **1.39x** |
| `elementwise_add_s16_typical` | `size=8000` | 433,307 | 433,587 | **433,433** | 565,354 | 565,434 | 565,391 | 5 | **1.30x** |
| `elementwise_mul_s8_typical` | `size=8000` | 192,088 | 192,111 | **192,094** | 240,062 | 240,083 | 240,067 | 5 | **1.25x** |
| `fully_connected_s4_typical` | `in=256 out=64` | 55,624 | 55,665 | **55,641** | 68,216 | 68,256 | 68,234 | 5 | **1.23x** |
| `max_pool_s8_typical` | `in=28x28x32 filt=2x2 stride=2x2 out=14x14x32` | 306,285 | 307,016 | **306,436** | 377,052 | 377,796 | 377,205 | 5 | **1.23x** |
| `convolve_s16_typical` | `in=25x5x32 filt=3x3 stride=1x1 out=25x5x32` | 2,818,714 | 2,819,217 | **2,818,938** | 3,443,142 | 3,443,252 | 3,443,193 | 5 | **1.22x** |
| `elementwise_add_s8_typical` | `size=8000` | 452,131 | 452,160 | **452,138** | 552,109 | 552,125 | 552,113 | 5 | **1.22x** |
| `softmax_s8_s16_typical` | `rows=1 cols=1000` | 441,228 | 441,344 | **441,305** | 511,623 | 512,018 | 511,841 | 5 | **1.16x** |
| `softmax_s8_typical` | `rows=1 cols=1000` | 458,948 | 459,041 | **458,976** | 529,374 | 529,511 | 529,408 | 5 | **1.15x** |
| `softmax_s16_typical` | `rows=1 cols=1000` | 52,125 | 52,156 | **52,140** | 59,132 | 59,165 | 59,147 | 5 | **1.13x** |
| `concatenation_s8_z_typical` | `in=25x5x32 out_z=32*2` | 40,263 | 40,294 | **40,277** | 40,263 | 40,284 | 40,275 | 5 | 1.00x |
| `nn_activation_s16_sigmoid_typical` | `size=8000` | 216,038 | 216,060 | **216,048** | 216,038 | 216,061 | 216,048 | 5 | 1.00x |
| `nn_activation_s16_tanh_typical` | `size=8000` | 152,038 | 152,071 | **152,056** | 152,038 | 152,071 | 152,056 | 5 | 1.00x |
| `pad_s8_typical` | `in=25x5x64 out=27x7x64` | 52,844 | 52,881 | **52,857** | 52,843 | 52,883 | 52,857 | 5 | 1.00x |
| `transpose_s8_typical` | `size=8000 NHWC->NCHW 1x5x25x64` | 33,410 | 33,481 | **33,427** | 33,410 | 33,463 | 33,423 | 5 | 1.00x |
| `depthwise_conv_s4_opt_typical` | `in=25x5x64 filt=3x3 stride=1x1 out=25x5x64` | 3,697,600 | 3,697,804 | **3,697,657** | 1,116,235 | 1,116,479 | 1,116,412 | 5 | 0.30x |
| `transpose_conv_s8_typical` | `in=12x12x15 filt=3x3 stride=3x1 out=36x14x4` | 2,024,839 | 2,024,881 | **2,024,849** | 411,533 | 411,623 | 411,554 | 5 | 0.20x |

---

## 五、统计

- 典型形态 case 总数：**38**
- 加速档（>1.0x）：**31**
- 未加速档（≤1.0x）：**7**
- 加速档平均加速比：**1.80x**
- 最大加速：`fully_connected_s16_typical` **3.24x**
- 整网（`ds_cnn_s_s8_inference`）：**2.23x**
