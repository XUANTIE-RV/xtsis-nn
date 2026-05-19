# CMSIS-NN for RISC-V API 接口文档

> 版本: V.18.2.0 | 日期: 2026-05-09 | 目标架构: RISC-V Cores

## 目录

- [1. 头文件概览](#1-头文件概览)
- [2. 枚举类型](#2-枚举类型)
- [3. 数据结构体](#3-数据结构体)
- [4. 卷积函数](#4-卷积函数)
- [5. 深度卷积函数](#5-深度卷积函数)
- [6. 转置卷积函数](#6-转置卷积函数)
- [7. 全连接函数](#7-全连接函数)
- [8. 逐元素运算函数](#8-逐元素运算函数)
- [9. 激活函数](#9-激活函数)
- [10. 池化函数](#10-池化函数)
- [11. Softmax 函数](#11-softmax-函数)
- [12. LSTM 函数](#12-lstm-函数)
- [13. SVDF 函数](#13-svdf-函数)
- [14. 批量矩阵乘法函数](#14-批量矩阵乘法函数)
- [15. 张量操作函数](#15-张量操作函数)
- [16. 最小/最大值函数](#16-最小最大值函数)

---

## 1. 头文件概览

| 头文件 | 用途 | 使用场景 |
|--------|------|----------|
| `riscv_nnfunctions.h` | 所有公共 API 函数声明 | 调用任何算子时必须包含 |
| `riscv_nn_types.h` | 结构体与枚举定义 | 已被 `riscv_nnfunctions.h` 自动包含 |
| `riscv_nn_math_types.h` | 数学类型与数值上下限 | 已被 `riscv_nnfunctions.h` 自动包含 |
| `riscv_nnsupportfunctions.h` | 内部支持函数声明 | 仅在扩展库或自定义算子时需要 |
| `riscv_nn_tables.h` | 预计算查找表 | 仅在自定义 Sigmoid/Tanh 实现时需要 |

**基本使用只需包含一个头文件:**

```c
#include "riscv_nnfunctions.h"
```

---

## 2. 枚举类型

### 2.1 riscv_cmsis_nn_status

函数返回状态码。

```c
typedef enum {
    RISCV_CMSIS_NN_SUCCESS        =  0,  // 成功
    RISCV_CMSIS_NN_ARG_ERROR      = -1,  // 参数错误
    RISCV_CMSIS_NN_NO_IMPL_ERROR  = -2,  // 无可用实现
    RISCV_CMSIS_NN_FAILURE        = -3,  // 逻辑错误
} riscv_cmsis_nn_status;
```

### 2.2 riscv_nn_activation_type

激活函数类型（用于 LSTM 门控）。

```c
typedef enum {
    RISCV_SIGMOID = 0,  // Sigmoid 激活
    RISCV_TANH    = 1,  // Tanh 激活
} riscv_nn_activation_type;
```

---

## 3. 数据结构体

所有结构体定义在 `riscv_nn_types.h` 中。

### 3.1 基础结构体

#### cmsis_nn_tile

二维尺寸（宽度和高度）。

```c
typedef struct {
    int32_t w;  // 宽度
    int32_t h;  // 高度
} cmsis_nn_tile;
```

#### cmsis_nn_context

函数上下文，传递优化所需的临时缓冲区。

```c
typedef struct {
    void    *buf;   // 临时缓冲区指针
    int32_t  size;  // 缓冲区大小 (字节)
} cmsis_nn_context;
```

**使用方式:** 调用 `*_get_buffer_size()` 获取所需大小，由调用者分配后传入。无需缓冲区时设 `buf=NULL, size=0`。

#### cmsis_nn_dims

张量维度，格式为 NHWC。

```c
typedef struct {
    int32_t n;  // 批次大小或输出通道数 (视具体函数而定)
    int32_t h;  // 高度
    int32_t w;  // 宽度
    int32_t c;  // 输入通道数
} cmsis_nn_dims;
```

#### cmsis_nn_activation

量化 ReLU 激活裁剪范围。

```c
typedef struct {
    int32_t min;  // 下界裁剪值
    int32_t max;  // 上界裁剪值
} cmsis_nn_activation;
```

#### cmsis_nn_bias_data

偏置数据（支持 int32 或 int64 类型）。

```c
typedef struct {
    const void *data;            // 偏置数据指针
    const bool  is_int32_bias;   // true=int32, false=int64
} cmsis_nn_bias_data;
```

### 3.2 量化参数结构体

#### cmsis_nn_per_channel_quant_params

逐通道量化参数。

```c
typedef struct {
    int32_t *multiplier;  // 每通道乘法器数组
    int32_t *shift;       // 每通道移位数组
} cmsis_nn_per_channel_quant_params;
```

#### cmsis_nn_per_tensor_quant_params

逐张量量化参数。

```c
typedef struct {
    int32_t multiplier;  // 全张量乘法器
    int32_t shift;       // 全张量移位
} cmsis_nn_per_tensor_quant_params;
```

#### cmsis_nn_quant_params

通用量化参数（支持逐通道和逐张量，推荐用于新算子）。

```c
typedef struct {
    int32_t *multiplier;    // 乘法器数组
    int32_t *shift;         // 移位数组
    int32_t is_per_channel; // 0=逐张量, 1=逐通道
} cmsis_nn_quant_params;
```

#### cmsis_nn_scaling

量化缩放参数。

```c
typedef struct {
    int32_t multiplier;
    int32_t shift;
} cmsis_nn_scaling;
```

### 3.3 层参数结构体

#### cmsis_nn_conv_params

卷积层参数。

```c
typedef struct {
    int32_t          input_offset;   // 输入零点的负值
    int32_t          output_offset;  // 输出零点的负值
    cmsis_nn_tile    stride;         // 步幅 (w, h)
    cmsis_nn_tile    padding;        // 填充 (w, h)
    cmsis_nn_tile    dilation;       // 扩张 (w, h)
    cmsis_nn_activation activation;  // 激活裁剪范围
} cmsis_nn_conv_params;
```

**offset 取值范围:**
- s8: `input_offset` ∈ [-127, 128], `output_offset` ∈ [-128, 127]
- s16: `input_offset` = 0, `output_offset` = 0 (对称量化)

#### cmsis_nn_transpose_conv_params

转置卷积层参数。

```c
typedef struct {
    int32_t          input_offset;
    int32_t          output_offset;
    cmsis_nn_tile    stride;
    cmsis_nn_tile    padding;
    cmsis_nn_tile    padding_offsets;  // 填充偏移
    cmsis_nn_tile    dilation;
    cmsis_nn_activation activation;
} cmsis_nn_transpose_conv_params;
```

#### cmsis_nn_dw_conv_params

深度卷积层参数。

```c
typedef struct {
    int32_t          input_offset;
    int32_t          output_offset;
    int32_t          ch_mult;       // 通道乘数: ch_mult * in_ch = out_ch
    cmsis_nn_tile    stride;
    cmsis_nn_tile    padding;
    cmsis_nn_tile    dilation;
    cmsis_nn_activation activation;
} cmsis_nn_dw_conv_params;
```

#### cmsis_nn_pool_params

池化层参数。

```c
typedef struct {
    cmsis_nn_tile       stride;
    cmsis_nn_tile       padding;
    cmsis_nn_activation activation;
} cmsis_nn_pool_params;
```

#### cmsis_nn_fc_params

全连接层参数。

```c
typedef struct {
    int32_t          input_offset;
    int32_t          filter_offset;
    int32_t          output_offset;
    cmsis_nn_activation activation;
} cmsis_nn_fc_params;
```

#### cmsis_nn_bmm_params

批量矩阵乘法参数。

```c
typedef struct {
    const bool       adj_x;      // 是否转置输入 X
    const bool       adj_y;      // 是否转置输入 Y
    cmsis_nn_fc_params fc_params; // 全连接层参数
} cmsis_nn_bmm_params;
```

#### cmsis_nn_svdf_params

SVDF 层参数。

```c
typedef struct {
    int32_t          rank;
    int32_t          input_offset;
    int32_t          output_offset;
    cmsis_nn_activation input_activation;
    cmsis_nn_activation output_activation;
} cmsis_nn_svdf_params;
```

#### cmsis_nn_transpose_params

转置层参数。

```c
typedef struct {
    const int32_t    num_dims;       // 维度数量
    const uint32_t  *permutations;   // 维度置换数组
} cmsis_nn_transpose_params;
```

### 3.4 Softmax 查找表

#### cmsis_nn_softmax_lut_s16

```c
typedef struct {
    const int16_t *exp_lut;         // 指数查找表
    const int16_t *one_by_one_lut;  // 1/(1+x) 查找表
} cmsis_nn_softmax_lut_s16;
```

### 3.5 LSTM 结构体

#### cmsis_nn_lstm_dims

```c
typedef struct {
    int32_t max_time;
    int32_t num_inputs;
    int32_t num_batches;
    int32_t num_outputs;
} cmsis_nn_lstm_dims;
```

#### cmsis_nn_lstm_gate

```c
typedef struct {
    int32_t    input_multiplier;
    int32_t    input_shift;
    const void *input_weights;
    const void *input_effective_bias;   // bias + 预计算的 kernel_sum * lhs_offset

    int32_t    hidden_multiplier;
    int32_t    hidden_shift;
    const void *hidden_weights;
    const void *hidden_effective_bias;

    const void *bias;
    riscv_nn_activation_type activation_type;
} cmsis_nn_lstm_gate;
```

#### cmsis_nn_lstm_params

```c
typedef struct {
    int32_t time_major;                // 0=batch first, 1=time first
    int32_t batch_size;
    int32_t time_steps;
    int32_t input_size;
    int32_t hidden_size;
    int32_t input_offset;

    int32_t forget_to_cell_multiplier;
    int32_t forget_to_cell_shift;
    int32_t input_to_cell_multiplier;
    int32_t input_to_cell_shift;
    int32_t cell_clip;
    int32_t cell_scale_power;

    int32_t output_multiplier;
    int32_t output_shift;
    int32_t output_offset;

    cmsis_nn_lstm_gate forget_gate;
    cmsis_nn_lstm_gate input_gate;
    cmsis_nn_lstm_gate cell_gate;
    cmsis_nn_lstm_gate output_gate;
} cmsis_nn_lstm_params;
```

#### cmsis_nn_lstm_context

```c
typedef struct {
    void *temp1;
    void *temp2;
    void *cell_state;
} cmsis_nn_lstm_context;
```

---

## 4. 卷积函数

### 4.1 Wrapper 函数 (推荐使用)

Wrapper 函数自动选择最优内核（1x1 fast、1xN 或通用卷积）。

```c
riscv_cmsis_nn_status riscv_convolve_wrapper_s4(
    const cmsis_nn_context *ctx,
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,       // [N, H, W, C_IN]
    const int8_t *input_data,              // int8 激活值
    const cmsis_nn_dims *filter_dims,      // [C_OUT, HK, WK, C_IN]
    const int8_t *filter_data,             // int4 权重 (2 个 int4 打包在 1 个 int8)
    const cmsis_nn_dims *bias_dims,        // [C_OUT]
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,      // [N, H, W, C_OUT]
    int8_t *output_data);

riscv_cmsis_nn_status riscv_convolve_wrapper_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);

riscv_cmsis_nn_status riscv_convolve_wrapper_s16(
    const cmsis_nn_context *ctx,
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int16_t *input_data,             // int16 激活值
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,             // int8 权重
    const cmsis_nn_dims *bias_dims,
    const cmsis_nn_bias_data *bias_data,   // int32 或 int64 偏置
    const cmsis_nn_dims *output_dims,
    int16_t *output_data);
```

### 4.2 基础卷积函数

```c
riscv_cmsis_nn_status riscv_convolve_s4(
    const cmsis_nn_context *ctx,
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,             // int4 打包权重
    const cmsis_nn_dims *bias_dims,
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);

riscv_cmsis_nn_status riscv_convolve_even_s4(
    ...);  // 偶数输入通道优化版本，参数同 riscv_convolve_s4

riscv_cmsis_nn_status riscv_convolve_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,
    const int32_t *bias_data,
    const cmsis_nn_dims *upscale_dims,     // 上采样维度 (设为 2 时在 h/w 方向插零)
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);

riscv_cmsis_nn_status riscv_convolve_s16(
    const cmsis_nn_context *ctx,
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int16_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,
    const cmsis_nn_bias_data *bias_data,
    const cmsis_nn_dims *output_dims,
    int16_t *output_data);
```

### 4.3 1x1 卷积 (快速版)

当卷积核为 1x1 且 stride=1 时可使用，跳过 im2col 直接做矩阵乘法。

```c
riscv_cmsis_nn_status riscv_convolve_1x1_s4_fast(
    const cmsis_nn_context *ctx,
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);

riscv_cmsis_nn_status riscv_convolve_1x1_s4(
    ...);  // 参数同上

riscv_cmsis_nn_status riscv_convolve_1x1_s8_fast(
    ...);  // 参数同上 (filter_data 为 int8)

riscv_cmsis_nn_status riscv_convolve_1x1_s8(
    ...);  // 参数同上
```

### 4.4 1xN 卷积

针对一维卷积核优化的实现。

```c
riscv_cmsis_nn_status riscv_convolve_1_x_n_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);

riscv_cmsis_nn_status riscv_convolve_1_x_n_s4(
    ...);  // 参数同上 (filter_data 为 int4 打包)
```

### 4.5 卷积缓冲区大小查询

```c
// 基础卷积
int32_t riscv_convolve_s4_get_buffer_size(
    const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);
int32_t riscv_convolve_s8_get_buffer_size(
    const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);
int32_t riscv_convolve_s16_get_buffer_size(
    const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);

// Wrapper (自动选择内核)
int32_t riscv_convolve_wrapper_s4_get_buffer_size(
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_dims *input_dims,
    const cmsis_nn_dims *filter_dims,
    const cmsis_nn_dims *output_dims);
int32_t riscv_convolve_wrapper_s4_get_buffer_size_dsp(...);  // DSP 版
int32_t riscv_convolve_wrapper_s8_get_buffer_size(...);
int32_t riscv_convolve_wrapper_s8_get_buffer_size_dsp(...);
int32_t riscv_convolve_wrapper_s16_get_buffer_size(...);
int32_t riscv_convolve_wrapper_s16_get_buffer_size_dsp(...);

// 1x1 快速版
int32_t riscv_convolve_1x1_s4_fast_get_buffer_size(const cmsis_nn_dims *input_dims);
int32_t riscv_convolve_1x1_s8_fast_get_buffer_size(const cmsis_nn_dims *input_dims);

// 1xN
int32_t riscv_convolve_1_x_n_s8_get_buffer_size(
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_dims *input_dims,
    const cmsis_nn_dims *filter_dims,
    const cmsis_nn_dims *output_dims);
int32_t riscv_convolve_1_x_n_s4_get_buffer_size(
    const cmsis_nn_conv_params *conv_params,
    const cmsis_nn_dims *input_dims,
    const cmsis_nn_dims *filter_dims,
    const cmsis_nn_dims *output_dims);
```

---

## 5. 深度卷积函数

### 5.1 Wrapper 函数 (推荐使用)

```c
riscv_cmsis_nn_status riscv_depthwise_conv_wrapper_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_dw_conv_params *dw_conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,       // [N, H, W, C_IN]
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,      // [1, HK, WK, C_OUT]
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,        // [C_OUT]
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,      // [N, H, W, C_OUT]
    int8_t *output_data);

riscv_cmsis_nn_status riscv_depthwise_conv_wrapper_s4(
    ...);  // 参数同上 (filter_data 为 int4 打包)

riscv_cmsis_nn_status riscv_depthwise_conv_wrapper_s16(
    const cmsis_nn_context *ctx,
    const cmsis_nn_dw_conv_params *dw_conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int16_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,
    const int64_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int16_t *output_data);
```

### 5.2 基础深度卷积函数

```c
riscv_cmsis_nn_status riscv_depthwise_conv_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_dw_conv_params *dw_conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims, const int8_t *input_data,
    const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims, const int32_t *bias_data,
    const cmsis_nn_dims *output_dims, int8_t *output_data);

riscv_cmsis_nn_status riscv_depthwise_conv_s4(...);   // int4 打包权重

riscv_cmsis_nn_status riscv_depthwise_conv_s16(
    const cmsis_nn_context *ctx,
    const cmsis_nn_dw_conv_params *dw_conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims, const int16_t *input_data,
    const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims, const int64_t *bias_data,
    const cmsis_nn_dims *output_dims, int16_t *output_data);
```

### 5.3 优化变体

```c
// 3x3 核特化版本
riscv_cmsis_nn_status riscv_depthwise_conv_3x3_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_dw_conv_params *dw_conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims, const int8_t *input_data,
    const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims, const int32_t *bias_data,
    const cmsis_nn_dims *output_dims, int8_t *output_data);

// 针对特定 depth_multiplier 优化
riscv_cmsis_nn_status riscv_depthwise_conv_s8_opt(...);
riscv_cmsis_nn_status riscv_depthwise_conv_s4_opt(...);

// 快速 int16 版本
riscv_cmsis_nn_status riscv_depthwise_conv_fast_s16(
    const cmsis_nn_context *ctx,
    const cmsis_nn_dw_conv_params *dw_conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims, const int16_t *input_data,
    const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims, const int64_t *bias_data,
    const cmsis_nn_dims *output_dims, int16_t *output_data);
```

### 5.4 深度卷积缓冲区大小查询

```c
int32_t riscv_depthwise_conv_wrapper_s8_get_buffer_size(
    const cmsis_nn_dw_conv_params *dw_conv_params,
    const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims, const cmsis_nn_dims *output_dims);
int32_t riscv_depthwise_conv_wrapper_s8_get_buffer_size_dsp(...);
int32_t riscv_depthwise_conv_wrapper_s4_get_buffer_size(...);
int32_t riscv_depthwise_conv_wrapper_s4_get_buffer_size_dsp(...);
int32_t riscv_depthwise_conv_wrapper_s16_get_buffer_size(...);
int32_t riscv_depthwise_conv_wrapper_s16_get_buffer_size_dsp(...);
int32_t riscv_depthwise_conv_fast_s16_get_buffer_size(
    const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);
int32_t riscv_depthwise_conv_s8_opt_get_buffer_size(
    const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);
int32_t riscv_depthwise_conv_s4_opt_get_buffer_size(
    const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);
```

---

## 6. 转置卷积函数

```c
// Wrapper (推荐)
riscv_cmsis_nn_status riscv_transpose_conv_wrapper_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_context *output_ctx,    // 额外的输出缓冲区上下文
    const cmsis_nn_transpose_conv_params *transpose_conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims, const int8_t *input_data,
    const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims, const int32_t *bias_data,
    const cmsis_nn_dims *output_dims, int8_t *output_data);

// 基础实现
riscv_cmsis_nn_status riscv_transpose_conv_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_context *output_ctx,
    const cmsis_nn_transpose_conv_params *transpose_conv_params,
    const cmsis_nn_per_channel_quant_params *quant_params,
    const cmsis_nn_dims *input_dims, const int8_t *input_data,
    const cmsis_nn_dims *filter_dims, const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims, const int32_t *bias_data,
    const cmsis_nn_dims *output_dims, int8_t *output_data);

// 缓冲区大小查询
int32_t riscv_transpose_conv_s8_get_buffer_size(
    const cmsis_nn_transpose_conv_params *transposed_conv_params,
    const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims,
    const cmsis_nn_dims *output_dims);
int32_t riscv_transpose_conv_s8_get_reverse_conv_buffer_size(
    const cmsis_nn_transpose_conv_params *transposed_conv_params,
    const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);
int32_t riscv_transpose_conv_s8_get_buffer_size_dsp(
    const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims,
    const cmsis_nn_dims *output_dims);
```

---

## 7. 全连接函数

### 7.1 基础全连接

```c
riscv_cmsis_nn_status riscv_fully_connected_s4(
    const cmsis_nn_context *ctx,
    const cmsis_nn_fc_params *fc_params,
    const cmsis_nn_per_tensor_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,       // [1, 1, 1, C_IN]
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,      // [C_OUT, 1, 1, C_IN]
    const int8_t *filter_data,             // int4 打包权重
    const cmsis_nn_dims *bias_dims,        // [C_OUT]
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,      // [1, 1, 1, C_OUT]
    int8_t *output_data);

riscv_cmsis_nn_status riscv_fully_connected_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_fc_params *fc_params,
    const cmsis_nn_per_tensor_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);

riscv_cmsis_nn_status riscv_fully_connected_s16(
    const cmsis_nn_context *ctx,
    const cmsis_nn_fc_params *fc_params,
    const cmsis_nn_per_tensor_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int16_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,
    const int64_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int16_t *output_data);
```

### 7.2 逐通道量化全连接

```c
riscv_cmsis_nn_status riscv_fully_connected_per_channel_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_fc_params *fc_params,
    const cmsis_nn_per_channel_quant_params *quant_params,  // 逐通道量化
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);
```

### 7.3 Wrapper 函数

```c
riscv_cmsis_nn_status riscv_fully_connected_wrapper_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_fc_params *fc_params,
    const cmsis_nn_quant_params *quant_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const int8_t *filter_data,
    const cmsis_nn_dims *bias_dims,
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);
```

### 7.4 向量求和辅助

```c
riscv_cmsis_nn_status riscv_vector_sum_s8(
    int32_t *vector_sum_buf,
    int32_t vector_cols,
    int32_t vector_rows,
    const int8_t *vector_data,
    const int32_t lhs_offset,
    const int32_t rhs_offset,
    const int32_t *bias_data);

riscv_cmsis_nn_status riscv_vector_sum_s8_s64(
    int64_t *vector_sum_buf,
    int32_t vector_cols,
    int32_t vector_rows,
    const int8_t *vector_data,
    const int32_t lhs_offset,
    const int64_t *bias_data);
```

### 7.5 全连接缓冲区大小查询

```c
int32_t riscv_fully_connected_s8_get_buffer_size(const cmsis_nn_dims *filter_dims);
int32_t riscv_fully_connected_s8_get_buffer_size_dsp(const cmsis_nn_dims *filter_dims);
int32_t riscv_fully_connected_s16_get_buffer_size(const cmsis_nn_dims *filter_dims);
int32_t riscv_fully_connected_s16_get_buffer_size_dsp(const cmsis_nn_dims *filter_dims);
```

---

## 8. 逐元素运算函数

### 8.1 逐元素加法

```c
riscv_cmsis_nn_status riscv_elementwise_add_s8(
    const int8_t *input_1_vect,
    const int8_t *input_2_vect,
    const int32_t input_1_offset,
    const int32_t input_1_mult,
    const int32_t input_1_shift,
    const int32_t input_2_offset,
    const int32_t input_2_mult,
    const int32_t input_2_shift,
    const int32_t left_shift,
    int8_t *output,
    const int32_t out_offset,
    const int32_t out_mult,
    const int32_t out_shift,
    const int32_t out_activation_min,
    const int32_t out_activation_max,
    const int32_t block_size);

riscv_cmsis_nn_status riscv_elementwise_add_s16(
    const int16_t *input_1_vect,
    const int16_t *input_2_vect,
    const int32_t input_1_offset,
    const int32_t input_1_mult,
    const int32_t input_1_shift,
    const int32_t input_2_offset,
    const int32_t input_2_mult,
    const int32_t input_2_shift,
    const int32_t left_shift,
    int16_t *output,
    const int32_t out_offset,
    const int32_t out_mult,
    const int32_t out_shift,
    const int32_t out_activation_min,
    const int32_t out_activation_max,
    const int32_t block_size);
```

### 8.2 逐元素乘法

```c
riscv_cmsis_nn_status riscv_elementwise_mul_s8(
    const int8_t *input_1_vect,
    const int8_t *input_2_vect,
    const int32_t input_1_offset,
    const int32_t input_2_offset,
    int8_t *output,
    const int32_t out_offset,
    const int32_t out_mult,
    const int32_t out_shift,
    const int32_t out_activation_min,
    const int32_t out_activation_max,
    const int32_t block_size);

riscv_cmsis_nn_status riscv_elementwise_mul_s16(
    const int16_t *input_1_vect,
    const int16_t *input_2_vect,
    const int32_t input_1_offset,
    const int32_t input_2_offset,
    int16_t *output,
    const int32_t out_offset,
    const int32_t out_mult,
    const int32_t out_shift,
    const int32_t out_activation_min,
    const int32_t out_activation_max,
    const int32_t block_size);
```

---

## 9. 激活函数

```c
// ReLU (就地操作)
void riscv_relu_q7(int8_t *data, uint16_t size);
void riscv_relu_q15(int16_t *data, uint16_t size);
void riscv_relu6_s8(int8_t *data, uint16_t size);

// 通用激活 (Sigmoid / Tanh，基于查找表)
riscv_cmsis_nn_status riscv_nn_activation_s16(
    const int16_t *input,
    int16_t *output,
    const int32_t size,
    const int32_t left_shift,
    const riscv_nn_activation_type type);  // RISCV_SIGMOID 或 RISCV_TANH
```

**说明:**
- `riscv_relu_q7()` / `riscv_relu_q15()`: 就地 ReLU，将负值置零
- `riscv_relu6_s8()`: 就地 ReLU6，裁剪到 [0, 6] 量化范围
- `riscv_nn_activation_s16()`: 通过激活类型枚举实现 Sigmoid 或 Tanh

---

## 10. 池化函数

### 10.1 平均池化

```c
riscv_cmsis_nn_status riscv_avgpool_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_pool_params *pool_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,      // 池化窗口大小
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);

riscv_cmsis_nn_status riscv_avgpool_s16(
    const cmsis_nn_context *ctx,
    const cmsis_nn_pool_params *pool_params,
    const cmsis_nn_dims *input_dims,
    const int16_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const cmsis_nn_dims *output_dims,
    int16_t *output_data);

// 缓冲区大小查询
int32_t riscv_avgpool_s8_get_buffer_size(const int dim_dst_width, const int ch_src);
int32_t riscv_avgpool_s8_get_buffer_size_dsp(const int dim_dst_width, const int ch_src);
int32_t riscv_avgpool_s16_get_buffer_size(const int dim_dst_width, const int ch_src);
int32_t riscv_avgpool_s16_get_buffer_size_dsp(const int dim_dst_width, const int ch_src);
```

### 10.2 最大池化

```c
riscv_cmsis_nn_status riscv_max_pool_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_pool_params *pool_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);

riscv_cmsis_nn_status riscv_max_pool_s16(
    const cmsis_nn_context *ctx,
    const cmsis_nn_pool_params *pool_params,
    const cmsis_nn_dims *input_dims,
    const int16_t *input_data,
    const cmsis_nn_dims *filter_dims,
    const cmsis_nn_dims *output_dims,
    int16_t *output_data);
```

**说明:** 最大池化无需额外缓冲区，`ctx.buf` 设为 `NULL`。

---

## 11. Softmax 函数

```c
// int8 → int8
void riscv_softmax_s8(
    const int8_t *input,
    const int32_t num_rows,
    const int32_t row_size,
    const int32_t mult,
    const int32_t shift,
    const int32_t diff_min,
    int8_t *output);

// int8 → int16
void riscv_softmax_s8_s16(
    const int8_t *input,
    const int32_t num_rows,
    const int32_t row_size,
    const int32_t mult,
    const int32_t shift,
    const int32_t diff_min,
    int16_t *output);

// int16 → int16 (基于查找表)
riscv_cmsis_nn_status riscv_softmax_s16(
    const int16_t *input,
    const int32_t num_rows,
    const int32_t row_size,
    const int32_t mult,
    const int32_t shift,
    const cmsis_nn_softmax_lut_s16 *softmax_params,
    int16_t *output);

// uint8 → uint8
void riscv_softmax_u8(
    const uint8_t *input,
    const int32_t num_rows,
    const int32_t row_size,
    const int32_t mult,
    const int32_t shift,
    const int32_t diff_min,
    uint8_t *output);
```

---

## 12. LSTM 函数

```c
riscv_cmsis_nn_status riscv_lstm_unidirectional_s8(
    const int8_t *input,
    int8_t *output,
    const cmsis_nn_lstm_params *params,
    cmsis_nn_lstm_context *buffers);

riscv_cmsis_nn_status riscv_lstm_unidirectional_s16(
    const int16_t *input,
    int16_t *output,
    const cmsis_nn_lstm_params *params,
    cmsis_nn_lstm_context *buffers);
```

**使用要点:**
- `params` 中需完整填充 4 个门 (forget/input/cell/output) 的权重、偏置和量化参数
- `buffers` 由调用者预分配，包含 `temp1`、`temp2` 和 `cell_state` 缓冲区
- `params->time_major` 控制输入维度顺序

---

## 13. SVDF 函数

```c
riscv_cmsis_nn_status riscv_svdf_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_context *input_ctx,
    const cmsis_nn_context *output_ctx,
    const cmsis_nn_svdf_params *svdf_params,
    const cmsis_nn_per_tensor_quant_params *input_quant_params,
    const cmsis_nn_per_tensor_quant_params *output_quant_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *state_dims,
    int8_t *state_data,
    const cmsis_nn_dims *weights_feature_dims,
    const int8_t *weights_feature_data,
    const cmsis_nn_dims *weights_time_dims,
    const int8_t *weights_time_data,
    const cmsis_nn_dims *bias_dims,
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);

riscv_cmsis_nn_status riscv_svdf_state_s16_s8(
    const cmsis_nn_context *input_ctx,
    const cmsis_nn_context *output_ctx,
    const cmsis_nn_svdf_params *svdf_params,
    const cmsis_nn_per_tensor_quant_params *input_quant_params,
    const cmsis_nn_per_tensor_quant_params *output_quant_params,
    const cmsis_nn_dims *input_dims,
    const int8_t *input_data,
    const cmsis_nn_dims *state_dims,
    int16_t *state_data,
    const cmsis_nn_dims *weights_feature_dims,
    const int8_t *weights_feature_data,
    const cmsis_nn_dims *weights_time_dims,
    const int16_t *weights_time_data,
    const cmsis_nn_dims *bias_dims,
    const int32_t *bias_data,
    const cmsis_nn_dims *output_dims,
    int8_t *output_data);

// 缓冲区大小查询
int32_t riscv_svdf_s8_get_buffer_size(const cmsis_nn_dims *filter_dims);
int32_t riscv_svdf_s8_get_buffer_size_dsp(const cmsis_nn_dims *filter_dims);
```

---

## 14. 批量矩阵乘法函数

```c
riscv_cmsis_nn_status riscv_batch_matmul_s8(
    const cmsis_nn_context *ctx,
    const cmsis_nn_bmm_params *bmm_params,
    const cmsis_nn_per_tensor_quant_params *quant_params,
    const cmsis_nn_dims *input_lhs_dims,
    const int8_t *input_lhs,
    const cmsis_nn_dims *input_rhs_dims,
    const int8_t *input_rhs,
    const cmsis_nn_dims *output_dims,
    int8_t *output);

riscv_cmsis_nn_status riscv_batch_matmul_s16(
    const cmsis_nn_context *ctx,
    const cmsis_nn_bmm_params *bmm_params,
    const cmsis_nn_per_tensor_quant_params *quant_params,
    const cmsis_nn_dims *input_lhs_dims,
    const int16_t *input_lhs,
    const cmsis_nn_dims *input_rhs_dims,
    const int16_t *input_rhs,
    const cmsis_nn_dims *output_dims,
    int16_t *output);
```

---

## 15. 张量操作函数

### 15.1 重塑

```c
void riscv_reshape_s8(const int8_t *input, int8_t *output, const uint32_t total_size);
```

**说明:** 纯数据拷贝，不改变内存中的数据顺序。

### 15.2 转置

```c
riscv_cmsis_nn_status riscv_transpose_s8(
    const int8_t *input_data,
    int8_t *output_data,
    const cmsis_nn_dims *input_dims,
    const cmsis_nn_dims *output_dims,
    const cmsis_nn_transpose_params *params);  // 维度置换参数
```

### 15.3 填充

```c
riscv_cmsis_nn_status riscv_pad_s8(
    const int8_t *input,
    int8_t *output,
    const int8_t pad_value,
    const cmsis_nn_dims *input_size,
    const cmsis_nn_dims *pre_pad,          // 各维度前端填充量
    const cmsis_nn_dims *post_pad);        // 各维度后端填充量
```

### 15.4 拼接

沿不同维度拼接张量：

```c
// 沿宽度 (W) 方向拼接
void riscv_concatenation_s8_x(
    const int8_t *input,
    const uint16_t input_x,
    const uint16_t input_y,
    const uint16_t input_z,
    const uint16_t input_w,
    int8_t *output,
    const uint16_t output_x,
    const uint32_t offset_x);

// 沿高度 (H) 方向拼接
void riscv_concatenation_s8_y(
    const int8_t *input,
    const uint16_t input_x,
    const uint16_t input_y,
    const uint16_t input_z,
    const uint16_t input_w,
    int8_t *output,
    const uint16_t output_y,
    const uint32_t offset_y);

// 沿通道 (C) 方向拼接
void riscv_concatenation_s8_z(
    const int8_t *input,
    const uint16_t input_x,
    const uint16_t input_y,
    const uint16_t input_z,
    const uint16_t input_w,
    int8_t *output,
    const uint16_t output_z,
    const uint32_t offset_z);

// 沿批次 (N) 方向拼接
void riscv_concatenation_s8_w(
    const int8_t *input,
    const uint16_t input_x,
    const uint16_t input_y,
    const uint16_t input_z,
    const uint16_t input_w,
    int8_t *output,
    const uint32_t offset_w);
```

---

## 16. 最小/最大值函数

```c
riscv_cmsis_nn_status riscv_minimum_s8(
    const cmsis_nn_context *ctx,
    const int8_t *input_1_data,
    const cmsis_nn_dims *input_1_dims,
    const int8_t *input_2_data,
    const cmsis_nn_dims *input_2_dims,
    int8_t *output_data,
    const cmsis_nn_dims *output_dims);

riscv_cmsis_nn_status riscv_maximum_s8(
    const cmsis_nn_context *ctx,
    const int8_t *input_1_data,
    const cmsis_nn_dims *input_1_dims,
    const int8_t *input_2_data,
    const cmsis_nn_dims *input_2_dims,
    int8_t *output_data,
    const cmsis_nn_dims *output_dims);
```

---

## 附录 A: 使用示例

### A.1 int8 卷积完整示例

```c
#include "riscv_nnfunctions.h"

void conv2d_example(void)
{
    // 1. 定义参数
    cmsis_nn_conv_params conv_params = {
        .input_offset  = 128,  // -zero_point
        .output_offset = -128,
        .stride  = { .w = 1, .h = 1 },
        .padding = { .w = 1, .h = 1 },
        .dilation = { .w = 1, .h = 1 },
        .activation = { .min = -128, .max = 127 },
    };

    // 2. 定义维度
    cmsis_nn_dims input_dims  = { .n = 1, .h = 32, .w = 32, .c = 3 };
    cmsis_nn_dims filter_dims = { .n = 16, .h = 3, .w = 3, .c = 3 };
    cmsis_nn_dims bias_dims   = { .n = 16 };
    cmsis_nn_dims output_dims = { .n = 1, .h = 32, .w = 32, .c = 16 };

    // 3. 量化参数 (逐通道)
    int32_t multipliers[16] = { /* ... */ };
    int32_t shifts[16]      = { /* ... */ };
    cmsis_nn_per_channel_quant_params quant = {
        .multiplier = multipliers, .shift = shifts
    };

    // 4. 查询并分配缓冲区
    int32_t buf_size = riscv_convolve_wrapper_s8_get_buffer_size(
        &conv_params, &input_dims, &filter_dims, &output_dims);
    uint8_t buffer[buf_size];
    cmsis_nn_context ctx = { .buf = buffer, .size = buf_size };

    // 5. 执行推理
    riscv_cmsis_nn_status status = riscv_convolve_wrapper_s8(
        &ctx, &conv_params, &quant,
        &input_dims, input_data,
        &filter_dims, filter_data,
        &bias_dims, bias_data,
        &output_dims, output_data);

    if (status != RISCV_CMSIS_NN_SUCCESS) {
        // 错误处理
    }
}
```

### A.2 _dsp 缓冲区函数使用场景

```c
// 在宿主机上交叉编译时，编译器无法检测目标是否支持 DSP，
// 使用 _dsp 后缀版本强制返回 DSP 路径所需的缓冲区大小：
int32_t buf_size = riscv_convolve_wrapper_s8_get_buffer_size_dsp(
    &conv_params, &input_dims, &filter_dims, &output_dims);

// 在目标 RISC-V 上直接编译时，使用标准版本即可，
// 库会根据 RISCV_MATH_DSP 宏自动选择：
int32_t buf_size = riscv_convolve_wrapper_s8_get_buffer_size(
    &conv_params, &input_dims, &filter_dims, &output_dims);
```

---

## 附录 B: 函数索引

按字母顺序列出所有公共函数：

| 函数名 | 类别 | 返回类型 |
|--------|------|----------|
| `riscv_avgpool_s16` | 池化 | `riscv_cmsis_nn_status` |
| `riscv_avgpool_s16_get_buffer_size` | 池化 | `int32_t` |
| `riscv_avgpool_s16_get_buffer_size_dsp` | 池化 | `int32_t` |
| `riscv_avgpool_s8` | 池化 | `riscv_cmsis_nn_status` |
| `riscv_avgpool_s8_get_buffer_size` | 池化 | `int32_t` |
| `riscv_avgpool_s8_get_buffer_size_dsp` | 池化 | `int32_t` |
| `riscv_batch_matmul_s16` | 批量矩阵乘法 | `riscv_cmsis_nn_status` |
| `riscv_batch_matmul_s8` | 批量矩阵乘法 | `riscv_cmsis_nn_status` |
| `riscv_concatenation_s8_w` | 拼接 | `void` |
| `riscv_concatenation_s8_x` | 拼接 | `void` |
| `riscv_concatenation_s8_y` | 拼接 | `void` |
| `riscv_concatenation_s8_z` | 拼接 | `void` |
| `riscv_convolve_1_x_n_s4` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_1_x_n_s4_get_buffer_size` | 卷积 | `int32_t` |
| `riscv_convolve_1_x_n_s8` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_1_x_n_s8_get_buffer_size` | 卷积 | `int32_t` |
| `riscv_convolve_1x1_s4` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_1x1_s4_fast` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_1x1_s4_fast_get_buffer_size` | 卷积 | `int32_t` |
| `riscv_convolve_1x1_s8` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_1x1_s8_fast` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_1x1_s8_fast_get_buffer_size` | 卷积 | `int32_t` |
| `riscv_convolve_even_s4` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_s16` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_s16_get_buffer_size` | 卷积 | `int32_t` |
| `riscv_convolve_s4` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_s4_get_buffer_size` | 卷积 | `int32_t` |
| `riscv_convolve_s8` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_s8_get_buffer_size` | 卷积 | `int32_t` |
| `riscv_convolve_wrapper_s16` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_wrapper_s16_get_buffer_size` | 卷积 | `int32_t` |
| `riscv_convolve_wrapper_s16_get_buffer_size_dsp` | 卷积 | `int32_t` |
| `riscv_convolve_wrapper_s4` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_wrapper_s4_get_buffer_size` | 卷积 | `int32_t` |
| `riscv_convolve_wrapper_s4_get_buffer_size_dsp` | 卷积 | `int32_t` |
| `riscv_convolve_wrapper_s8` | 卷积 | `riscv_cmsis_nn_status` |
| `riscv_convolve_wrapper_s8_get_buffer_size` | 卷积 | `int32_t` |
| `riscv_convolve_wrapper_s8_get_buffer_size_dsp` | 卷积 | `int32_t` |
| `riscv_depthwise_conv_3x3_s8` | 深度卷积 | `riscv_cmsis_nn_status` |
| `riscv_depthwise_conv_fast_s16` | 深度卷积 | `riscv_cmsis_nn_status` |
| `riscv_depthwise_conv_fast_s16_get_buffer_size` | 深度卷积 | `int32_t` |
| `riscv_depthwise_conv_s16` | 深度卷积 | `riscv_cmsis_nn_status` |
| `riscv_depthwise_conv_s4` | 深度卷积 | `riscv_cmsis_nn_status` |
| `riscv_depthwise_conv_s4_opt` | 深度卷积 | `riscv_cmsis_nn_status` |
| `riscv_depthwise_conv_s4_opt_get_buffer_size` | 深度卷积 | `int32_t` |
| `riscv_depthwise_conv_s8` | 深度卷积 | `riscv_cmsis_nn_status` |
| `riscv_depthwise_conv_s8_opt` | 深度卷积 | `riscv_cmsis_nn_status` |
| `riscv_depthwise_conv_s8_opt_get_buffer_size` | 深度卷积 | `int32_t` |
| `riscv_depthwise_conv_wrapper_s16` | 深度卷积 | `riscv_cmsis_nn_status` |
| `riscv_depthwise_conv_wrapper_s16_get_buffer_size` | 深度卷积 | `int32_t` |
| `riscv_depthwise_conv_wrapper_s16_get_buffer_size_dsp` | 深度卷积 | `int32_t` |
| `riscv_depthwise_conv_wrapper_s4` | 深度卷积 | `riscv_cmsis_nn_status` |
| `riscv_depthwise_conv_wrapper_s4_get_buffer_size` | 深度卷积 | `int32_t` |
| `riscv_depthwise_conv_wrapper_s4_get_buffer_size_dsp` | 深度卷积 | `int32_t` |
| `riscv_depthwise_conv_wrapper_s8` | 深度卷积 | `riscv_cmsis_nn_status` |
| `riscv_depthwise_conv_wrapper_s8_get_buffer_size` | 深度卷积 | `int32_t` |
| `riscv_depthwise_conv_wrapper_s8_get_buffer_size_dsp` | 深度卷积 | `int32_t` |
| `riscv_elementwise_add_s16` | 逐元素运算 | `riscv_cmsis_nn_status` |
| `riscv_elementwise_add_s8` | 逐元素运算 | `riscv_cmsis_nn_status` |
| `riscv_elementwise_mul_s16` | 逐元素运算 | `riscv_cmsis_nn_status` |
| `riscv_elementwise_mul_s8` | 逐元素运算 | `riscv_cmsis_nn_status` |
| `riscv_fully_connected_per_channel_s8` | 全连接 | `riscv_cmsis_nn_status` |
| `riscv_fully_connected_s16` | 全连接 | `riscv_cmsis_nn_status` |
| `riscv_fully_connected_s16_get_buffer_size` | 全连接 | `int32_t` |
| `riscv_fully_connected_s16_get_buffer_size_dsp` | 全连接 | `int32_t` |
| `riscv_fully_connected_s4` | 全连接 | `riscv_cmsis_nn_status` |
| `riscv_fully_connected_s8` | 全连接 | `riscv_cmsis_nn_status` |
| `riscv_fully_connected_s8_get_buffer_size` | 全连接 | `int32_t` |
| `riscv_fully_connected_s8_get_buffer_size_dsp` | 全连接 | `int32_t` |
| `riscv_fully_connected_wrapper_s8` | 全连接 | `riscv_cmsis_nn_status` |
| `riscv_lstm_unidirectional_s16` | LSTM | `riscv_cmsis_nn_status` |
| `riscv_lstm_unidirectional_s8` | LSTM | `riscv_cmsis_nn_status` |
| `riscv_max_pool_s16` | 池化 | `riscv_cmsis_nn_status` |
| `riscv_max_pool_s8` | 池化 | `riscv_cmsis_nn_status` |
| `riscv_maximum_s8` | 最大值 | `riscv_cmsis_nn_status` |
| `riscv_minimum_s8` | 最小值 | `riscv_cmsis_nn_status` |
| `riscv_nn_activation_s16` | 激活 | `riscv_cmsis_nn_status` |
| `riscv_pad_s8` | 填充 | `riscv_cmsis_nn_status` |
| `riscv_relu6_s8` | 激活 | `void` |
| `riscv_relu_q15` | 激活 | `void` |
| `riscv_relu_q7` | 激活 | `void` |
| `riscv_reshape_s8` | 重塑 | `void` |
| `riscv_softmax_s16` | Softmax | `riscv_cmsis_nn_status` |
| `riscv_softmax_s8` | Softmax | `void` |
| `riscv_softmax_s8_s16` | Softmax | `void` |
| `riscv_softmax_u8` | Softmax | `void` |
| `riscv_svdf_s8` | SVDF | `riscv_cmsis_nn_status` |
| `riscv_svdf_s8_get_buffer_size` | SVDF | `int32_t` |
| `riscv_svdf_s8_get_buffer_size_dsp` | SVDF | `int32_t` |
| `riscv_svdf_state_s16_s8` | SVDF | `riscv_cmsis_nn_status` |
| `riscv_transpose_conv_s8` | 转置卷积 | `riscv_cmsis_nn_status` |
| `riscv_transpose_conv_s8_get_buffer_size` | 转置卷积 | `int32_t` |
| `riscv_transpose_conv_s8_get_buffer_size_dsp` | 转置卷积 | `int32_t` |
| `riscv_transpose_conv_s8_get_reverse_conv_buffer_size` | 转置卷积 | `int32_t` |
| `riscv_transpose_conv_wrapper_s8` | 转置卷积 | `riscv_cmsis_nn_status` |
| `riscv_transpose_s8` | 转置 | `riscv_cmsis_nn_status` |
| `riscv_vector_sum_s8` | 全连接 | `riscv_cmsis_nn_status` |
| `riscv_vector_sum_s8_s64` | 全连接 | `riscv_cmsis_nn_status` |
