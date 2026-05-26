# xtsis-nn API Reference

## Table of Contents

- [1. Header Files Overview](#1-header-files-overview)
- [2. Enumerations](#2-enumerations)
- [3. Data Structures](#3-data-structures)
- [4. Convolution Functions](#4-convolution-functions)
- [5. Depthwise Convolution Functions](#5-depthwise-convolution-functions)
- [6. Transpose Convolution Functions](#6-transpose-convolution-functions)
- [7. Fully Connected Functions](#7-fully-connected-functions)
- [8. Element-wise Operations](#8-element-wise-operations)
- [9. Activation Functions](#9-activation-functions)
- [10. Pooling Functions](#10-pooling-functions)
- [11. Softmax Functions](#11-softmax-functions)
- [12. LSTM Functions](#12-lstm-functions)
- [13. SVDF Functions](#13-svdf-functions)
- [14. Batch Matrix Multiplication Functions](#14-batch-matrix-multiplication-functions)
- [15. Tensor Operation Functions](#15-tensor-operation-functions)
- [16. Minimum / Maximum Functions](#16-minimum--maximum-functions)

---

## 1. Header Files Overview

| Header | Purpose | Usage |
|--------|------|----------|
| `riscv_nnfunctions.h` | All public API function declarations | Required when calling any operator |
| `riscv_nn_types.h` | Struct and enum definitions | Auto-included by `riscv_nnfunctions.h` |
| `riscv_nn_math_types.h` | Math types and numerical limits | Auto-included by `riscv_nnfunctions.h` |
| `riscv_nnsupportfunctions.h` | Internal support function declarations | Only needed when extending the library or implementing custom operators |
| `riscv_nn_tables.h` | Pre-computed lookup tables | Only needed when implementing custom Sigmoid/Tanh |

**Basic usage requires only one header:**

```c
#include "riscv_nnfunctions.h"
```

---

## 2. Enumerations

### 2.1 riscv_xtsis-nn_status

Function return status codes.

```c
typedef enum {
    RISCV_XTSIS_NN_SUCCESS        =  0,  // Success
    RISCV_XTSIS_NN_ARG_ERROR      = -1,  // Argument error
    RISCV_XTSIS_NN_NO_IMPL_ERROR  = -2,  // No implementation available
    RISCV_XTSIS_NN_FAILURE        = -3,  // Logical error
} riscv_xtsis-nn_status;
```

### 2.2 riscv_nn_activation_type

Activation function type (used for LSTM gating).

```c
typedef enum {
    RISCV_SIGMOID = 0,  // Sigmoid activation
    RISCV_TANH    = 1,  // Tanh activation
} riscv_nn_activation_type;
```

---

## 3. Data Structures

All structs are defined in `riscv_nn_types.h`.

### 3.1 Basic Structs

#### xtsis-nn_tile

2D dimensions (width and height).

```c
typedef struct {
    int32_t w;  // Width
    int32_t h;  // Height
} xtsis-nn_tile;
```

#### xtsis-nn_context

Function context, used to pass scratch buffers required by optimizations.

```c
typedef struct {
    void    *buf;   // Pointer to scratch buffer
    int32_t  size;  // Buffer size (in bytes)
} xtsis-nn_context;
```

**Usage:** Call `*_get_buffer_size()` to obtain the required size, then the caller allocates and passes it in. When no buffer is needed, set `buf=NULL, size=0`.

#### xtsis-nn_dims

Tensor dimensions, in NHWC layout.

```c
typedef struct {
    int32_t n;  // Batch size or output channel count (depending on the function)
    int32_t h;  // Height
    int32_t w;  // Width
    int32_t c;  // Input channel count
} xtsis-nn_dims;
```

#### xtsis-nn_activation

Quantized ReLU activation clipping range.

```c
typedef struct {
    int32_t min;  // Lower clipping bound
    int32_t max;  // Upper clipping bound
} xtsis-nn_activation;
```

#### xtsis-nn_bias_data

Bias data (supports int32 or int64).

```c
typedef struct {
    const void *data;            // Pointer to bias data
    const bool  is_int32_bias;   // true = int32, false = int64
} xtsis-nn_bias_data;
```

### 3.2 Quantization Parameter Structs

#### xtsis-nn_per_channel_quant_params

Per-channel quantization parameters.

```c
typedef struct {
    int32_t *multiplier;  // Per-channel multiplier array
    int32_t *shift;       // Per-channel shift array
} xtsis-nn_per_channel_quant_params;
```

#### xtsis-nn_per_tensor_quant_params

Per-tensor quantization parameters.

```c
typedef struct {
    int32_t multiplier;  // Whole-tensor multiplier
    int32_t shift;       // Whole-tensor shift
} xtsis-nn_per_tensor_quant_params;
```

#### xtsis-nn_quant_params

Generic quantization parameters (supports both per-channel and per-tensor; recommended for new operators).

```c
typedef struct {
    int32_t *multiplier;    // Multiplier array
    int32_t *shift;         // Shift array
    int32_t is_per_channel; // 0 = per-tensor, 1 = per-channel
} xtsis-nn_quant_params;
```

#### xtsis-nn_scaling

Quantization scaling parameters.

```c
typedef struct {
    int32_t multiplier;
    int32_t shift;
} xtsis-nn_scaling;
```

### 3.3 Layer Parameter Structs

#### xtsis-nn_conv_params

Convolution layer parameters.

```c
typedef struct {
    int32_t          input_offset;   // Negated input zero-point
    int32_t          output_offset;  // Negated output zero-point
    xtsis-nn_tile    stride;         // Stride (w, h)
    xtsis-nn_tile    padding;        // Padding (w, h)
    xtsis-nn_tile    dilation;       // Dilation (w, h)
    xtsis-nn_activation activation;  // Activation clipping range
} xtsis-nn_conv_params;
```

**Offset value ranges:**
- s8: `input_offset` ∈ [-127, 128], `output_offset` ∈ [-128, 127]
- s16: `input_offset` = 0, `output_offset` = 0 (symmetric quantization)

#### xtsis-nn_transpose_conv_params

Transpose convolution layer parameters.

```c
typedef struct {
    int32_t          input_offset;
    int32_t          output_offset;
    xtsis-nn_tile    stride;
    xtsis-nn_tile    padding;
    xtsis-nn_tile    padding_offsets;  // Padding offsets
    xtsis-nn_tile    dilation;
    xtsis-nn_activation activation;
} xtsis-nn_transpose_conv_params;
```

#### xtsis-nn_dw_conv_params

Depthwise convolution layer parameters.

```c
typedef struct {
    int32_t          input_offset;
    int32_t          output_offset;
    int32_t          ch_mult;       // Channel multiplier: ch_mult * in_ch = out_ch
    xtsis-nn_tile    stride;
    xtsis-nn_tile    padding;
    xtsis-nn_tile    dilation;
    xtsis-nn_activation activation;
} xtsis-nn_dw_conv_params;
```

#### xtsis-nn_pool_params

Pooling layer parameters.

```c
typedef struct {
    xtsis-nn_tile       stride;
    xtsis-nn_tile       padding;
    xtsis-nn_activation activation;
} xtsis-nn_pool_params;
```

#### xtsis-nn_fc_params

Fully connected layer parameters.

```c
typedef struct {
    int32_t          input_offset;
    int32_t          filter_offset;
    int32_t          output_offset;
    xtsis-nn_activation activation;
} xtsis-nn_fc_params;
```

#### xtsis-nn_bmm_params

Batch matrix multiplication parameters.

```c
typedef struct {
    const bool       adj_x;      // Whether to transpose input X
    const bool       adj_y;      // Whether to transpose input Y
    xtsis-nn_fc_params fc_params; // Fully connected layer parameters
} xtsis-nn_bmm_params;
```

#### xtsis-nn_svdf_params

SVDF layer parameters.

```c
typedef struct {
    int32_t          rank;
    int32_t          input_offset;
    int32_t          output_offset;
    xtsis-nn_activation input_activation;
    xtsis-nn_activation output_activation;
} xtsis-nn_svdf_params;
```

#### xtsis-nn_transpose_params

Transpose layer parameters.

```c
typedef struct {
    const int32_t    num_dims;       // Number of dimensions
    const uint32_t  *permutations;   // Dimension permutation array
} xtsis-nn_transpose_params;
```

### 3.4 Softmax Lookup Tables

#### xtsis-nn_softmax_lut_s16

```c
typedef struct {
    const int16_t *exp_lut;         // Exponential lookup table
    const int16_t *one_by_one_lut;  // 1/(1+x) lookup table
} xtsis-nn_softmax_lut_s16;
```

### 3.5 LSTM Structs

#### xtsis-nn_lstm_dims

```c
typedef struct {
    int32_t max_time;
    int32_t num_inputs;
    int32_t num_batches;
    int32_t num_outputs;
} xtsis-nn_lstm_dims;
```

#### xtsis-nn_lstm_gate

```c
typedef struct {
    int32_t    input_multiplier;
    int32_t    input_shift;
    const void *input_weights;
    const void *input_effective_bias;   // bias + pre-computed kernel_sum * lhs_offset

    int32_t    hidden_multiplier;
    int32_t    hidden_shift;
    const void *hidden_weights;
    const void *hidden_effective_bias;

    const void *bias;
    riscv_nn_activation_type activation_type;
} xtsis-nn_lstm_gate;
```

#### xtsis-nn_lstm_params

```c
typedef struct {
    int32_t time_major;                // 0 = batch first, 1 = time first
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

    xtsis-nn_lstm_gate forget_gate;
    xtsis-nn_lstm_gate input_gate;
    xtsis-nn_lstm_gate cell_gate;
    xtsis-nn_lstm_gate output_gate;
} xtsis-nn_lstm_params;
```

#### xtsis-nn_lstm_context

```c
typedef struct {
    void *temp1;
    void *temp2;
    void *cell_state;
} xtsis-nn_lstm_context;
```

---

## 4. Convolution Functions

### 4.1 Wrapper Functions (recommended)

Wrapper functions automatically select the optimal kernel (1x1 fast, 1xN, or generic convolution).

```c
riscv_xtsis-nn_status riscv_convolve_wrapper_s4(
    const xtsis-nn_context *ctx,
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,       // [N, H, W, C_IN]
    const int8_t *input_data,              // int8 activations
    const xtsis-nn_dims *filter_dims,      // [C_OUT, HK, WK, C_IN]
    const int8_t *filter_data,             // int4 weights (two int4 packed into one int8)
    const xtsis-nn_dims *bias_dims,        // [C_OUT]
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,      // [N, H, W, C_OUT]
    int8_t *output_data);

riscv_xtsis-nn_status riscv_convolve_wrapper_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);

riscv_xtsis-nn_status riscv_convolve_wrapper_s16(
    const xtsis-nn_context *ctx,
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int16_t *input_data,             // int16 activations
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,             // int8 weights
    const xtsis-nn_dims *bias_dims,
    const xtsis-nn_bias_data *bias_data,   // int32 or int64 bias
    const xtsis-nn_dims *output_dims,
    int16_t *output_data);
```

### 4.2 Basic Convolution Functions

```c
riscv_xtsis-nn_status riscv_convolve_s4(
    const xtsis-nn_context *ctx,
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,             // int4 packed weights
    const xtsis-nn_dims *bias_dims,
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);

riscv_xtsis-nn_status riscv_convolve_even_s4(
    ...);  // Optimized variant for even input channels; same parameters as riscv_convolve_s4

riscv_xtsis-nn_status riscv_convolve_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,
    const int32_t *bias_data,
    const xtsis-nn_dims *upscale_dims,     // Upscale dims (set to 2 to insert zeros along h/w)
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);

riscv_xtsis-nn_status riscv_convolve_s16(
    const xtsis-nn_context *ctx,
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int16_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,
    const xtsis-nn_bias_data *bias_data,
    const xtsis-nn_dims *output_dims,
    int16_t *output_data);
```

### 4.3 1x1 Convolution (Fast Variant)

Used when the kernel is 1x1 with stride=1; skips im2col and runs matrix multiplication directly.

```c
riscv_xtsis-nn_status riscv_convolve_1x1_s4_fast(
    const xtsis-nn_context *ctx,
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);

riscv_xtsis-nn_status riscv_convolve_1x1_s4(
    ...);  // Parameters as above

riscv_xtsis-nn_status riscv_convolve_1x1_s8_fast(
    ...);  // Parameters as above (filter_data is int8)

riscv_xtsis-nn_status riscv_convolve_1x1_s8(
    ...);  // Parameters as above
```

### 4.4 1xN Convolution

Optimized implementation for 1D convolution kernels.

```c
riscv_xtsis-nn_status riscv_convolve_1_x_n_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);

riscv_xtsis-nn_status riscv_convolve_1_x_n_s4(
    ...);  // Parameters as above (filter_data is int4 packed)
```

### 4.5 Convolution Buffer Size Queries

```c
// Basic convolution
int32_t riscv_convolve_s4_get_buffer_size(
    const xtsis-nn_dims *input_dims, const xtsis-nn_dims *filter_dims);
int32_t riscv_convolve_s8_get_buffer_size(
    const xtsis-nn_dims *input_dims, const xtsis-nn_dims *filter_dims);
int32_t riscv_convolve_s16_get_buffer_size(
    const xtsis-nn_dims *input_dims, const xtsis-nn_dims *filter_dims);

// Wrapper (auto kernel selection)
int32_t riscv_convolve_wrapper_s4_get_buffer_size(
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_dims *input_dims,
    const xtsis-nn_dims *filter_dims,
    const xtsis-nn_dims *output_dims);
int32_t riscv_convolve_wrapper_s4_get_buffer_size_dsp(...);  // DSP variant
int32_t riscv_convolve_wrapper_s8_get_buffer_size(...);
int32_t riscv_convolve_wrapper_s8_get_buffer_size_dsp(...);
int32_t riscv_convolve_wrapper_s16_get_buffer_size(...);
int32_t riscv_convolve_wrapper_s16_get_buffer_size_dsp(...);

// 1x1 fast variant
int32_t riscv_convolve_1x1_s4_fast_get_buffer_size(const xtsis-nn_dims *input_dims);
int32_t riscv_convolve_1x1_s8_fast_get_buffer_size(const xtsis-nn_dims *input_dims);

// 1xN
int32_t riscv_convolve_1_x_n_s8_get_buffer_size(
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_dims *input_dims,
    const xtsis-nn_dims *filter_dims,
    const xtsis-nn_dims *output_dims);
int32_t riscv_convolve_1_x_n_s4_get_buffer_size(
    const xtsis-nn_conv_params *conv_params,
    const xtsis-nn_dims *input_dims,
    const xtsis-nn_dims *filter_dims,
    const xtsis-nn_dims *output_dims);
```

---

## 5. Depthwise Convolution Functions

### 5.1 Wrapper Functions (recommended)

```c
riscv_xtsis-nn_status riscv_depthwise_conv_wrapper_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_dw_conv_params *dw_conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,       // [N, H, W, C_IN]
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,      // [1, HK, WK, C_OUT]
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,        // [C_OUT]
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,      // [N, H, W, C_OUT]
    int8_t *output_data);

riscv_xtsis-nn_status riscv_depthwise_conv_wrapper_s4(
    ...);  // Parameters as above (filter_data is int4 packed)

riscv_xtsis-nn_status riscv_depthwise_conv_wrapper_s16(
    const xtsis-nn_context *ctx,
    const xtsis-nn_dw_conv_params *dw_conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int16_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,
    const int64_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int16_t *output_data);
```

### 5.2 Basic Depthwise Convolution Functions

```c
riscv_xtsis-nn_status riscv_depthwise_conv_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_dw_conv_params *dw_conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims, const int8_t *input_data,
    const xtsis-nn_dims *filter_dims, const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims, const int32_t *bias_data,
    const xtsis-nn_dims *output_dims, int8_t *output_data);

riscv_xtsis-nn_status riscv_depthwise_conv_s4(...);   // int4 packed weights

riscv_xtsis-nn_status riscv_depthwise_conv_s16(
    const xtsis-nn_context *ctx,
    const xtsis-nn_dw_conv_params *dw_conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims, const int16_t *input_data,
    const xtsis-nn_dims *filter_dims, const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims, const int64_t *bias_data,
    const xtsis-nn_dims *output_dims, int16_t *output_data);
```

### 5.3 Optimized Variants

```c
// 3x3 kernel specialized variant
riscv_xtsis-nn_status riscv_depthwise_conv_3x3_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_dw_conv_params *dw_conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims, const int8_t *input_data,
    const xtsis-nn_dims *filter_dims, const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims, const int32_t *bias_data,
    const xtsis-nn_dims *output_dims, int8_t *output_data);

// Optimized for specific depth_multiplier values
riscv_xtsis-nn_status riscv_depthwise_conv_s8_opt(...);
riscv_xtsis-nn_status riscv_depthwise_conv_s4_opt(...);

// Fast int16 variant
riscv_xtsis-nn_status riscv_depthwise_conv_fast_s16(
    const xtsis-nn_context *ctx,
    const xtsis-nn_dw_conv_params *dw_conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims, const int16_t *input_data,
    const xtsis-nn_dims *filter_dims, const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims, const int64_t *bias_data,
    const xtsis-nn_dims *output_dims, int16_t *output_data);
```

### 5.4 Depthwise Convolution Buffer Size Queries

```c
int32_t riscv_depthwise_conv_wrapper_s8_get_buffer_size(
    const xtsis-nn_dw_conv_params *dw_conv_params,
    const xtsis-nn_dims *input_dims, const xtsis-nn_dims *filter_dims, const xtsis-nn_dims *output_dims);
int32_t riscv_depthwise_conv_wrapper_s8_get_buffer_size_dsp(...);
int32_t riscv_depthwise_conv_wrapper_s4_get_buffer_size(...);
int32_t riscv_depthwise_conv_wrapper_s4_get_buffer_size_dsp(...);
int32_t riscv_depthwise_conv_wrapper_s16_get_buffer_size(...);
int32_t riscv_depthwise_conv_wrapper_s16_get_buffer_size_dsp(...);
int32_t riscv_depthwise_conv_fast_s16_get_buffer_size(
    const xtsis-nn_dims *input_dims, const xtsis-nn_dims *filter_dims);
int32_t riscv_depthwise_conv_s8_opt_get_buffer_size(
    const xtsis-nn_dims *input_dims, const xtsis-nn_dims *filter_dims);
int32_t riscv_depthwise_conv_s4_opt_get_buffer_size(
    const xtsis-nn_dims *input_dims, const xtsis-nn_dims *filter_dims);
```

---

## 6. Transpose Convolution Functions

```c
// Wrapper (recommended)
riscv_xtsis-nn_status riscv_transpose_conv_wrapper_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_context *output_ctx,    // Additional output buffer context
    const xtsis-nn_transpose_conv_params *transpose_conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims, const int8_t *input_data,
    const xtsis-nn_dims *filter_dims, const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims, const int32_t *bias_data,
    const xtsis-nn_dims *output_dims, int8_t *output_data);

// Basic implementation
riscv_xtsis-nn_status riscv_transpose_conv_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_context *output_ctx,
    const xtsis-nn_transpose_conv_params *transpose_conv_params,
    const xtsis-nn_per_channel_quant_params *quant_params,
    const xtsis-nn_dims *input_dims, const int8_t *input_data,
    const xtsis-nn_dims *filter_dims, const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims, const int32_t *bias_data,
    const xtsis-nn_dims *output_dims, int8_t *output_data);

// Buffer size queries
int32_t riscv_transpose_conv_s8_get_buffer_size(
    const xtsis-nn_transpose_conv_params *transposed_conv_params,
    const xtsis-nn_dims *input_dims, const xtsis-nn_dims *filter_dims,
    const xtsis-nn_dims *output_dims);
int32_t riscv_transpose_conv_s8_get_reverse_conv_buffer_size(
    const xtsis-nn_transpose_conv_params *transposed_conv_params,
    const xtsis-nn_dims *input_dims, const xtsis-nn_dims *filter_dims);
int32_t riscv_transpose_conv_s8_get_buffer_size_dsp(
    const xtsis-nn_dims *input_dims, const xtsis-nn_dims *filter_dims,
    const xtsis-nn_dims *output_dims);
```

---

## 7. Fully Connected Functions

### 7.1 Basic Fully Connected

```c
riscv_xtsis-nn_status riscv_fully_connected_s4(
    const xtsis-nn_context *ctx,
    const xtsis-nn_fc_params *fc_params,
    const xtsis-nn_per_tensor_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,       // [1, 1, 1, C_IN]
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,      // [C_OUT, 1, 1, C_IN]
    const int8_t *filter_data,             // int4 packed weights
    const xtsis-nn_dims *bias_dims,        // [C_OUT]
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,      // [1, 1, 1, C_OUT]
    int8_t *output_data);

riscv_xtsis-nn_status riscv_fully_connected_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_fc_params *fc_params,
    const xtsis-nn_per_tensor_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);

riscv_xtsis-nn_status riscv_fully_connected_s16(
    const xtsis-nn_context *ctx,
    const xtsis-nn_fc_params *fc_params,
    const xtsis-nn_per_tensor_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int16_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,
    const int64_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int16_t *output_data);
```

### 7.2 Per-Channel Quantized Fully Connected

```c
riscv_xtsis-nn_status riscv_fully_connected_per_channel_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_fc_params *fc_params,
    const xtsis-nn_per_channel_quant_params *quant_params,  // Per-channel quantization
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);
```

### 7.3 Wrapper Function

```c
riscv_xtsis-nn_status riscv_fully_connected_wrapper_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_fc_params *fc_params,
    const xtsis-nn_quant_params *quant_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const int8_t *filter_data,
    const xtsis-nn_dims *bias_dims,
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);
```

### 7.4 Vector Sum Helpers

```c
riscv_xtsis-nn_status riscv_vector_sum_s8(
    int32_t *vector_sum_buf,
    int32_t vector_cols,
    int32_t vector_rows,
    const int8_t *vector_data,
    const int32_t lhs_offset,
    const int32_t rhs_offset,
    const int32_t *bias_data);

riscv_xtsis-nn_status riscv_vector_sum_s8_s64(
    int64_t *vector_sum_buf,
    int32_t vector_cols,
    int32_t vector_rows,
    const int8_t *vector_data,
    const int32_t lhs_offset,
    const int64_t *bias_data);
```

### 7.5 Fully Connected Buffer Size Queries

```c
int32_t riscv_fully_connected_s8_get_buffer_size(const xtsis-nn_dims *filter_dims);
int32_t riscv_fully_connected_s8_get_buffer_size_dsp(const xtsis-nn_dims *filter_dims);
int32_t riscv_fully_connected_s16_get_buffer_size(const xtsis-nn_dims *filter_dims);
int32_t riscv_fully_connected_s16_get_buffer_size_dsp(const xtsis-nn_dims *filter_dims);
```

---

## 8. Element-wise Operations

### 8.1 Element-wise Addition

```c
riscv_xtsis-nn_status riscv_elementwise_add_s8(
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

riscv_xtsis-nn_status riscv_elementwise_add_s16(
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

### 8.2 Element-wise Multiplication

```c
riscv_xtsis-nn_status riscv_elementwise_mul_s8(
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

riscv_xtsis-nn_status riscv_elementwise_mul_s16(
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

## 9. Activation Functions

```c
// ReLU (in-place)
void riscv_relu_q7(int8_t *data, uint16_t size);
void riscv_relu_q15(int16_t *data, uint16_t size);
void riscv_relu6_s8(int8_t *data, uint16_t size);

// Generic activation (Sigmoid / Tanh, lookup-table based)
riscv_xtsis-nn_status riscv_nn_activation_s16(
    const int16_t *input,
    int16_t *output,
    const int32_t size,
    const int32_t left_shift,
    const riscv_nn_activation_type type);  // RISCV_SIGMOID or RISCV_TANH
```

**Notes:**
- `riscv_relu_q7()` / `riscv_relu_q15()`: in-place ReLU; sets negative values to zero
- `riscv_relu6_s8()`: in-place ReLU6; clips to the [0, 6] quantized range
- `riscv_nn_activation_s16()`: implements Sigmoid or Tanh selected by the activation type enum

---

## 10. Pooling Functions

### 10.1 Average Pooling

```c
riscv_xtsis-nn_status riscv_avgpool_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_pool_params *pool_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,      // Pooling window size
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);

riscv_xtsis-nn_status riscv_avgpool_s16(
    const xtsis-nn_context *ctx,
    const xtsis-nn_pool_params *pool_params,
    const xtsis-nn_dims *input_dims,
    const int16_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const xtsis-nn_dims *output_dims,
    int16_t *output_data);

// Buffer size queries
int32_t riscv_avgpool_s8_get_buffer_size(const int dim_dst_width, const int ch_src);
int32_t riscv_avgpool_s8_get_buffer_size_dsp(const int dim_dst_width, const int ch_src);
int32_t riscv_avgpool_s16_get_buffer_size(const int dim_dst_width, const int ch_src);
int32_t riscv_avgpool_s16_get_buffer_size_dsp(const int dim_dst_width, const int ch_src);
```

### 10.2 Max Pooling

```c
riscv_xtsis-nn_status riscv_max_pool_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_pool_params *pool_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);

riscv_xtsis-nn_status riscv_max_pool_s16(
    const xtsis-nn_context *ctx,
    const xtsis-nn_pool_params *pool_params,
    const xtsis-nn_dims *input_dims,
    const int16_t *input_data,
    const xtsis-nn_dims *filter_dims,
    const xtsis-nn_dims *output_dims,
    int16_t *output_data);
```

**Note:** Max pooling does not require an additional buffer; `ctx.buf` may be set to `NULL`.

---

## 11. Softmax Functions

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

// int16 → int16 (lookup-table based)
riscv_xtsis-nn_status riscv_softmax_s16(
    const int16_t *input,
    const int32_t num_rows,
    const int32_t row_size,
    const int32_t mult,
    const int32_t shift,
    const xtsis-nn_softmax_lut_s16 *softmax_params,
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

## 12. LSTM Functions

```c
riscv_xtsis-nn_status riscv_lstm_unidirectional_s8(
    const int8_t *input,
    int8_t *output,
    const xtsis-nn_lstm_params *params,
    xtsis-nn_lstm_context *buffers);

riscv_xtsis-nn_status riscv_lstm_unidirectional_s16(
    const int16_t *input,
    int16_t *output,
    const xtsis-nn_lstm_params *params,
    xtsis-nn_lstm_context *buffers);
```

**Usage notes:**
- `params` must fully populate the weights, biases, and quantization parameters of all 4 gates (forget / input / cell / output)
- `buffers` are pre-allocated by the caller and contain the `temp1`, `temp2`, and `cell_state` buffers
- `params->time_major` controls the input dimension order

---

## 13. SVDF Functions

```c
riscv_xtsis-nn_status riscv_svdf_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_context *input_ctx,
    const xtsis-nn_context *output_ctx,
    const xtsis-nn_svdf_params *svdf_params,
    const xtsis-nn_per_tensor_quant_params *input_quant_params,
    const xtsis-nn_per_tensor_quant_params *output_quant_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *state_dims,
    int8_t *state_data,
    const xtsis-nn_dims *weights_feature_dims,
    const int8_t *weights_feature_data,
    const xtsis-nn_dims *weights_time_dims,
    const int8_t *weights_time_data,
    const xtsis-nn_dims *bias_dims,
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);

riscv_xtsis-nn_status riscv_svdf_state_s16_s8(
    const xtsis-nn_context *input_ctx,
    const xtsis-nn_context *output_ctx,
    const xtsis-nn_svdf_params *svdf_params,
    const xtsis-nn_per_tensor_quant_params *input_quant_params,
    const xtsis-nn_per_tensor_quant_params *output_quant_params,
    const xtsis-nn_dims *input_dims,
    const int8_t *input_data,
    const xtsis-nn_dims *state_dims,
    int16_t *state_data,
    const xtsis-nn_dims *weights_feature_dims,
    const int8_t *weights_feature_data,
    const xtsis-nn_dims *weights_time_dims,
    const int16_t *weights_time_data,
    const xtsis-nn_dims *bias_dims,
    const int32_t *bias_data,
    const xtsis-nn_dims *output_dims,
    int8_t *output_data);

// Buffer size queries
int32_t riscv_svdf_s8_get_buffer_size(const xtsis-nn_dims *filter_dims);
int32_t riscv_svdf_s8_get_buffer_size_dsp(const xtsis-nn_dims *filter_dims);
```

---

## 14. Batch Matrix Multiplication Functions

```c
riscv_xtsis-nn_status riscv_batch_matmul_s8(
    const xtsis-nn_context *ctx,
    const xtsis-nn_bmm_params *bmm_params,
    const xtsis-nn_per_tensor_quant_params *quant_params,
    const xtsis-nn_dims *input_lhs_dims,
    const int8_t *input_lhs,
    const xtsis-nn_dims *input_rhs_dims,
    const int8_t *input_rhs,
    const xtsis-nn_dims *output_dims,
    int8_t *output);

riscv_xtsis-nn_status riscv_batch_matmul_s16(
    const xtsis-nn_context *ctx,
    const xtsis-nn_bmm_params *bmm_params,
    const xtsis-nn_per_tensor_quant_params *quant_params,
    const xtsis-nn_dims *input_lhs_dims,
    const int16_t *input_lhs,
    const xtsis-nn_dims *input_rhs_dims,
    const int16_t *input_rhs,
    const xtsis-nn_dims *output_dims,
    int16_t *output);
```

---

## 15. Tensor Operation Functions

### 15.1 Reshape

```c
void riscv_reshape_s8(const int8_t *input, int8_t *output, const uint32_t total_size);
```

**Note:** Pure data copy; the in-memory data order is not changed.

### 15.2 Transpose

```c
riscv_xtsis-nn_status riscv_transpose_s8(
    const int8_t *input_data,
    int8_t *output_data,
    const xtsis-nn_dims *input_dims,
    const xtsis-nn_dims *output_dims,
    const xtsis-nn_transpose_params *params);  // Dimension permutation parameters
```

### 15.3 Padding

```c
riscv_xtsis-nn_status riscv_pad_s8(
    const int8_t *input,
    int8_t *output,
    const int8_t pad_value,
    const xtsis-nn_dims *input_size,
    const xtsis-nn_dims *pre_pad,          // Front-side padding for each dimension
    const xtsis-nn_dims *post_pad);        // Back-side padding for each dimension
```

### 15.4 Concatenation

Concatenate tensors along different dimensions:

```c
// Concatenation along the width (W) dimension
void riscv_concatenation_s8_x(
    const int8_t *input,
    const uint16_t input_x,
    const uint16_t input_y,
    const uint16_t input_z,
    const uint16_t input_w,
    int8_t *output,
    const uint16_t output_x,
    const uint32_t offset_x);

// Concatenation along the height (H) dimension
void riscv_concatenation_s8_y(
    const int8_t *input,
    const uint16_t input_x,
    const uint16_t input_y,
    const uint16_t input_z,
    const uint16_t input_w,
    int8_t *output,
    const uint16_t output_y,
    const uint32_t offset_y);

// Concatenation along the channel (C) dimension
void riscv_concatenation_s8_z(
    const int8_t *input,
    const uint16_t input_x,
    const uint16_t input_y,
    const uint16_t input_z,
    const uint16_t input_w,
    int8_t *output,
    const uint16_t output_z,
    const uint32_t offset_z);

// Concatenation along the batch (N) dimension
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

## 16. Minimum / Maximum Functions

```c
riscv_xtsis-nn_status riscv_minimum_s8(
    const xtsis-nn_context *ctx,
    const int8_t *input_1_data,
    const xtsis-nn_dims *input_1_dims,
    const int8_t *input_2_data,
    const xtsis-nn_dims *input_2_dims,
    int8_t *output_data,
    const xtsis-nn_dims *output_dims);

riscv_xtsis-nn_status riscv_maximum_s8(
    const xtsis-nn_context *ctx,
    const int8_t *input_1_data,
    const xtsis-nn_dims *input_1_dims,
    const int8_t *input_2_data,
    const xtsis-nn_dims *input_2_dims,
    int8_t *output_data,
    const xtsis-nn_dims *output_dims);
```

---

## Appendix A: Usage Examples

### A.1 Complete int8 Convolution Example

```c
#include "riscv_nnfunctions.h"

void conv2d_example(void)
{
    // 1. Define parameters
    xtsis-nn_conv_params conv_params = {
        .input_offset  = 128,  // -zero_point
        .output_offset = -128,
        .stride  = { .w = 1, .h = 1 },
        .padding = { .w = 1, .h = 1 },
        .dilation = { .w = 1, .h = 1 },
        .activation = { .min = -128, .max = 127 },
    };

    // 2. Define dimensions
    xtsis-nn_dims input_dims  = { .n = 1, .h = 32, .w = 32, .c = 3 };
    xtsis-nn_dims filter_dims = { .n = 16, .h = 3, .w = 3, .c = 3 };
    xtsis-nn_dims bias_dims   = { .n = 16 };
    xtsis-nn_dims output_dims = { .n = 1, .h = 32, .w = 32, .c = 16 };

    // 3. Quantization parameters (per-channel)
    int32_t multipliers[16] = { /* ... */ };
    int32_t shifts[16]      = { /* ... */ };
    xtsis-nn_per_channel_quant_params quant = {
        .multiplier = multipliers, .shift = shifts
    };

    // 4. Query and allocate the buffer
    int32_t buf_size = riscv_convolve_wrapper_s8_get_buffer_size(
        &conv_params, &input_dims, &filter_dims, &output_dims);
    uint8_t buffer[buf_size];
    xtsis-nn_context ctx = { .buf = buffer, .size = buf_size };

    // 5. Run inference
    riscv_xtsis-nn_status status = riscv_convolve_wrapper_s8(
        &ctx, &conv_params, &quant,
        &input_dims, input_data,
        &filter_dims, filter_data,
        &bias_dims, bias_data,
        &output_dims, output_data);

    if (status != RISCV_XTSIS_NN_SUCCESS) {
        // Error handling
    }
}
```

### A.2 When to Use the _dsp Buffer Functions

```c
// When cross-compiling on a host machine, the compiler cannot detect whether
// the target supports DSP, so use the _dsp-suffixed version to force the
// DSP-path buffer size:
int32_t buf_size = riscv_convolve_wrapper_s8_get_buffer_size_dsp(
    &conv_params, &input_dims, &filter_dims, &output_dims);

// When compiling directly on a target RISC-V, simply use the standard
// version; the library auto-selects based on the RISCV_MATH_DSP macro:
int32_t buf_size = riscv_convolve_wrapper_s8_get_buffer_size(
    &conv_params, &input_dims, &filter_dims, &output_dims);
```

---

## Appendix B: Function Index

All public functions listed in alphabetical order:

| Function | Category | Return type |
|--------|------|----------|
| `riscv_avgpool_s16` | Pooling | `riscv_xtsis-nn_status` |
| `riscv_avgpool_s16_get_buffer_size` | Pooling | `int32_t` |
| `riscv_avgpool_s16_get_buffer_size_dsp` | Pooling | `int32_t` |
| `riscv_avgpool_s8` | Pooling | `riscv_xtsis-nn_status` |
| `riscv_avgpool_s8_get_buffer_size` | Pooling | `int32_t` |
| `riscv_avgpool_s8_get_buffer_size_dsp` | Pooling | `int32_t` |
| `riscv_batch_matmul_s16` | Batch MatMul | `riscv_xtsis-nn_status` |
| `riscv_batch_matmul_s8` | Batch MatMul | `riscv_xtsis-nn_status` |
| `riscv_concatenation_s8_w` | Concatenation | `void` |
| `riscv_concatenation_s8_x` | Concatenation | `void` |
| `riscv_concatenation_s8_y` | Concatenation | `void` |
| `riscv_concatenation_s8_z` | Concatenation | `void` |
| `riscv_convolve_1_x_n_s4` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_1_x_n_s4_get_buffer_size` | Convolution | `int32_t` |
| `riscv_convolve_1_x_n_s8` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_1_x_n_s8_get_buffer_size` | Convolution | `int32_t` |
| `riscv_convolve_1x1_s4` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_1x1_s4_fast` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_1x1_s4_fast_get_buffer_size` | Convolution | `int32_t` |
| `riscv_convolve_1x1_s8` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_1x1_s8_fast` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_1x1_s8_fast_get_buffer_size` | Convolution | `int32_t` |
| `riscv_convolve_even_s4` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_s16` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_s16_get_buffer_size` | Convolution | `int32_t` |
| `riscv_convolve_s4` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_s4_get_buffer_size` | Convolution | `int32_t` |
| `riscv_convolve_s8` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_s8_get_buffer_size` | Convolution | `int32_t` |
| `riscv_convolve_wrapper_s16` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_wrapper_s16_get_buffer_size` | Convolution | `int32_t` |
| `riscv_convolve_wrapper_s16_get_buffer_size_dsp` | Convolution | `int32_t` |
| `riscv_convolve_wrapper_s4` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_wrapper_s4_get_buffer_size` | Convolution | `int32_t` |
| `riscv_convolve_wrapper_s4_get_buffer_size_dsp` | Convolution | `int32_t` |
| `riscv_convolve_wrapper_s8` | Convolution | `riscv_xtsis-nn_status` |
| `riscv_convolve_wrapper_s8_get_buffer_size` | Convolution | `int32_t` |
| `riscv_convolve_wrapper_s8_get_buffer_size_dsp` | Convolution | `int32_t` |
| `riscv_depthwise_conv_3x3_s8` | Depthwise Conv | `riscv_xtsis-nn_status` |
| `riscv_depthwise_conv_fast_s16` | Depthwise Conv | `riscv_xtsis-nn_status` |
| `riscv_depthwise_conv_fast_s16_get_buffer_size` | Depthwise Conv | `int32_t` |
| `riscv_depthwise_conv_s16` | Depthwise Conv | `riscv_xtsis-nn_status` |
| `riscv_depthwise_conv_s4` | Depthwise Conv | `riscv_xtsis-nn_status` |
| `riscv_depthwise_conv_s4_opt` | Depthwise Conv | `riscv_xtsis-nn_status` |
| `riscv_depthwise_conv_s4_opt_get_buffer_size` | Depthwise Conv | `int32_t` |
| `riscv_depthwise_conv_s8` | Depthwise Conv | `riscv_xtsis-nn_status` |
| `riscv_depthwise_conv_s8_opt` | Depthwise Conv | `riscv_xtsis-nn_status` |
| `riscv_depthwise_conv_s8_opt_get_buffer_size` | Depthwise Conv | `int32_t` |
| `riscv_depthwise_conv_wrapper_s16` | Depthwise Conv | `riscv_xtsis-nn_status` |
| `riscv_depthwise_conv_wrapper_s16_get_buffer_size` | Depthwise Conv | `int32_t` |
| `riscv_depthwise_conv_wrapper_s16_get_buffer_size_dsp` | Depthwise Conv | `int32_t` |
| `riscv_depthwise_conv_wrapper_s4` | Depthwise Conv | `riscv_xtsis-nn_status` |
| `riscv_depthwise_conv_wrapper_s4_get_buffer_size` | Depthwise Conv | `int32_t` |
| `riscv_depthwise_conv_wrapper_s4_get_buffer_size_dsp` | Depthwise Conv | `int32_t` |
| `riscv_depthwise_conv_wrapper_s8` | Depthwise Conv | `riscv_xtsis-nn_status` |
| `riscv_depthwise_conv_wrapper_s8_get_buffer_size` | Depthwise Conv | `int32_t` |
| `riscv_depthwise_conv_wrapper_s8_get_buffer_size_dsp` | Depthwise Conv | `int32_t` |
| `riscv_elementwise_add_s16` | Element-wise | `riscv_xtsis-nn_status` |
| `riscv_elementwise_add_s8` | Element-wise | `riscv_xtsis-nn_status` |
| `riscv_elementwise_mul_s16` | Element-wise | `riscv_xtsis-nn_status` |
| `riscv_elementwise_mul_s8` | Element-wise | `riscv_xtsis-nn_status` |
| `riscv_fully_connected_per_channel_s8` | Fully Connected | `riscv_xtsis-nn_status` |
| `riscv_fully_connected_s16` | Fully Connected | `riscv_xtsis-nn_status` |
| `riscv_fully_connected_s16_get_buffer_size` | Fully Connected | `int32_t` |
| `riscv_fully_connected_s16_get_buffer_size_dsp` | Fully Connected | `int32_t` |
| `riscv_fully_connected_s4` | Fully Connected | `riscv_xtsis-nn_status` |
| `riscv_fully_connected_s8` | Fully Connected | `riscv_xtsis-nn_status` |
| `riscv_fully_connected_s8_get_buffer_size` | Fully Connected | `int32_t` |
| `riscv_fully_connected_s8_get_buffer_size_dsp` | Fully Connected | `int32_t` |
| `riscv_fully_connected_wrapper_s8` | Fully Connected | `riscv_xtsis-nn_status` |
| `riscv_lstm_unidirectional_s16` | LSTM | `riscv_xtsis-nn_status` |
| `riscv_lstm_unidirectional_s8` | LSTM | `riscv_xtsis-nn_status` |
| `riscv_max_pool_s16` | Pooling | `riscv_xtsis-nn_status` |
| `riscv_max_pool_s8` | Pooling | `riscv_xtsis-nn_status` |
| `riscv_maximum_s8` | Maximum | `riscv_xtsis-nn_status` |
| `riscv_minimum_s8` | Minimum | `riscv_xtsis-nn_status` |
| `riscv_nn_activation_s16` | Activation | `riscv_xtsis-nn_status` |
| `riscv_pad_s8` | Padding | `riscv_xtsis-nn_status` |
| `riscv_relu6_s8` | Activation | `void` |
| `riscv_relu_q15` | Activation | `void` |
| `riscv_relu_q7` | Activation | `void` |
| `riscv_reshape_s8` | Reshape | `void` |
| `riscv_softmax_s16` | Softmax | `riscv_xtsis-nn_status` |
| `riscv_softmax_s8` | Softmax | `void` |
| `riscv_softmax_s8_s16` | Softmax | `void` |
| `riscv_softmax_u8` | Softmax | `void` |
| `riscv_svdf_s8` | SVDF | `riscv_xtsis-nn_status` |
| `riscv_svdf_s8_get_buffer_size` | SVDF | `int32_t` |
| `riscv_svdf_s8_get_buffer_size_dsp` | SVDF | `int32_t` |
| `riscv_svdf_state_s16_s8` | SVDF | `riscv_xtsis-nn_status` |
| `riscv_transpose_conv_s8` | Transpose Conv | `riscv_xtsis-nn_status` |
| `riscv_transpose_conv_s8_get_buffer_size` | Transpose Conv | `int32_t` |
| `riscv_transpose_conv_s8_get_buffer_size_dsp` | Transpose Conv | `int32_t` |
| `riscv_transpose_conv_s8_get_reverse_conv_buffer_size` | Transpose Conv | `int32_t` |
| `riscv_transpose_conv_wrapper_s8` | Transpose Conv | `riscv_xtsis-nn_status` |
| `riscv_transpose_s8` | Transpose | `riscv_xtsis-nn_status` |
| `riscv_vector_sum_s8` | Fully Connected | `riscv_xtsis-nn_status` |
| `riscv_vector_sum_s8_s64` | Fully Connected | `riscv_xtsis-nn_status` |
