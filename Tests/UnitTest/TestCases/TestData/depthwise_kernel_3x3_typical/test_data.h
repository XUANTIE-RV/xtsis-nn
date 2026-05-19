/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 C-SKY Microsystems Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Benchmark-only test data: no reference output required.
 * Typical DS-CNN-S depthwise conv: input 25x5x64, filter 3x3, stride=1, pad=1, output 25x5x64.
 */
#include "biases_data.h"
#include "config_data.h"
#include "input_data.h"
#include "output_mult_data.h"
#include "output_shift_data.h"
#include "weights_data.h"
