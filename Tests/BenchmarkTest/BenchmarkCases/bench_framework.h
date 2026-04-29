/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 C-SKY Microsystems Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef BENCH_FRAMEWORK_H
#define BENCH_FRAMEWORK_H

#include "bench_cycle_count.h"
#include <stdint.h>
#include <stdio.h>

/* Stringify a macro value, e.g. STR(64) -> "64" */
#define _STR(x) #x
#define STR(x)  _STR(x)

#define BENCH_WARMUP_ITERATIONS 1
#define BENCH_MEASURED_ITERATIONS 5

/* CPU frequency used by case-specific code (e.g. bench_ds_cnn_s_s8) to
 * convert cycle counts to wall-clock time. Default 480 MHz (D133CBS E907).
 * Adjust this single line if the silicon runs at a different frequency. */
#define BENCH_CPU_FREQ_HZ 480000000UL

typedef struct
{
    const char *name;
    uint32_t min_cycles;
    uint32_t max_cycles;
    uint32_t avg_cycles;
    uint32_t iterations;
} bench_result_t;

static inline void bench_print_result(const bench_result_t *result)
{
    printf("BENCH_RESULT,%s,%u,%u,%u,%u\n",
           result->name,
           result->min_cycles,
           result->avg_cycles,
           result->max_cycles,
           result->iterations);
}

static inline void bench_print_shape(const char *name, const char *shape)
{
    printf("BENCH_SHAPE,%s,%s\n", name, shape);
}

#define BENCH_RUN(bench_name, setup_code, bench_code, cleanup_code)                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        bench_result_t _result;                                                                                        \
        _result.name = bench_name;                                                                                     \
        _result.iterations = BENCH_MEASURED_ITERATIONS;                                                                \
        _result.min_cycles = UINT32_MAX;                                                                               \
        _result.max_cycles = 0;                                                                                        \
        uint64_t _total_cycles = 0;                                                                                    \
                                                                                                                       \
        setup_code;                                                                                                    \
                                                                                                                       \
        /* Warmup */                                                                                                   \
        for (int _w = 0; _w < BENCH_WARMUP_ITERATIONS; _w++)                                                          \
        {                                                                                                              \
            bench_code;                                                                                                \
        }                                                                                                              \
                                                                                                                       \
        /* Measured iterations */                                                                                      \
        for (uint32_t _i = 0; _i < BENCH_MEASURED_ITERATIONS; _i++)                                                   \
        {                                                                                                              \
            uint32_t _start = bench_get_cycle();                                                                       \
            bench_code;                                                                                                \
            uint32_t _end = bench_get_cycle();                                                                         \
            uint32_t _elapsed = _end - _start;                                                                         \
            _total_cycles += _elapsed;                                                                                 \
            if (_elapsed < _result.min_cycles)                                                                         \
                _result.min_cycles = _elapsed;                                                                         \
            if (_elapsed > _result.max_cycles)                                                                         \
                _result.max_cycles = _elapsed;                                                                         \
        }                                                                                                              \
        _result.avg_cycles = (uint32_t)(_total_cycles / BENCH_MEASURED_ITERATIONS);                                    \
                                                                                                                       \
        cleanup_code;                                                                                                  \
                                                                                                                       \
        bench_print_result(&_result);                                                                                  \
    } while (0)

#define BENCH_RUN_SHAPE(bench_name, bench_shape, setup_code, bench_code, cleanup_code) \
    do {                                                                                \
        bench_print_shape(bench_name, bench_shape);                                     \
        BENCH_RUN(bench_name, setup_code, bench_code, cleanup_code);                    \
    } while (0)

#endif /* BENCH_FRAMEWORK_H */
