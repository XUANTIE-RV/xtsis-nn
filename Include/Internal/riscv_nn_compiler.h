/*
 * SPDX-FileCopyrightText: Copyright 2023-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

/* ----------------------------------------------------------------------
 * Project:      Embedded Neural Network Library
 * Title:        riscv_nn_compiler.h
 * Description:  Generic compiler header
 *
 * $Date:        30 April 2026
 * $Revision:    V.1.9.0
 *
 * Target :  RISC-V Cores
 * -------------------------------------------------------------------- */

#ifndef RISCV_NN_COMPILER_H
#define RISCV_NN_COMPILER_H

/**
 *
 * @brief Compiler Macro Definitions
 *
 */

#if defined(__GNUC__)

    #ifndef __ASM
        #define __ASM __asm
    #endif
    #ifndef __INLINE
        #define __INLINE inline
    #endif
    #ifndef __STATIC_INLINE
        #define __STATIC_INLINE static inline
    #endif
    #ifndef __STATIC_FORCEINLINE
        #define __STATIC_FORCEINLINE __attribute__((always_inline)) static inline
    #endif
    #ifndef __RESTRICT
        #define __RESTRICT __restrict
    #endif

#else

    #error Unsupported compiler. Add support as needed

#endif

/**
 *
 * @brief Compiler specific diagnostic adjustment / fixes if applicable
 *
 */

#if defined(__GNUC__)
    #include <stdint.h>
#endif

/**
 *
 * @brief ACLE and Intrinsics
 *
 */

/* Common intrinsics for all architectures */
/**
  \brief   Count leading zeros
  \details Counts the number of leading zeros of a data value.
  \param [in]  value  Value to count the leading zeros
  \return             number of leading zeros in value
 */
__STATIC_FORCEINLINE uint8_t CLZ(uint32_t value)
{
    if (value == 0U)
    {
        return 32U;
    }
    return __builtin_clz(value);
}

/**
 *
 * @brief RISC-V DSP Intrinsics
 *
 */

#if defined(__riscv) && (defined(__riscv_dsp) || defined(__riscv_p) || defined(__riscv_zpn))

__STATIC_FORCEINLINE int32_t QADD(int32_t op1, int32_t op2)
{
    int32_t result;

    __ASM volatile("kaddw %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE uint32_t SADD16(uint32_t op1, uint32_t op2)
{
    uint32_t result;

    __ASM volatile("add16 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE int32_t SMULBB(uint32_t op1, uint32_t op2)
{
    int32_t result;

    __ASM volatile("smbb16 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE int32_t SMULTT(uint32_t op1, uint32_t op2)
{
    int32_t result;

    __ASM volatile("smtt16 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE int32_t SMLABB(uint32_t op1, uint32_t op2, int32_t op3)
{
    __ASM volatile("kmabb %0, %1, %2" : "+r"(op3) : "r"(op1), "r"(op2));
    return op3;
}

__STATIC_FORCEINLINE int32_t SMLATT(uint32_t op1, uint32_t op2, int32_t op3)
{
    __ASM volatile("kmatt %0, %1, %2" : "+r"(op3) : "r"(op1), "r"(op2));
    return op3;
}

__STATIC_FORCEINLINE uint32_t SXTB16(uint32_t op1)
{
    uint32_t result;

    __ASM volatile("sunpkd820 %0, %1" : "=r"(result) : "r"(op1));
    return result;
}

// ZUNPKD810: zero-extend byte0 to half0, byte1 to half1
// {byte1, byte0} -> {0x00, byte1, 0x00, byte0}
__STATIC_FORCEINLINE uint32_t ZUNPKD810(uint32_t op1)
{
    uint32_t result;

    __ASM volatile("zunpkd810 %0, %1" : "=r"(result) : "r"(op1));
    return result;
}

// SUNPKD810: sign-extend byte0 to half0, byte1 to half1
// {byte3, byte2, byte1, byte0} -> {sext(byte1), sext(byte0)}
__STATIC_FORCEINLINE uint32_t SUNPKD810(uint32_t op1)
{
    uint32_t result;

    __ASM volatile("sunpkd810 %0, %1" : "=r"(result) : "r"(op1));
    return result;
}

// SUNPKD832: sign-extend byte2 to half0, byte3 to half1
// {byte3, byte2, byte1, byte0} -> {sext(byte3), sext(byte2)}
__STATIC_FORCEINLINE uint32_t SUNPKD832(uint32_t op1)
{
    uint32_t result;

    __ASM volatile("sunpkd832 %0, %1" : "=r"(result) : "r"(op1));
    return result;
}

__STATIC_FORCEINLINE uint32_t SXTAB16(uint32_t op1, uint32_t op2)
{
    return SADD16(op1, SXTB16(op2));
}

__STATIC_FORCEINLINE uint32_t SMLAD(uint32_t op1, uint32_t op2, uint32_t op3)
{
    __ASM volatile("kmada %0, %1, %2" : "+r"(op3) : "r"(op1), "r"(op2));
    return op3;
}

// SMAQA: Signed int8x4 multiply-accumulate quad add.
// acc += Rs1.B[0]*Rs2.B[0] + Rs1.B[1]*Rs2.B[1] + Rs1.B[2]*Rs2.B[2] + Rs1.B[3]*Rs2.B[3]
// 4 int8 MACs in 1 instruction, no pack/unpack needed.
__STATIC_FORCEINLINE int32_t SMAQA(int32_t acc, int32_t op1, int32_t op2)
{
    __ASM volatile("smaqa %0, %1, %2" : "+r"(acc) : "r"(op1), "r"(op2));
    return acc;
}

// SMAQA.SU: Signed×Unsigned int8x4 multiply-accumulate quad add.
// acc += Rs1.B[i](signed) × Rs2.B[i](unsigned)
// Use case: acc += rhs(signed) × (lhs+offset)(unsigned) — eliminates rhs_sum loop.
__STATIC_FORCEINLINE int32_t SMAQA_SU(int32_t acc, int32_t op1_signed, int32_t op2_unsigned)
{
    __ASM volatile("smaqa.su %0, %1, %2" : "+r"(acc) : "r"(op1_signed), "r"(op2_unsigned));
    return acc;
}

// ADD8: SIMD 4×int8 parallel addition. Each byte is added independently.
__STATIC_FORCEINLINE int32_t ADD8(int32_t op1, int32_t op2)
{
    int32_t result;
    __ASM volatile("add8 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

// SRAI8(x, 4): SIMD 4×int8 arithmetic shift right by 4. Each byte is
// signed-shifted independently. Used for nibble sign-extension tricks
// (byte containing a 4-bit signed nibble in high position → SE byte).
__STATIC_FORCEINLINE int32_t SRAI8_4(int32_t op1)
{
    int32_t result;
    __ASM volatile("srai8 %0, %1, 4" : "=r"(result) : "r"(op1));
    return result;
}

// KWMMUL_U: signed 32×32 doubled, rounded, take high word, saturating.
// Rd = sat32(((int64_t)op1 * op2 + (1 << 30)) >> 31)
// Single-instruction replacement for the rounded "doubling high mult" used
// in requantization. Saturates only when |op1 * op2| ≥ 2^61, which ennl
// inputs do not reach in practice (multipliers ≤ INT32_MAX, accumulators
// bounded by network size).
__STATIC_FORCEINLINE int32_t KWMMUL_U(int32_t op1, int32_t op2)
{
    int32_t result;
    __ASM volatile("kwmmul.u %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}


// SMLALD: Dual 16-bit signed multiply with 64-bit accumulate.
// e907 lacks the 64-bit accumulate instruction (smalda), so we use
// two 32-bit DSP multiplies (smbb16 + smtt16) and add to the 64-bit accumulator.
__STATIC_FORCEINLINE int64_t SMLALD(uint32_t op1, uint32_t op2, int64_t acc)
{
    acc += (int32_t)SMULBB(op1, op2);
    acc += (int32_t)SMULTT(op1, op2);
    return acc;
}

__STATIC_FORCEINLINE uint32_t ROR(uint32_t op1, uint32_t op2)
{
    op2 %= 32U;
    if (op2 == 0U)
    {
        return op1;
    }

    return (op1 >> op2) | (op1 << (32U - op2));
}

__STATIC_FORCEINLINE uint32_t SXTB16_RORn(uint32_t op1, uint32_t rotate)
{
    return SXTB16(ROR(op1, rotate));
}

__STATIC_FORCEINLINE uint32_t SXTAB16_RORn(uint32_t op1, uint32_t op2, uint32_t rotate)
{
    return SXTAB16(op1, ROR(op2, rotate));
}

__STATIC_FORCEINLINE uint32_t PKBB16(uint32_t op1, uint32_t op2)
{
    uint32_t result;

    __ASM volatile("pkbb16 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE uint32_t PKBT16(uint32_t op1, uint32_t op2)
{
    uint32_t result;

    __ASM volatile("pkbt16 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE uint32_t PKTT16(uint32_t op1, uint32_t op2)
{
    uint32_t result;

    __ASM volatile("pktt16 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE uint32_t PKTB16(uint32_t op1, uint32_t op2)
{
    uint32_t result;

    __ASM volatile("pktb16 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

#define PKHBT(ARG1, ARG2, ARG3)                                                                                      \
    (((ARG3) == 0) ? PKTB16((ARG2), (ARG1))                                                                          \
                   : (((ARG3) == 16) ? PKBB16((ARG2), (ARG1))                                                        \
                                     : (((((uint32_t)(ARG1))) & 0x0000FFFFUL) |                                      \
                                        ((((uint32_t)(ARG2)) << (ARG3)) & 0xFFFF0000UL))))

#define PKHTB(ARG1, ARG2, ARG3)                                                                                      \
    (((ARG3) == 0) ? PKTB16((ARG1), (ARG2))                                                                          \
                   : (((ARG3) == 16) ? PKTT16((ARG1), (ARG2))                                                        \
                                     : (((((uint32_t)(ARG1))) & 0xFFFF0000UL) |                                      \
                                        ((((uint32_t)(ARG2)) >> (ARG3)) & 0x0000FFFFUL))))

__STATIC_FORCEINLINE uint32_t SMAX8(uint32_t op1, uint32_t op2)
{
    uint32_t result;

    __ASM volatile("smax8 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE uint32_t SMIN8(uint32_t op1, uint32_t op2)
{
    uint32_t result;

    __ASM volatile("smin8 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE uint32_t UCLIP8(uint32_t op, uint32_t imm3u)
{
    uint32_t result;

    switch (imm3u)
    {
    case 0:
        __ASM volatile("uclip8 %0, %1, 0" : "=r"(result) : "r"(op));
        break;
    case 1:
        __ASM volatile("uclip8 %0, %1, 1" : "=r"(result) : "r"(op));
        break;
    case 2:
        __ASM volatile("uclip8 %0, %1, 2" : "=r"(result) : "r"(op));
        break;
    case 3:
        __ASM volatile("uclip8 %0, %1, 3" : "=r"(result) : "r"(op));
        break;
    case 4:
        __ASM volatile("uclip8 %0, %1, 4" : "=r"(result) : "r"(op));
        break;
    case 5:
        __ASM volatile("uclip8 %0, %1, 5" : "=r"(result) : "r"(op));
        break;
    case 6:
        __ASM volatile("uclip8 %0, %1, 6" : "=r"(result) : "r"(op));
        break;
    default:
        __ASM volatile("uclip8 %0, %1, 7" : "=r"(result) : "r"(op));
        break;
    }

    return result;
}

__STATIC_FORCEINLINE uint32_t SMAX16(uint32_t op1, uint32_t op2)
{
    uint32_t result;

    __ASM volatile("smax16 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE uint32_t SMIN16(uint32_t op1, uint32_t op2)
{
    uint32_t result;

    __ASM volatile("smin16 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

__STATIC_FORCEINLINE uint32_t UMIN8(uint32_t op1, uint32_t op2)
{
    uint32_t result;

    __ASM volatile("umin8 %0, %1, %2" : "=r"(result) : "r"(op1), "r"(op2));
    return result;
}

#endif

#endif /* #ifndef RISCV_NN_COMPILER_H */
