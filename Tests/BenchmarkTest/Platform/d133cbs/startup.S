/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 C-SKY Microsystems Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Minimal startup for e907fp baremetal benchmarks.
 * Includes hardware initialization needed for real FPGA (cache, FPU, etc.)
 */

#ifndef CONFIG_ARCH_INTERRUPTSTACK
#define CONFIG_ARCH_INTERRUPTSTACK  4096
#endif
#ifndef CONFIG_ARCH_MAINSTACK
#define CONFIG_ARCH_MAINSTACK       16384
#endif

/* CSR definitions */
#define MSTATUS_FS_SHIFT    13
#define MXSTATUS_THEADISAEE (1 << 22)
#define MXSTATUS_MM         (1 << 15)
#define MEXSTATUS_SPUSHEN   (1 << 16)
#define MEXSTATUS_SPSWAPEN  (2 << 16)

    .section .vectors, "aw", @progbits
    .align  6
    .globl  __Vectors
    .type   __Vectors, @object
__Vectors:
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .long   Default_Handler
    .size   __Vectors, . - __Vectors

    .section .text.entry, "ax", @progbits
    .align  2
    .globl  _start
_start:
    j       Reset_Handler
    .align  2
    .long   0x594B5343
    .long   0x594B5343

    .text
    .align  2
    .global Reset_Handler
    .type   Reset_Handler, %function
Reset_Handler:
.option push
.option norelax
    la      gp, __global_pointer$
.option pop

    /* Set trap vector base (direct mode) */
    la      a0, Default_Handler
    ori     a0, a0, 3
    csrw    mtvec, a0

    /* Set vectored interrupt table base */
    la      a0, __Vectors
    csrw    mtvt, a0

    /* Stack pointer */
    la      sp, g_top_mainstack

    /* ---- Hardware init (needed for real FPGA, harmless on QEMU) ---- */

    /* Enable theadisaee & MM in mxstatus */
    csrr    a0, mxstatus
    li      a1, (MXSTATUS_THEADISAEE | MXSTATUS_MM)
    or      a0, a0, a1
    csrw    mxstatus, a0

    /* Enable FPU (mstatus.FS = 1) */
    csrr    a0, mstatus
    li      a1, (1 << MSTATUS_FS_SHIFT)
    or      a0, a0, a1
    csrw    mstatus, a0

    /* Enable SPUSHEN, disable SPSWAPEN in mexstatus */
    csrr    a0, mexstatus
    li      a1, MEXSTATUS_SPUSHEN
    or      a0, a0, a1
    li      a1, MEXSTATUS_SPSWAPEN
    not     a1, a1
    and     a0, a0, a1
    csrw    mexstatus, a0

    /* Enable I-cache and D-cache */
    csrsi   mhcr, 0x3       /* bit0=icache_en, bit1=dcache_en */

    /* ---- End hardware init ---- */

    /* Clear BSS */
    la      a0, __bss_start__
    la      a1, __bss_end__
    bgeu    a0, a1, 2f
1:
    sw      zero, 0(a0)
    addi    a0, a0, 4
    bltu    a0, a1, 1b
2:

    /* Call main */
    jal     main

__exit:
    j       __exit
    .size   Reset_Handler, . - Reset_Handler

    .align  2
    .global Default_Handler
    .weak   Default_Handler
    .type   Default_Handler, %function
Default_Handler:
    j       Default_Handler
    .size   Default_Handler, . - Default_Handler

.section .stack, "aw", @nobits
    .align  4
    .global g_base_irqstack
    .global g_top_irqstack
g_base_irqstack:
    .space  CONFIG_ARCH_INTERRUPTSTACK
g_top_irqstack:
    .align  4
    .global g_base_mainstack
    .global g_top_mainstack
g_base_mainstack:
    .space  CONFIG_ARCH_MAINSTACK
g_top_mainstack:
