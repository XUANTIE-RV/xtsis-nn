/*
 * Startup for E907fdp baremetal benchmarks on Xuantie FPGA (smartl bitstream).
 *
 * Aligned with rtos_sdk:
 *   components/chip_riscv_dummy/src/arch/e907fdp/startup.S
 *   components/chip_riscv_dummy/src/arch/e907fdp/system.c   (SystemInit)
 *   components/chip_riscv_dummy/src/sys/feature.c           (cpu_features_init for E907)
 *
 * Boot flow:
 *   _start -> Reset_Handler
 *     1. set gp / sp (mainstack), mscratch = irqstack
 *     2. set mtvec (direct trap) and mtvt (CLIC vector base)
 *     3. zero s0  (frame-pointer chain sentinel for unwinder)
 *     4. cpu_features_init equivalent (E907 path):
 *          mxstatus = 0x00440800   (MAEE + MM + theadisaee + MHRD)
 *          mhint    = 0x0000600c   (BPE/RAS/IBPE hints)
 *          mhcr     = 0x0000103c   (BTB+BPE+RS+WA+DAE+IBPE; I/D cache OFF)
 *     5. enable I/D cache (mhcr |= 0x3, matching rtos_sdk cache_init)
 *     6. enable FPU (mstatus.FS = 01, Initial)
 *     7. zero .bss
 *     8. call main
 *
 * Cache is enabled AFTER the GDB load completes: the GDB script disables
 * cache (`set $mhcr = 0`) and loads the ELF into SRAM, then sets PC to
 * Reset_Handler and continues.  By this point, code/data is safely in
 * memory, so enabling cache here is correct and matches the rtos_sdk flow
 * (cpu_features_init -> cache_init -> csi_dcache_enable + csi_icache_enable).
 */

#ifndef CONFIG_ARCH_INTERRUPTSTACK
#define CONFIG_ARCH_INTERRUPTSTACK  4096
#endif
#ifndef CONFIG_ARCH_MAINSTACK
#define CONFIG_ARCH_MAINSTACK       16384
#endif

/* CSR bit definitions */
#define MSTATUS_FS_INITIAL  (1 << 13)   /* mstatus.FS = 01, Initial */

/* T-Head custom CSR numbers */
#define CSR_MXSTATUS    0x7c0
#define CSR_MHCR        0x7c1
#define CSR_MHINT       0x7c5

/* Values copied verbatim from rtos_sdk feature.c, E907 path. */
#define E907_MXSTATUS_VAL   0x00440800
#define E907_MHINT_VAL      0x0000600c
#define E907_MHCR_VAL       (0x103f & ~0x3)    /* = 0x103c, cache OFF */
#define E907_MHCR_CACHE_EN  0x3                /* bit 0 = IE, bit 1 = DE */

/* mcause exception codes */
#define EXC_MISALIGNED_LOAD   4
#define EXC_MISALIGNED_STORE  6

    .section .vectors, "aw", @progbits
    .align  6
    .globl  __Vectors
    .type   __Vectors, @object
__Vectors:
    /* 16 core trap entries — all routed to Default_Handler. */
    .rept   16
    .long   Default_Handler
    .endr
    /* 64 external interrupts — also Default_Handler (benchmarks don't use IRQs). */
    .rept   64
    .long   Default_Handler
    .endr
    .size   __Vectors, . - __Vectors

    .section .text.entry, "ax", @progbits
    .align  2
    .globl  _start
_start:
    j       Reset_Handler
    .align  2
    .long   0x594B5343      /* "CSKY" magic kept for tooling compatibility */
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

    /* ---- Trap vector: point to misaligned-aware handler ---- */
    la      a0, Default_Handler
    ori     a0, a0, 3
    csrw    mtvec, a0

    /* ---- CLIC vector table base ---- */
    la      a0, __Vectors
    csrw    mtvt, a0

    /* ---- Stacks: mscratch holds IRQ sp, sp = mainstack (KERNEL_NONE) ---- */
    la      sp, g_top_irqstack
    csrw    mscratch, sp
    la      sp, g_top_mainstack

    /* Frame-pointer chain sentinel — matches rtos_sdk startup. */
    li      s0, 0

    /* ---- cpu_features_init (E907 path, copied from feature.c) ---- */
    li      a0, E907_MXSTATUS_VAL
    csrw    CSR_MXSTATUS, a0

    /* SystemInit (system.c): mxstatus |= (1<<22 | 1<<15) [rtos_sdk]
     * Enable hardware misaligned access on R1S3P5 FPGA (bit31+30). */
    li      a0, 0xc0408000
    csrs    CSR_MXSTATUS, a0


    li      a0, E907_MHINT_VAL
    csrw    CSR_MHINT, a0

    li      a0, E907_MHCR_VAL
    csrw    CSR_MHCR, a0

    /* ---- Enable I/D cache (matching rtos_sdk cache_init) ---- */
    li      a0, E907_MHCR_CACHE_EN
    csrs    CSR_MHCR, a0

    /* ---- Enable FPU (mstatus.FS = Initial) ---- */
    li      a0, MSTATUS_FS_INITIAL
    csrs    mstatus, a0

    /* ---- Zero .bss ---- */
    la      a0, __bss_start__
    la      a1, __bss_end__
1:
    bgeu    a0, a1, 2f
    sw      zero, 0(a0)
    addi    a0, a0, 4
    j       1b
2:

    /* ---- Jump to main ---- */
    call    main

__exit:
    j       __exit
    .size   Reset_Handler, . - Reset_Handler

/* Default handler: unhandled exceptions hang here. */
    .align  6
    .weak   Default_Handler
    .type   Default_Handler, %function
Default_Handler:
    j       Default_Handler
    .size   Default_Handler, . - Default_Handler

/* ---- Stacks ---- */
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
