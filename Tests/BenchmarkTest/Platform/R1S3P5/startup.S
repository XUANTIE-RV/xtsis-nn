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
    la      a0, _trap_entry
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

/* ======================================================================
 * Trap entry: routes misaligned load/store to software emulation,
 * everything else falls through to Default_Handler (hang).
 * ====================================================================== */
    .align  6
    .type   _trap_entry, %function
_trap_entry:
    addi    sp, sp, -32
    sw      t0, 0(sp)
    sw      t1, 4(sp)
    sw      t2, 8(sp)
    sw      ra, 12(sp)

    csrr    t0, mcause
    /* Check for interrupt (MSB set) — shouldn't happen, but be safe */
    bltz    t0, .Lnot_misaligned
    andi    t0, t0, 0x3FF   /* mask T-HEAD upper bits, keep exception code */
    li      t1, EXC_MISALIGNED_LOAD
    beq     t0, t1, .Lmisaligned_load
    li      t1, EXC_MISALIGNED_STORE
    beq     t0, t1, .Lmisaligned_store

.Lnot_misaligned:
    /* Not a misaligned exception — restore and fall through to hang */
    lw      t0, 0(sp)
    lw      t1, 4(sp)
    lw      t2, 8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 32
    j       Default_Handler

/* ------------------------------------------------------------------
 * Misaligned LOAD emulation
 *
 * Reads mepc to get the faulting instruction, decodes the destination
 * register and access width, performs byte-level loads, writes result
 * to the correct register, advances mepc past the instruction, and
 * returns via mret.
 *
 * Supports: lw, lh, lhu (2-byte and 4-byte loads)
 *           Also handles 4-byte T-HEAD instructions (th.lrw, th.lwia, etc.)
 *           by treating them as 4-byte loads.
 * ------------------------------------------------------------------ */
.Lmisaligned_load:
    csrr    t0, mepc        /* faulting instruction PC */
    csrr    t1, mtval       /* faulting address */

    /* Determine instruction length: 2-byte (compressed) or 4-byte */
    lhu     t2, 0(t0)       /* low 16 bits of instruction */
    andi    ra, t2, 0x3
    li      t0, 0x3
    bne     ra, t0, .Linsn_16bit

    /* ---- 32-bit instruction ---- */
    /* Load full 32-bit instruction */
    csrr    t0, mepc
    lhu     ra, 2(t0)       /* high 16 bits */
    slli    ra, ra, 16
    or      t2, t2, ra      /* t2 = full 32-bit instruction */

    /* Extract rd (bits 11:7) */
    srli    ra, t2, 7
    andi    ra, ra, 0x1f    /* ra = rd index */

    /* Determine width from opcode + funct3.
     * IMPORTANT: ra holds rd index — do NOT clobber it! */
    andi    t0, t2, 0x7f    /* t0 = opcode */
    li      t2, 0x0b        /* custom-0 (T-HEAD) */
    beq     t0, t2, .Lcheck_thead_load
    li      t2, 0x03        /* LOAD opcode */
    bne     t0, t2, .Lload_4byte  /* unknown opcode → assume 4-byte load */

    /* Standard LOAD: funct3 in bits 14:12 */
    csrr    t0, mepc
    lhu     t2, 0(t0)
    srli    t2, t2, 12
    andi    t2, t2, 0x7     /* funct3 */
    /* funct3: 0=lb, 1=lh, 2=lw, 4=lbu, 5=lhu */
    li      t0, 2
    beq     t2, t0, .Lload_4byte   /* lw */
    li      t0, 1
    beq     t2, t0, .Lload_2byte_signed   /* lh */
    li      t0, 5
    beq     t2, t0, .Lload_2byte_unsigned /* lhu */
    j       .Lload_4byte   /* fallback: treat as 4-byte */

.Lload_4byte:
    /* Load 4 bytes from t1 (misaligned addr) into t0 using byte loads */
    lbu     t0, 0(t1)
    lbu     t2, 1(t1)
    slli    t2, t2, 8
    or      t0, t0, t2
    lbu     t2, 2(t1)
    slli    t2, t2, 16
    or      t0, t0, t2
    lbu     t2, 3(t1)
    slli    t2, t2, 24
    or      t0, t0, t2
    j       .Lload_writeback

.Lload_2byte_signed:
    lbu     t0, 0(t1)
    lbu     t2, 1(t1)
    slli    t2, t2, 8
    or      t0, t0, t2
    /* Sign-extend from 16 bits */
    slli    t0, t0, 16
    srai    t0, t0, 16
    j       .Lload_writeback

.Lload_2byte_unsigned:
    lbu     t0, 0(t1)
    lbu     t2, 1(t1)
    slli    t2, t2, 8
    or      t0, t0, t2
    j       .Lload_writeback

.Linsn_16bit:
    /* Compressed 16-bit load: c.lw or c.lwsp
     * c.lw:   opcode[1:0]=00, funct3=010, rd'=bits[4:2] + 8
     * c.lwsp: opcode[1:0]=10, funct3=010, rd=bits[11:7]
     */
    andi    t0, t2, 0x3     /* opcode[1:0] */
    li      ra, 0x2
    beq     t0, ra, .Lclwsp

    /* c.lw: rd' in bits[4:2], maps to x8-x15 */
    srli    ra, t2, 2
    andi    ra, ra, 0x7
    addi    ra, ra, 8       /* ra = rd (8..15) */

    /* 4-byte load */
    lbu     t0, 0(t1)
    lbu     t2, 1(t1)
    slli    t2, t2, 8
    or      t0, t0, t2
    lbu     t2, 2(t1)
    slli    t2, t2, 16
    or      t0, t0, t2
    lbu     t2, 3(t1)
    slli    t2, t2, 24
    or      t0, t0, t2

    /* Advance mepc by 2 (compressed instruction) */
    csrr    t1, mepc
    addi    t1, t1, 2
    csrw    mepc, t1
    j       .Lwrite_rd

.Lclwsp:
    /* c.lwsp: rd in bits[11:7] */
    srli    ra, t2, 7
    andi    ra, ra, 0x1f

    lbu     t0, 0(t1)
    lbu     t2, 1(t1)
    slli    t2, t2, 8
    or      t0, t0, t2
    lbu     t2, 2(t1)
    slli    t2, t2, 16
    or      t0, t0, t2
    lbu     t2, 3(t1)
    slli    t2, t2, 24
    or      t0, t0, t2

    csrr    t1, mepc
    addi    t1, t1, 2
    csrw    mepc, t1
    j       .Lwrite_rd

.Lload_writeback:
    /* Advance mepc by 4 (32-bit instruction) */
    csrr    t1, mepc
    addi    t1, t1, 4
    csrw    mepc, t1

    /* Fall through to write rd */

.Lwrite_rd:
    /* t0 = loaded value, ra = rd index
     * Write t0 to the register indicated by ra.
     * We use a jump table to avoid needing full context save/restore. */

    /* rd=0 (x0) is hardwired zero, just skip */
    beqz    ra, .Lload_done

    /* Build jump: each entry is 2 instructions (sw-like + j) = 8 bytes */
    la      t1, .Lrd_table
    slli    t2, ra, 3       /* ra * 8 */
    add     t1, t1, t2
    jr      t1

    .align  2
.option push
.option norvc
.Lrd_table:
    /* x0  */ j .Lload_done          /* impossible, handled above */
              nop
    /* x1  */ j .Lrd_ra              /* ra is saved on stack, special */
              nop
    /* x2  */ j .Lrd_sp
              nop
    /* x3  */ mv gp, t0
              j .Lload_done
    /* x4  */ mv tp, t0
              j .Lload_done
    /* x5  */ j .Lrd_t0              /* t0 is saved on stack, special */
              nop
    /* x6  */ j .Lrd_t1              /* t1 is saved on stack, special */
              nop
    /* x7  */ j .Lrd_t2              /* t2 is saved on stack, special */
              nop
    /* x8  */ mv s0, t0
              j .Lload_done
    /* x9  */ mv s1, t0
              j .Lload_done
    /* x10 */ mv a0, t0
              j .Lload_done
    /* x11 */ mv a1, t0
              j .Lload_done
    /* x12 */ mv a2, t0
              j .Lload_done
    /* x13 */ mv a3, t0
              j .Lload_done
    /* x14 */ mv a4, t0
              j .Lload_done
    /* x15 */ mv a5, t0
              j .Lload_done
    /* x16 */ mv a6, t0
              j .Lload_done
    /* x17 */ mv a7, t0
              j .Lload_done
    /* x18 */ mv s2, t0
              j .Lload_done
    /* x19 */ mv s3, t0
              j .Lload_done
    /* x20 */ mv s4, t0
              j .Lload_done
    /* x21 */ mv s5, t0
              j .Lload_done
    /* x22 */ mv s6, t0
              j .Lload_done
    /* x23 */ mv s7, t0
              j .Lload_done
    /* x24 */ mv s8, t0
              j .Lload_done
    /* x25 */ mv s9, t0
              j .Lload_done
    /* x26 */ mv s10, t0
              j .Lload_done
    /* x27 */ mv s11, t0
              j .Lload_done
    /* x28 */ j .Lrd_t3
              nop
    /* x29 */ j .Lrd_t4
              nop
    /* x30 */ j .Lrd_t5
              nop
    /* x31 */ j .Lrd_t6
              nop

.option pop

.Lrd_ra:  sw t0, 12(sp)
          j .Lload_done
.Lrd_sp:  /* writing to sp: restore saved regs first, then set sp.
             We need t1 as temp to hold the new sp value, but must also
             restore the real t1. Solution: save new-sp to scratch slot,
             restore all regs, then load new-sp and set sp. */
          sw t0, 16(sp)   /* save loaded value (new sp) to scratch slot */
          lw t0, 0(sp)
          lw t1, 4(sp)
          lw t2, 8(sp)
          lw ra, 12(sp)
          lw sp, 16(sp)   /* set sp = new value (clobbers old stack frame) */
          mret
.Lrd_t0:  sw t0, 0(sp)     /* will be restored to t0 at .Lload_done */
          j .Lload_done
.Lrd_t1:  sw t0, 4(sp)
          j .Lload_done
.Lrd_t2:  sw t0, 8(sp)
          j .Lload_done
.Lrd_t3:  mv t3, t0
          j .Lload_done
.Lrd_t4:  mv t4, t0
          j .Lload_done
.Lrd_t5:  mv t5, t0
          j .Lload_done
.Lrd_t6:  mv t6, t0
          j .Lload_done


/* ------------------------------------------------------------------
 * T-HEAD custom-0 LOAD detection (th.lwia, th.lrw, etc.)
 * t2 = full 32-bit instruction (from earlier load)
 * t1 = mtval (faulting address)
 * ------------------------------------------------------------------ */
.Lcheck_thead_load:
    /* Re-read full instruction (t2 was clobbered by opcode check) */
    csrr    t0, mepc
    lhu     t2, 0(t0)
    lhu     t0, 2(t0)
    slli    t0, t0, 16
    or      t2, t2, t0

    /* Check bits[31:26] = 010110 (0x16) for th.lwia */
    srli    t0, t2, 26
    li      ra, 0x16
    bne     t0, ra, .Lload_4byte_from_thead  /* not lwia → plain 4-byte load (th.lrw etc.) */

    /* === th.lwia rd,(rs1),imm5,imm2 ===
     * rd = bits[11:7], rs1 = bits[19:15]
     * imm5 = bits[24:20], imm2 = bit[25]
     * Effect: rd = *rs1; rs1 += imm5 << imm2 */

    /* Step 1: Do 4-byte load from mtval (t1) */
    lbu     t0, 0(t1)
    lbu     ra, 1(t1)
    slli    ra, ra, 8
    or      t0, t0, ra
    lbu     ra, 2(t1)
    slli    ra, ra, 16
    or      t0, t0, ra
    lbu     ra, 3(t1)
    slli    ra, ra, 24
    or      t0, t0, ra
    /* t0 = loaded value */

    /* Step 2: Compute increment = imm5 << imm2 */
    srli    ra, t2, 20
    andi    ra, ra, 0x1f    /* imm5 = bits[24:20] */
    srli    t1, t2, 25
    andi    t1, t1, 0x1     /* imm2 = bit[25] */
    sll     ra, ra, t1      /* ra = imm5 << imm2 = increment */

    /* Step 3: Extract rs1 index (bits[19:15]) — need to update this register */
    srli    t1, t2, 15
    andi    t1, t1, 0x1f    /* t1 = rs1 index */

    /* Step 4: Extract rd index (bits[11:7]) */
    srli    t2, t2, 7
    andi    t2, t2, 0x1f    /* t2 = rd index */

    /* Step 5: Write loaded value (t0) to rd.
     * We need to preserve ra (increment) and t1 (rs1 idx).
     * Save them on stack in our reserved slots. */
    sw      ra, 16(sp)      /* save increment to scratch slot */
    sw      t1, 20(sp)      /* save rs1 idx to scratch slot */

    /* Write t0 to register[t2] (rd) */
    mv      ra, t2          /* ra = rd index for jump table */
    beqz    ra, .Llwia_rd_done
    la      t1, .Llwia_rd_tab
    slli    t2, ra, 3
    add     t1, t1, t2
    jr      t1

.option push
.option norvc
.Llwia_rd_tab:
    /* Write t0 to x0..x31, then jump to .Llwia_rd_done */
    j .Llwia_rd_done;       nop                /* x0 */
    sw t0, 12(sp);          j .Llwia_rd_done   /* x1=ra (on stack) */
    j .Llwia_rd_done;       nop                /* x2=sp skip */
    mv gp, t0;              j .Llwia_rd_done   /* x3 */
    mv tp, t0;              j .Llwia_rd_done   /* x4 */
    sw t0, 0(sp);           j .Llwia_rd_done   /* x5=t0 (on stack) */
    sw t0, 4(sp);           j .Llwia_rd_done   /* x6=t1 (save to stack) */
    sw t0, 8(sp);           j .Llwia_rd_done   /* x7=t2 (save to stack) */
    mv s0, t0;              j .Llwia_rd_done   /* x8 */
    mv s1, t0;              j .Llwia_rd_done   /* x9 */
    mv a0, t0;              j .Llwia_rd_done   /* x10 */
    mv a1, t0;              j .Llwia_rd_done   /* x11 */
    mv a2, t0;              j .Llwia_rd_done   /* x12 */
    mv a3, t0;              j .Llwia_rd_done   /* x13 */
    mv a4, t0;              j .Llwia_rd_done   /* x14 */
    mv a5, t0;              j .Llwia_rd_done   /* x15 */
    mv a6, t0;              j .Llwia_rd_done   /* x16 */
    mv a7, t0;              j .Llwia_rd_done   /* x17 */
    mv s2, t0;              j .Llwia_rd_done   /* x18 */
    mv s3, t0;              j .Llwia_rd_done   /* x19 */
    mv s4, t0;              j .Llwia_rd_done   /* x20 */
    mv s5, t0;              j .Llwia_rd_done   /* x21 */
    mv s6, t0;              j .Llwia_rd_done   /* x22 */
    mv s7, t0;              j .Llwia_rd_done   /* x23 */
    mv s8, t0;              j .Llwia_rd_done   /* x24 */
    mv s9, t0;              j .Llwia_rd_done   /* x25 */
    mv s10, t0;             j .Llwia_rd_done   /* x26 */
    mv s11, t0;             j .Llwia_rd_done   /* x27 */
    mv t3, t0;              j .Llwia_rd_done   /* x28 */
    mv t4, t0;              j .Llwia_rd_done   /* x29 */
    mv t5, t0;              j .Llwia_rd_done   /* x30 */
    mv t6, t0;              j .Llwia_rd_done   /* x31 */
.option pop

.Llwia_rd_done:
    /* Step 6: Update rs1 = rs1 + increment
     * Recover: increment from 16(sp), rs1_idx from 20(sp) */
    lw      ra, 16(sp)       /* ra = increment */
    lw      t1, 20(sp)       /* t1 = rs1 index */

    /* Read current rs1 value into t0 via table.
     * increment is already saved at 16(sp) from step 5. */
    la      t2, .Lrs1_read_tab
    slli    t0, t1, 3
    add     t2, t2, t0
    jalr    ra, t2, 0       /* jump; ra=return addr; table writes t0=rs1 value */
    lw      ra, 16(sp)       /* restore increment */

    /* t0 = old rs1 value, ra = increment */
    add     t0, t0, ra      /* t0 = new rs1 value */

    /* Write new rs1 value back — reuse t1 as rs1 index, ra as jump target */
    mv      ra, t1
    la      t1, .Llwia_rs1_tab
    slli    t2, ra, 3
    add     t1, t1, t2
    jr      t1

.option push
.option norvc
.Lrs1_read_tab:
    /* Read register into t0 and return (jalr return) */
    li t0, 0;               ret    /* x0 */
    lw t0, 12(sp);          ret    /* x1=ra */
    addi t0, sp, 32;        ret    /* x2=sp */
    mv t0, gp;              ret    /* x3 */
    mv t0, tp;              ret    /* x4 */
    lw t0, 0(sp);           ret    /* x5=t0 */
    lw t0, 4(sp);           ret    /* x6=t1 (saved at sp+4) */
    lw t0, 8(sp);           ret    /* x7=t2 (saved at sp+8) */
    mv t0, s0;              ret    /* x8 */
    mv t0, s1;              ret    /* x9 */
    mv t0, a0;              ret    /* x10 */
    mv t0, a1;              ret    /* x11 */
    mv t0, a2;              ret    /* x12 */
    mv t0, a3;              ret    /* x13 */
    mv t0, a4;              ret    /* x14 */
    mv t0, a5;              ret    /* x15 */
    mv t0, a6;              ret    /* x16 */
    mv t0, a7;              ret    /* x17 */
    mv t0, s2;              ret    /* x18 */
    mv t0, s3;              ret    /* x19 */
    mv t0, s4;              ret    /* x20 */
    mv t0, s5;              ret    /* x21 */
    mv t0, s6;              ret    /* x22 */
    mv t0, s7;              ret    /* x23 */
    mv t0, s8;              ret    /* x24 */
    mv t0, s9;              ret    /* x25 */
    mv t0, s10;             ret    /* x26 */
    mv t0, s11;             ret    /* x27 */
    mv t0, t3;              ret    /* x28 */
    mv t0, t4;              ret    /* x29 */
    mv t0, t5;              ret    /* x30 */
    mv t0, t6;              ret    /* x31 */

.Llwia_rs1_tab:
    /* Write t0 to register[ra], then jump to .Llwia_done */
    j .Llwia_done;          nop                /* x0 */
    sw t0, 12(sp);          j .Llwia_done      /* x1=ra */
    j .Llwia_done;          nop                /* x2=sp skip */
    mv gp, t0;              j .Llwia_done      /* x3 */
    mv tp, t0;              j .Llwia_done      /* x4 */
    sw t0, 0(sp);           j .Llwia_done      /* x5=t0 */
    sw t0, 4(sp);           j .Llwia_done      /* x6=t1 (save to stack) */
    sw t0, 8(sp);           j .Llwia_done      /* x7=t2 (save to stack) */
    mv s0, t0;              j .Llwia_done      /* x8 */
    mv s1, t0;              j .Llwia_done      /* x9 */
    mv a0, t0;              j .Llwia_done      /* x10 */
    mv a1, t0;              j .Llwia_done      /* x11 */
    mv a2, t0;              j .Llwia_done      /* x12 */
    mv a3, t0;              j .Llwia_done      /* x13 */
    mv a4, t0;              j .Llwia_done      /* x14 */
    mv a5, t0;              j .Llwia_done      /* x15 */
    mv a6, t0;              j .Llwia_done      /* x16 */
    mv a7, t0;              j .Llwia_done      /* x17 */
    mv s2, t0;              j .Llwia_done      /* x18 */
    mv s3, t0;              j .Llwia_done      /* x19 */
    mv s4, t0;              j .Llwia_done      /* x20 */
    mv s5, t0;              j .Llwia_done      /* x21 */
    mv s6, t0;              j .Llwia_done      /* x22 */
    mv s7, t0;              j .Llwia_done      /* x23 */
    mv s8, t0;              j .Llwia_done      /* x24 */
    mv s9, t0;              j .Llwia_done      /* x25 */
    mv s10, t0;             j .Llwia_done      /* x26 */
    mv s11, t0;             j .Llwia_done      /* x27 */
    mv t3, t0;              j .Llwia_done      /* x28 */
    mv t4, t0;              j .Llwia_done      /* x29 */
    mv t5, t0;              j .Llwia_done      /* x30 */
    mv t6, t0;              j .Llwia_done      /* x31 */
.option pop

.Llwia_done:
    /* Advance mepc by 4 */
    csrr    t0, mepc
    addi    t0, t0, 4
    csrw    mepc, t0
    /* Restore saved regs and return */
    lw      t0, 0(sp)
    lw      t1, 4(sp)
    lw      t2, 8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 32
    mret

.Lload_4byte_from_thead:
    /* Not th.lwia — just a regular T-HEAD load (th.lrw etc.) → 4-byte load, no auto-increment */
    /* Re-extract rd from instruction */
    csrr    t0, mepc
    lhu     t2, 0(t0)
    lhu     t0, 2(t0)
    slli    t0, t0, 16
    or      t2, t2, t0
    srli    ra, t2, 7
    andi    ra, ra, 0x1f
    j       .Lload_4byte


.Lload_done:
    lw      t0, 0(sp)
    lw      t1, 4(sp)
    lw      t2, 8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 32
    mret

/* ------------------------------------------------------------------
 * Misaligned STORE emulation
 * ------------------------------------------------------------------ */
.Lmisaligned_store:
    csrr    t0, mepc
    csrr    t1, mtval       /* faulting address */

    /* Load instruction */
    lhu     t2, 0(t0)
    andi    ra, t2, 0x3
    li      t0, 0x3
    bne     ra, t0, .Lstore_16bit

    /* 32-bit instruction */
    csrr    t0, mepc
    lhu     ra, 2(t0)
    slli    ra, ra, 16
    or      t2, t2, ra      /* t2 = full instruction */

    /* Extract rs2 (bits 24:20) — the source register */
    srli    ra, t2, 20
    andi    ra, ra, 0x1f

.Lstore_get_rs2:
    /* Read rs2 value into t0 via jump table */
    la      t0, .Lrs2_table
    slli    t2, ra, 3
    add     t0, t0, t2
    jalr    ra, t0, 0       /* jump, return addr in ra (will be overwritten) */
    /* t0 now holds the rs2 value */

    /* Re-read instruction to get funct3 (width).
     * IMPORTANT: t0 holds rs2 value — do NOT clobber it! */
    csrr    ra, mepc
    lhu     t2, 0(ra)
    andi    t2, t2, 0x7f    /* t2 = opcode */
    li      ra, 0x0b        /* custom-0 (T-HEAD) */
    beq     t2, ra, .Lcheck_thead_store
    li      ra, 0x23        /* STORE opcode */
    bne     t2, ra, .Lstore_4byte  /* unknown → 4-byte store */

    csrr    ra, mepc
    lhu     t2, 0(ra)
    srli    t2, t2, 12
    andi    t2, t2, 0x7     /* funct3: 0=sb, 1=sh, 2=sw */

    li      ra, 2
    beq     t2, ra, .Lstore_4byte
    li      ra, 1
    beq     t2, ra, .Lstore_2byte
    j       .Lstore_4byte  /* fallback */

.Lstore_4byte:
    sb      t0, 0(t1)
    srli    t0, t0, 8
    sb      t0, 1(t1)
    srli    t0, t0, 8
    sb      t0, 2(t1)
    srli    t0, t0, 8
    sb      t0, 3(t1)
    j       .Lstore_done_32

.Lstore_2byte:
    sb      t0, 0(t1)
    srli    t0, t0, 8
    sb      t0, 1(t1)
    j       .Lstore_done_32

.Lstore_done_32:
    csrr    t0, mepc
    addi    t0, t0, 4
    csrw    mepc, t0
    j       .Lstore_exit

.Lstore_16bit:
    /* c.sw or c.swsp — extract rs2 and do 4-byte store */
    andi    t0, t2, 0x3
    li      ra, 0x2
    beq     t0, ra, .Lcswsp

    /* c.sw: rs2' in bits[4:2] + 8 */
    srli    ra, t2, 2
    andi    ra, ra, 0x7
    addi    ra, ra, 8

    la      t0, .Lrs2_table
    slli    t2, ra, 3
    add     t0, t0, t2
    jalr    ra, t0, 0

    sb      t0, 0(t1)
    srli    t0, t0, 8
    sb      t0, 1(t1)
    srli    t0, t0, 8
    sb      t0, 2(t1)
    srli    t0, t0, 8
    sb      t0, 3(t1)

    csrr    t0, mepc
    addi    t0, t0, 2
    csrw    mepc, t0
    j       .Lstore_exit

.Lcswsp:
    /* c.swsp: rs2 in bits[6:2] (CSS format) */
    srli    ra, t2, 2
    andi    ra, ra, 0x1f

    la      t0, .Lrs2_table
    slli    t2, ra, 3
    add     t0, t0, t2
    jalr    ra, t0, 0

    sb      t0, 0(t1)
    srli    t0, t0, 8
    sb      t0, 1(t1)
    srli    t0, t0, 8
    sb      t0, 2(t1)
    srli    t0, t0, 8
    sb      t0, 3(t1)

    csrr    t0, mepc
    addi    t0, t0, 2
    csrw    mepc, t0
    j       .Lstore_exit

    .align  2
.option push
.option norvc
.Lrs2_table:
    /* Read register into t0 and return */
    /* x0  */ li t0, 0
              ret
    /* x1  */ lw t0, 12(sp)   /* ra saved on stack */
              ret
    /* x2  */ addi t0, sp, 32 /* original sp before our push */
              ret
    /* x3  */ mv t0, gp
              ret
    /* x4  */ mv t0, tp
              ret
    /* x5  */ lw t0, 0(sp)    /* t0 saved on stack */
              ret
    /* x6  */ lw t0, 4(sp)    /* t1 saved on stack */
              ret
    /* x7  */ lw t0, 8(sp)    /* t2 saved on stack */
              ret
    /* x8  */ mv t0, s0
              ret
    /* x9  */ mv t0, s1
              ret
    /* x10 */ mv t0, a0
              ret
    /* x11 */ mv t0, a1
              ret
    /* x12 */ mv t0, a2
              ret
    /* x13 */ mv t0, a3
              ret
    /* x14 */ mv t0, a4
              ret
    /* x15 */ mv t0, a5
              ret
    /* x16 */ mv t0, a6
              ret
    /* x17 */ mv t0, a7
              ret
    /* x18 */ mv t0, s2
              ret
    /* x19 */ mv t0, s3
              ret
    /* x20 */ mv t0, s4
              ret
    /* x21 */ mv t0, s5
              ret
    /* x22 */ mv t0, s6
              ret
    /* x23 */ mv t0, s7
              ret
    /* x24 */ mv t0, s8
              ret
    /* x25 */ mv t0, s9
              ret
    /* x26 */ mv t0, s10
              ret
    /* x27 */ mv t0, s11
              ret
    /* x28 */ mv t0, t3
              ret
    /* x29 */ mv t0, t4
              ret
    /* x30 */ mv t0, t5
              ret
    /* x31 */ mv t0, t6
              ret


.Lcheck_thead_store:
    /* Re-read full instruction */
    csrr    t0, mepc
    lhu     t2, 0(t0)
    lhu     t0, 2(t0)
    slli    t0, t0, 16
    or      t2, t2, t0

    /* Check bits[31:26] = 010110 (0x16) for th.swia */
    srli    t0, t2, 26
    li      ra, 0x16
    bne     t0, ra, .Lstore_4byte_from_thead

    /* === th.swia rs2,(rs1),imm5,imm2 ===
     * rs2 (value to store) = bits[11:7]
     * rs1 (base addr) = bits[19:15]
     * imm5 = bits[24:20], imm2 = bit[25]
     * Effect: *rs1 = rs2; rs1 += imm5 << imm2 */

    /* Extract rs2 index (bits[11:7]) — the value to store */
    srli    ra, t2, 7
    andi    ra, ra, 0x1f

    /* Save instruction for later */
    sw      t2, 16(sp)      /* save instruction in scratch slot */

    /* Read rs2 value into t0 */
    la      t0, .Lrs2_table
    slli    t2, ra, 3
    add     t0, t0, t2
    jalr    ra, t0, 0       /* t0 = rs2 value */

    /* Do 4-byte store to mtval (t1) */
    sb      t0, 0(t1)
    srli    t0, t0, 8
    sb      t0, 1(t1)
    srli    t0, t0, 8
    sb      t0, 2(t1)
    srli    t0, t0, 8
    sb      t0, 3(t1)

    /* Now do auto-increment on rs1 */
    lw      t2, 16(sp)      /* recover instruction from scratch slot */

    /* Compute increment = imm5 << imm2 */
    srli    ra, t2, 20
    andi    ra, ra, 0x1f    /* imm5 */
    srli    t1, t2, 25
    andi    t1, t1, 0x1     /* imm2 */
    sll     ra, ra, t1      /* ra = increment */

    /* Extract rs1 index */
    srli    t1, t2, 15
    andi    t1, t1, 0x1f    /* t1 = rs1 index */

    /* Read current rs1 value into t0 */
    sw      ra, 16(sp)      /* save increment to scratch slot */
    la      t2, .Lrs1_read_tab
    slli    t0, t1, 3
    add     t2, t2, t0
    jalr    ra, t2, 0       /* jump; ra=return addr; table writes t0=rs1 value */

    lw      ra, 16(sp)      /* recover increment */
    add     t0, t0, ra      /* new rs1 */

    /* Write new rs1 back — reuse rs1 write table */
    mv      ra, t1          /* ra = rs1 index */
    la      t1, .Llwia_rs1_tab
    slli    t2, ra, 3
    add     t1, t1, t2
    jr      t1
    /* → jumps to .Llwia_done which advances mepc+4, restores, mrets */

.Lstore_4byte_from_thead:
    /* Not th.swia — plain T-HEAD store (th.srw etc.).
     * Extract rs2 from bits[11:7], read value, do 4-byte store.
     * Must NOT jump to .Lstore_get_rs2 (which re-checks opcode and
     * would loop back here via .Lcheck_thead_store). */
    csrr    t0, mepc
    lhu     t2, 0(t0)
    lhu     t0, 2(t0)
    slli    t0, t0, 16
    or      t2, t2, t0
    srli    ra, t2, 7
    andi    ra, ra, 0x1f

    /* Read rs2 value into t0 */
    la      t0, .Lrs2_table
    slli    t2, ra, 3
    add     t0, t0, t2
    jalr    ra, t0, 0

    /* 4-byte store to mtval (t1) */
    sb      t0, 0(t1)
    srli    t0, t0, 8
    sb      t0, 1(t1)
    srli    t0, t0, 8
    sb      t0, 2(t1)
    srli    t0, t0, 8
    sb      t0, 3(t1)
    j       .Lstore_done_32


.option pop

.Lstore_exit:
    lw      t0, 0(sp)
    lw      t1, 4(sp)
    lw      t2, 8(sp)
    lw      ra, 12(sp)
    addi    sp, sp, 32
    mret

    .size   _trap_entry, . - _trap_entry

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
