/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 C-SKY Microsystems Co., Ltd. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Linker script for e907fp baremetal benchmarks on D133CBS board.
 * D133CBS SRAM_S0: 0x30040000 - 0x3013FFFF (1MB total, no SRAM_S1).
 * Split: 256KB code/rodata + 768KB data/bss/heap.
 * UART0: 0x18710000 (console).
 */

MEMORY
{
    ISRAM : ORIGIN = 0x30040000, LENGTH = 0x40000
    DSRAM : ORIGIN = 0x30080000, LENGTH = 0xC0000
}

__min_heap_size = 0x8000;
PROVIDE(__ram_end  = 0x30140000);
PROVIDE(__heap_end = __ram_end);

REGION_ALIAS("REGION_TEXT",   ISRAM);
REGION_ALIAS("REGION_RODATA", ISRAM);
REGION_ALIAS("REGION_DATA",   DSRAM);
REGION_ALIAS("REGION_BSS",    DSRAM);

ENTRY(Reset_Handler)

SECTIONS
{
    .text : {
        . = ALIGN(0x4);
        __stext = .;
        KEEP(*(.text.entry))
        *(.text*)
        *(.gnu.linkonce.t*)
        . = ALIGN(0x10);
        __etext = .;
    } > REGION_TEXT

    .rodata : {
        . = ALIGN(0x4);
        __srodata = .;
        *(.rodata*)
        *(.srodata*)
        . = ALIGN(0x8);
        __erodata = .;
    } > REGION_RODATA

    .data : {
        . = ALIGN(0x4);
        __data_start__ = .;
        __sdata = .;
        *(.data*)
        *(.sdata*)
        *(.gnu.linkonce.d*)
        *(.gnu.linkonce.s.*)
        . = ALIGN(0x4);
        __global_pointer$ = .;
        . = ALIGN(0x4);
        __edata = .;
        __data_end__ = .;
    } > REGION_DATA AT > REGION_RODATA

    .bss : ALIGN(0x20) {
        __sbss = .;
        __bss_start__ = .;
        *(.sbss*)
        *(.scommon)
        *(.bss*)
        *(COMMON)
        . = ALIGN(0x4);
        __ebss = .;
        __bss_end__ = .;
        __end = .;
        end = .;
    } > REGION_BSS

    ._user_heap (NOLOAD) : {
        . = ALIGN(0x4);
        *(.stack*)
        . = ALIGN(0x4);
        __heap_start = .;
        . += __min_heap_size;
    } > REGION_BSS
}
