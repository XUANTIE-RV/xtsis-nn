/*
 * Linker script for e907fdp baremetal unit tests on Xuantie FPGA (smartl bitstream).
 *
 * Based on BenchmarkTest linker script, with .rodata moved to DSRAM to accommodate
 * larger test data arrays (e.g., batch_matmul_s16, ds_cnn_l_s8).
 *
 * Memory layout:
 *   ISRAM : 0x00000000 - 0x00030000  (192 KB instruction SRAM, .text only)
 *   DSRAM : 0x20000000 - 0x200C0000  (768 KB data SRAM, .rodata/.data/.bss/heap/stack)
 *
 * No AT (load address) clauses: GDB writes each section directly to its VMA.
 *
 * UART0 console: 0x40015000  (smartl DW_UART0_BASE, see rtos_sdk soc.h)
 */

MEMORY
{
    ISRAM : ORIGIN = 0x00000000, LENGTH = 0x30000   /* 192 KB */
    DSRAM : ORIGIN = 0x20000000, LENGTH = 0xC0000   /* 768 KB */
}

__min_heap_size = 0x10000;                      /* 64 KB heap (xtsis-nn scratch buffers) */
PROVIDE(__ram_end  = 0x200C0000);
PROVIDE(__heap_end = __ram_end);

REGION_ALIAS("REGION_TEXT",   ISRAM);
REGION_ALIAS("REGION_RODATA", DSRAM);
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
    } > REGION_DATA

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
