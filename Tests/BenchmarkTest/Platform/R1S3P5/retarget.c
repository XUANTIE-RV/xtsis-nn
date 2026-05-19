/*
 * Self-contained baremetal runtime for Xuantie FPGA (smartl) benchmarks.
 *
 * Differences vs Platform/d133cbs/retarget.c:
 *   - Default UART base: 0x40015000  (smartl DW_UART0_BASE, see rtos_sdk
 *                                     components/chip_riscv_dummy/include/soc.h)
 *   - No explicit CMU clock gating: the smartl FPGA bitstream brings UART0
 *     up enabled by default.  rtos_sdk's board_uart_init() also performs no
 *     clock-enable sequence on this board.
 *   - Baud divisor: uart_clk(20MHz) / (16 * 115200) ~= 11
 *
 * Provides: printf / puts / putchar
 *           malloc / free / calloc / realloc  (bump allocator)
 *           memset / memcpy / memmove / memcmp / strlen
 *           _exit / abort
 */

#include <stdint.h>
#include <stdarg.h>
#include <stddef.h>

/* ================================================================
 *  UART driver (DW UART / 16550-compatible)
 * ================================================================ */

#ifndef BENCH_UART_BASE
#define BENCH_UART_BASE 0x40015000UL    /* smartl DW_UART0 */
#endif

#define UART_REG(off) (*(volatile uint32_t *)((uintptr_t)BENCH_UART_BASE + (off)))
#define UART_THR UART_REG(0x00)
#define UART_DLL UART_REG(0x00)
#define UART_DLH UART_REG(0x04)
#define UART_IER UART_REG(0x04)
#define UART_FCR UART_REG(0x08)
#define UART_LCR UART_REG(0x0C)
#define UART_LSR UART_REG(0x14)

static int _uart_ready = 0;

static void uart_init(void)
{
    if (_uart_ready)
        return;

    /* No CMU clock gating: bitstream already enables UART0. */

    UART_IER = 0;
    UART_LCR = 0x80;                    /* DLAB=1, expose divisor regs */
#ifndef BENCH_UART_DIVISOR
#define BENCH_UART_DIVISOR 11           /* 20MHz / (16 * 115200) ~= 11 */
#endif
    UART_DLL = BENCH_UART_DIVISOR & 0xff;
    UART_DLH = (BENCH_UART_DIVISOR >> 8) & 0xff;
    UART_LCR = 0x03;                    /* 8N1, DLAB=0 */
    UART_FCR = 0x07;                    /* enable + reset FIFOs */
    _uart_ready = 1;
}

static void uart_putc(int c)
{
    while (!(UART_LSR & (1 << 5)))      /* wait THR empty */
        ;
    UART_THR = (uint32_t)(uint8_t)c;
}

static void uart_puts(const char *s)
{
    while (*s) {
        if (*s == '\n')
            uart_putc('\r');
        uart_putc(*s++);
    }
}

/* ================================================================
 *  Lightweight printf  (%s %d %u %lu %ld %lx %x %% supported)
 * ================================================================ */

static void _put_uint(uint32_t v)
{
    char buf[12];
    int i = 0;
    if (v == 0) { uart_putc('0'); return; }
    while (v) { buf[i++] = '0' + v % 10; v /= 10; }
    while (--i >= 0) uart_putc(buf[i]);
}

static void _put_int(int32_t v)
{
    if (v < 0) { uart_putc('-'); _put_uint((uint32_t)(-v)); }
    else _put_uint((uint32_t)v);
}

static void _put_hex(uint32_t v)
{
    static const char hex[] = "0123456789abcdef";
    char buf[8];
    int i = 0;
    if (v == 0) { uart_putc('0'); return; }
    while (v) { buf[i++] = hex[v & 0xf]; v >>= 4; }
    while (--i >= 0) uart_putc(buf[i]);
}

int printf(const char *fmt, ...)
{
    uart_init();
    va_list ap;
    va_start(ap, fmt);

    for (; *fmt; fmt++) {
        if (*fmt != '%') {
            if (*fmt == '\n') uart_putc('\r');
            uart_putc(*fmt);
            continue;
        }
        fmt++;
        switch (*fmt) {
        case 's': { const char *s = va_arg(ap, const char *);
                    uart_puts(s ? s : "(null)"); break; }
        case 'd': _put_int(va_arg(ap, int32_t)); break;
        case 'u': _put_uint(va_arg(ap, uint32_t)); break;
        case 'x': _put_hex(va_arg(ap, uint32_t)); break;
        case 'l': fmt++;
                  if (*fmt == 'u') _put_uint(va_arg(ap, uint32_t));
                  else if (*fmt == 'd') _put_int(va_arg(ap, int32_t));
                  else if (*fmt == 'x') _put_hex(va_arg(ap, uint32_t));
                  break;
        case '%': uart_putc('%'); break;
        default:  uart_putc('%'); uart_putc(*fmt); break;
        }
    }
    va_end(ap);
    return 0;
}

int puts(const char *s)
{
    uart_init();
    uart_puts(s);
    uart_putc('\r');
    uart_putc('\n');
    return 0;
}

int putchar(int c)
{
    uart_init();
    if (c == '\n') uart_putc('\r');
    uart_putc(c);
    return c;
}

/* ================================================================
 *  malloc / free  (bump allocator)
 * ================================================================ */

extern char __heap_start;
extern char __heap_end;
static char *_brk = 0;

void *malloc(size_t size)
{
    if (!_brk) _brk = &__heap_start;
    size = (size + 7) & ~(size_t)7;     /* align 8 */
    if (size == 0) size = 8;
    if (_brk + size > &__heap_end) return (void *)0;
    void *p = _brk;
    _brk += size;
    return p;
}

void free(void *ptr) { (void)ptr; }     /* bump allocator: no reclaim */

void *calloc(size_t n, size_t size)
{
    size_t total = n * size;
    void *p = malloc(total);
    if (p) {
        uint8_t *d = (uint8_t *)p;
        for (size_t i = 0; i < total; i++) d[i] = 0;
    }
    return p;
}

void *realloc(void *ptr, size_t size) { (void)ptr; return malloc(size); }

/* ================================================================
 *  mem / str helpers
 * ================================================================ */

void *memset(void *s, int c, size_t n)
{
    uint8_t *p = (uint8_t *)s;
    while (n--) *p++ = (uint8_t)c;
    return s;
}

void *memcpy(void *dest, const void *src, size_t n)
{
    uint8_t *d = (uint8_t *)dest;
    const uint8_t *s = (const uint8_t *)src;
    while (n--) *d++ = *s++;
    return dest;
}

void *memmove(void *dest, const void *src, size_t n)
{
    uint8_t *d = (uint8_t *)dest;
    const uint8_t *s = (const uint8_t *)src;
    if (d < s) { while (n--) *d++ = *s++; }
    else { d += n; s += n; while (n--) *--d = *--s; }
    return dest;
}

int memcmp(const void *s1, const void *s2, size_t n)
{
    const uint8_t *a = (const uint8_t *)s1;
    const uint8_t *b = (const uint8_t *)s2;
    while (n--) {
        if (*a != *b) return *a - *b;
        a++; b++;
    }
    return 0;
}

size_t strlen(const char *s)
{
    const char *p = s;
    while (*p) p++;
    return (size_t)(p - s);
}

/* ================================================================
 *  exit / abort
 * ================================================================ */

void _exit(int status) { (void)status; while (1) ; }
void abort(void)       { _exit(1); }
