# R1S3P5 FPGA 非对齐访问崩溃分析与修复报告

## 一、问题概述

在 R1S3P5 XuanTie FPGA 上运行 CMSIS-NN benchmark 全量测试时，**24 个 case 崩溃**（19 DSP + 5 NoDSP），程序挂死无输出。相同代码在 D133CBS（ArtInChip 量产芯片）上全部通过。

---

## 二、根因分析过程

### 2.1 初始假设：T-HEAD `th.lwia` 指令

**现象**：崩溃只发生在特定 case（如 `avgpool_s16_avgpooling_int16`、`convolve_s8_conv_2` 等），且 D133CBS 通过。

**初始分析**：反汇编崩溃 ELF，发现 T-HEAD 私有指令 `th.lwia`（load word + auto-increment）。GCC 在 `-mcpu=e907fdp` 下将 `*(int32_t*)ptr; ptr += 4` 模式自动融合为 `th.lwia`。假设 `th.lwia` 不支持非对齐访问。

**尝试修复 1：memcpy 方案**
- 修改 `riscv_nnsupportfunctions.h`，将 `#if defined(__riscv_misaligned_fast) || defined(__riscv_misaligned_slow)` 改为 `#if defined(__riscv_misaligned_fast)`
- 强制 `riscv_nn_read_s8x4_ia` 等函数使用 `memcpy`（字节级 load）
- **结果**：修复了 17/19 崩溃，但 **ds_cnn 性能从 9.8ms 暴跌到 27.6ms**（2.81x 慢）
- **原因**：memcpy 将每个 4 字节读取从 1 条指令变成 9 条指令（4×lbu + 4×sb + 1×lw）

**尝试修复 2：compiler barrier 方案**
- 在 `_ia` 函数中 load 和 pointer increment 之间插入 `__asm__ volatile("" ::: "memory")`
- **结果**：完全无效，崩溃模式与原始代码一模一样
- **原因**：barrier 阻止了 `th.lwia` 融合，但编译器改用 `th.lrw`（T-HEAD 索引 load），同样不支持非对齐

**尝试修复 3：内联汇编 `lw` 方案**
- 在 `__riscv_misaligned_slow` 分支使用 `__asm__ volatile("lw %0, 0(%1)" : "=r"(val) : "r"(ptr))`
- 强制生成标准 RISC-V `lw` 指令
- **结果**：完全无效，崩溃模式不变
- **关键发现**：标准 `lw` 遇到非对齐地址也崩溃！

### 2.2 真正根因：R1S3P5 不支持非对齐访问 + 无 trap handler

**验证实验**：编写最小测试程序 `test_misalign.c`，用内联汇编 `lw` 从 `buf+1`（非对齐地址）读取：

```
=== Misaligned LW test on R1S3P5 ===
Test1: lw buf+0 (aligned)   ... OK 0x44332211
Test2: lw buf+1 (misalign)  ...      ← 挂死
```

**确认**：R1S3P5 FPGA 上，标准 `lw` 指令遇到非对齐地址也会触发异常。

**检查 startup.S**：

```asm
Default_Handler:
    j       Default_Handler    ← 死循环！所有异常都跳到这里
```

R1S3P5 的裸机启动代码**没有任何异常处理**。所有异常（包括 misaligned load/store）都进入 `Default_Handler` 死循环。

**D133CBS 为什么正常**：D133CBS 的 E907 量产硅片**硬件原生支持非对齐访问**，不会产生异常，不需要 trap handler。GCC 定义的 `__riscv_misaligned_slow` 对 D133CBS 是准确的（硬件处理，略慢），对 R1S3P5 FPGA 是**错误的**（硬件不支持）。

### 2.3 mcause 值分析

通过诊断版 trap handler 捕获到：

```
TRAP: mcause=0x30000004 mepc=0x00000164 mtval=0x20000001
```

- `mcause=0x30000004`：T-HEAD E907 的 mcause 高位有厂商扩展标志 `0x3000xxxx`
- 标准异常码 = `mcause & 0x3FF` = **4**（Load address misaligned）
- `mtval=0x20000001`：非对齐的访问地址（DSRAM 基址 + 1）

---

## 三、最终修复方案

### 3.1 方案选择

| 方案 | 做法 | 性能 | 代码改动 |
|---|---|---|---|
| memcpy | 头文件改 `#if` 条件 | **2.81x 慢** | NN 源码 |
| compiler barrier | 头文件加 `__asm__` | 无效 | NN 源码 |
| 内联汇编 `lw` | 头文件加 `__asm__("lw")` | 无效 | NN 源码 |
| **trap handler** | **startup.S 加异常处理** | **无损** | **仅平台代码** |

**选择 trap handler 方案**：在 `Platform/R1S3P5/startup.S` 中添加 misaligned load/store 软件模拟。

### 3.2 trap handler 设计

**架构**：轻量级设计，仅保存 4 个寄存器（t0/t1/t2/ra）+ 2 个 scratch slot，共 32 字节栈帧。通过跳转表（jump table）避免完整上下文保存/恢复。

**支持的指令**：

| 指令类型 | 示例 | 处理方式 |
|---|---|---|
| 标准 32 位 load | `lw`, `lh`, `lhu` | 字节级 load 模拟 |
| 标准 32 位 store | `sw`, `sh` | 字节级 store 模拟 |
| 压缩 16 位 load | `c.lw`, `c.lwsp` | 字节级 load 模拟 |
| 压缩 16 位 store | `c.sw`, `c.swsp` | 字节级 store 模拟 |
| T-HEAD 索引 load | `th.lrw` | 字节级 load 模拟（opcode≠0x03 fallback） |
| T-HEAD 索引 store | `th.srw` | 字节级 store 模拟（内联处理，避免死循环） |
| T-HEAD 自增 load | `th.lwia` | 字节级 load + rs1 自增模拟 |
| T-HEAD 自增 store | `th.swia` | 字节级 store + rs1 自增模拟 |

**mcause 处理**：`andi t0, t0, 0x3FF` 掩码 T-HEAD 高位扩展位，提取标准异常码。

### 3.3 栈帧布局

```
sp+0  : saved t0
sp+4  : saved t1
sp+8  : saved t2
sp+12 : saved ra
sp+16 : scratch (increment / instruction encoding)
sp+20 : scratch (rs1 index)
```

---

## 四、代码评审发现的 Bug

trap handler 经过 3 轮代码评审，共发现并修复 **6 个 bug**：

### Bug 1: c.swsp rs2 字段提取错误（严重）

**问题**：c.swsp 是 CSS 格式，rs2 在 bits[6:2]，代码错误地从 bits[11:7] 提取。

```asm
# 错误
srli    ra, t2, 7
# 修复
srli    ra, t2, 2
```

**影响**：所有非对齐 `c.swsp` 存储错误寄存器的值。

### Bug 2: .Lrs2_table sp 偏移错误（严重）

**问题**：栈帧为 32 字节，但 sp 恢复用了 `sp+16`。

```asm
# 错误
addi t0, sp, 16    /* original sp */
# 修复
addi t0, sp, 32    /* original sp */
```

**影响**：以 sp 为源的 store 指令存储偏差 16 字节的地址值。同一 bug 出现在两个表（.Lrs2_table 和 .Lrs1_read_tab）中。

### Bug 3: .Lrd_sp 未恢复 t1（严重）

**问题**：load 目标为 sp 时，t1 被用作临时变量保存加载值，但 mret 后 t1 未恢复。

```asm
# 错误
.Lrd_sp:  mv t1, t0       /* t1 = loaded value */
          lw t0, 0(sp)
          lw t2, 8(sp)    /* 缺少 lw t1, 4(sp) */
          lw ra, 12(sp)
          addi sp, sp, 32
          mv sp, t1
          mret

# 修复：用 scratch slot 暂存
.Lrd_sp:  sw t0, 16(sp)   /* loaded value → scratch */
          lw t0, 0(sp)
          lw t1, 4(sp)    /* 完整恢复 t1 */
          lw t2, 8(sp)
          lw ra, 12(sp)
          lw sp, 16(sp)   /* sp = loaded value */
          mret
```

### Bug 4: 非 th.swia T-HEAD store 无限循环（严重 — 导致 depthwise_conv_s4_opt_1 DSP 挂死）

**问题**：`.Lstore_4byte_from_thead` → `.Lstore_get_rs2` → opcode 检查 → `.Lcheck_thead_store` → `.Lstore_4byte_from_thead` 形成死循环。

**触发条件**：`th.srw`（T-HEAD 索引 store）触发非对齐异常。`depthwise_conv_s4_opt_1`（num_cols=3, output_ch=22）的 `weight_sum` 地址非 4 字节对齐，`th.srw` 写入 weight_sum 时触发此循环。

**修复**：`.Lstore_4byte_from_thead` 内联 rs2 读取和 byte store，不再跳回 `.Lstore_get_rs2`。

### Bug 5: 标准 32 位 LOAD 路径 rd 索引被覆盖（严重 — 导致 max_pool_s16_maxpool_int16_2 NoDSP 挂死）

**问题**：提取 rd 到 ra 后，opcode 检查 `li ra, 0x0b` 覆盖了 rd 值。所有非对齐标准 `lw`/`lh`/`lhu` 的加载值被写入 a1(x11) 而非正确目标寄存器。

```asm
# 错误
srli    ra, t2, 7       /* ra = rd index */
andi    ra, ra, 0x1f
andi    t0, t2, 0x7f    /* t0 = opcode */
li      ra, 0x0b        ← 覆盖 ra！

# 修复：用 t2 做比较
andi    t0, t2, 0x7f    /* t0 = opcode */
li      t2, 0x0b        /* 用 t2，不碰 ra */
beq     t0, t2, .Lcheck_thead_load
```

**为什么之前测试没发现**：GCC 对 x8-x15 寄存器生成压缩 `c.lw`（走不同的正确路径），只有 rd 在 x0-x7 或 x16-x31 时才走 32 位路径。`max_pool_s16` NoDSP 恰好有这样的指令。

### Bug 6: store handler 同类 rd 覆盖（与 Bug 5 对称）

**问题**：store handler 中 `li t0, 0x0b` 覆盖了 t0 中的 rs2 值（待存储的数据）。

**修复**：同 Bug 5，改用 t2 做 opcode 比较。

### Bug 7: th.lwia handler 栈槽复用冲突

**问题**：th.lwia handler 用 sp+4（saved t1）和 sp+8（saved t2）存放临时数据（increment、rs1_idx），导致 mret 后 t1/t2 被破坏。当 rs1 恰好是 t1 或 t2 时，读到错误值。

**修复**：扩大栈帧到 32 字节，使用 sp+16 和 sp+20 作为独立 scratch slot。

### Bug 8: jump table 条目大小不一致

**问题**：压缩指令（c.j, c.mv）导致跳转表条目为 4 字节而非 8 字节，但索引用 `slli ra, 3`（×8）计算。跳到错误条目。

**修复**：在跳转表区域使用 `.option norvc` 禁用压缩指令，确保每条目固定 8 字节。

---

## 五、修复效果

| 指标 | 修复前 | 修复后 |
|---|---|---|
| DSP 崩溃 | 19 | **0** |
| NoDSP 崩溃 | 5 | **0** |
| 总 case 通过率 | 371/397 | **397/397** |
| ds_cnn DSP 延迟 | 9.774 ms | **9.763 ms**（无损） |
| ds_cnn NoDSP 延迟 | 21.795 ms | **21.739 ms**（无损） |
| 代码改动 | — | **仅 startup.S**（+823 行） |
| NN 源码改动 | — | **零** |

---

## 六、关键经验

1. **`__riscv_misaligned_slow` 不等于"不崩溃"**：GCC 定义此宏意味着"CPU 支持非对齐访问（通过 trap）"。但如果固件没有 trap handler，非对齐访问仍然会挂死。R1S3P5 FPGA 的硬件不支持非对齐，需要软件模拟。

2. **T-HEAD 私有指令遵循相同的异常机制**：`th.lrw`、`th.lwia`、`th.srw`、`th.swia` 等在非对齐时产生相同的 `mcause=4/6`（只是高位多了 `0x30000000` 厂商标志），可以统一处理。

3. **编译器优化难以控制**：barrier、内联汇编 `lw` 都无法阻止编译器生成 T-HEAD 私有内存指令。**在硬件层面（trap handler）解决是唯一可靠方案。**

4. **跳转表的寄存器冲突是 trap handler 最难调试的 bug**：当被模拟指令的操作数恰好是 handler 使用的临时寄存器（t0/t1/t2/ra）时，需要特别小心栈保存/恢复的正确性。

5. **压缩指令掩盖了 bug**：GCC 优先生成压缩指令（c.lw/c.sw），这些走不同的（正确的）代码路径。32 位指令路径的 bug 只在特定寄存器组合时触发，增加了调试难度。
