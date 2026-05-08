#!/bin/bash
#
# Build and run CMSIS-NN benchmarks on real hardware via GDB/OpenOCD.
#
# Builds both DSP and non-DSP variants, then loads and runs each ELF
# on the target board through a GDB remote connection.
#
# Prerequisites:
#   - OpenOCD connected to the target board
#   - riscv64-unknown-elf-gdb in PATH (or set CROSS_COMPILE / --gdb=)
#   - UART output monitored separately (e.g., minicom on the serial port)
#
# Usage:
#   ./run_benchmarks_gdb.sh --target=192.168.1.100:3334
#   ./run_benchmarks_gdb.sh --target=192.168.1.100:3334 --no-build
#   ./run_benchmarks_gdb.sh --target=192.168.1.100:3334 --dsp-only
#   GDB_TARGET=192.168.1.100:3334 ./run_benchmarks_gdb.sh
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GDB_TARGET="${GDB_TARGET:-}"
GDB="${GDB:-${CROSS_COMPILE:-riscv64-unknown-elf-}gdb}"
PLATFORM="${PLATFORM:-Platform/d133cbs}"
UART="${UART:-0x18710000}"
WAIT_SEC=5
DO_BUILD=1
RUN_DSP=1
RUN_NODSP=1

for arg in "$@"; do
    case $arg in
        --target=*)    GDB_TARGET="${arg#*=}" ;;
        --gdb=*)       GDB="${arg#*=}" ;;
        --platform=*)  PLATFORM="${arg#*=}" ;;
        --uart=*)      UART="${arg#*=}" ;;
        --wait=*)      WAIT_SEC="${arg#*=}" ;;
        --no-build)    DO_BUILD=0 ;;
        --dsp-only)    RUN_NODSP=0 ;;
        --nodsp-only)  RUN_DSP=0 ;;
        --help|-h)
            cat <<'EOF'
Usage: run_benchmarks_gdb.sh [options]

Build and run CMSIS-NN benchmarks on real hardware via GDB/OpenOCD.

Required (one of):
  --target=HOST:PORT    GDB remote target (e.g., 192.168.1.100:3334)
                        Can also be set via GDB_TARGET environment variable

Options:
  --no-build            Skip build, run existing binaries
  --dsp-only            Run DSP benchmarks only
  --nodsp-only          Run non-DSP benchmarks only
  --wait=SECONDS        Per-benchmark wait time (default: 5)
  --gdb=PATH            GDB binary path (default: ${CROSS_COMPILE}gdb)
  --platform=DIR        Platform directory (default: Platform/d133cbs)
  --uart=ADDR           UART base address (default: 0x18710000)
  --help, -h            Show this help

Environment variables:
  GDB_TARGET            Same as --target (command-line takes precedence)
  CROSS_COMPILE         Toolchain prefix (default: riscv64-unknown-elf-)
  GDB                   GDB binary (overrides CROSS_COMPILE-based default)
  PLATFORM              Same as --platform
  UART                  Same as --uart

Examples:
  # Full build + run
  ./run_benchmarks_gdb.sh --target=192.168.1.100:3334

  # Re-run without rebuilding
  ./run_benchmarks_gdb.sh --target=192.168.1.100:3334 --no-build

  # Only DSP, longer wait for slow benchmarks
  ./run_benchmarks_gdb.sh --target=192.168.1.100:3334 --dsp-only --wait=15

  # Using environment variable
  export GDB_TARGET=192.168.1.100:3334
  ./run_benchmarks_gdb.sh
EOF
            exit 0 ;;
        *) echo "Unknown option: $arg (try --help)"; exit 1 ;;
    esac
done

if [ -z "$GDB_TARGET" ]; then
    echo "Error: GDB target not specified."
    echo "  Use --target=HOST:PORT or set GDB_TARGET environment variable."
    echo "  Run with --help for details."
    exit 1
fi

if ! command -v "$GDB" &>/dev/null; then
    echo "Error: GDB not found: $GDB"
    echo "  Install the toolchain or specify --gdb=PATH"
    exit 1
fi

cd "$SCRIPT_DIR"

# ---- Build ----
if [ "$DO_BUILD" -eq 1 ]; then
    echo "============================================================"
    echo "  Step 1: Clean"
    echo "============================================================"
    bash benchmark_rtos.sh --clean

    if [ "$RUN_DSP" -eq 1 ]; then
        echo ""
        echo "============================================================"
        echo "  Step 2: Build DSP"
        echo "============================================================"
        bash benchmark_rtos.sh --build-only \
            --platform="$PLATFORM" \
            --uart="$UART"
    fi

    if [ "$RUN_NODSP" -eq 1 ]; then
        echo ""
        echo "============================================================"
        echo "  Step 3: Build non-DSP"
        echo "============================================================"
        bash benchmark_rtos.sh --build-only --no-dsp \
            --platform="$PLATFORM" \
            --uart="$UART"
    fi
fi

# ---- Run each benchmark via GDB ----
run_bench() {
    local binary="$1"
    local label="$2"

    echo ""
    echo "------------------------------------------------------------"
    echo "  $label"
    echo "  $(basename "$binary")"
    echo "------------------------------------------------------------"

    "$GDB" -batch \
        -ex "target remote $GDB_TARGET" \
        -ex "load" \
        -ex "c" \
        "$binary" &
    local gdb_pid=$!

    sleep "$WAIT_SEC"

    kill -INT "$gdb_pid" 2>/dev/null || true
    local i=0
    while kill -0 "$gdb_pid" 2>/dev/null && [ $i -lt 30 ]; do
        sleep 0.1
        i=$((i + 1))
    done
    kill -TERM "$gdb_pid" 2>/dev/null || true
    wait "$gdb_pid" 2>/dev/null || true
}

run_all() {
    local build_dir="$1"
    local label="$2"

    if [ ! -d "$build_dir/BenchmarkCases" ]; then
        echo "WARNING: $build_dir/BenchmarkCases not found, skipping $label"
        return
    fi

    echo ""
    echo "============================================================"
    echo "  Running $label benchmarks (target: $GDB_TARGET)"
    echo "============================================================"

    for bench_dir in "$build_dir"/BenchmarkCases/*/; do
        local name
        name=$(basename "$bench_dir")
        local binary="$bench_dir$name"
        if [ -f "$binary" ]; then
            run_bench "$binary" "$label"
        fi
    done
}

if [ "$RUN_DSP" -eq 1 ]; then
    run_all "build-rtos-dsp" "DSP"
fi

if [ "$RUN_NODSP" -eq 1 ]; then
    run_all "build-rtos-nodsp" "non-DSP"
fi

echo ""
echo "============================================================"
echo "  All benchmarks done."
echo "============================================================"
