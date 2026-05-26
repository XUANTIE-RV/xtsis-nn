#!/bin/bash
#
# Build and run xtsis-nn benchmarks on Xuantie FPGA (smartl bitstream)
# via T-Head DebugServer GDB-remote.
#
# Mirrors the proven boot flow from:
#   rtos_sdk/solutions/bare_helloworld/gdbinit.e907fdp
#   rtos_sdk/components/chip_riscv_dummy/src/arch/e907fdp/{startup.S,system.c}
#   rtos_sdk/components/chip_riscv_dummy/gcc_flash_smartl.ld
#
# The per-benchmark GDB session executes (verbatim from gdbinit.e907fdp):
#
#     target remote $GDB_TARGET
#     set $mhcr = 0           # disable I/D cache (bare_helloworld convention)
#     set *0x0 = 0x6f         # plant 'jal x0,0' at reset vector (safety loop)
#     monitor nreset halt     # T-Head DebugServer: assert reset, stay halted
#     load                    # write ELF into SRAM (hart halted, cache off)
#     set $pc = Reset_Handler
#     continue
#
# Prerequisites:
#   - DebugServer running on the FPGA host, exposing GDB-remote (default :1025)
#   - riscv64-unknown-elf-gdb in PATH (or set CROSS_COMPILE / --gdb=)
#   - UART output monitored separately, e.g.
#       minicom -D /dev/ttyUSBx -b 115200
#
# Usage:
#   ./benchmarks_gdb_r1s3p5.sh --target=10.63.56.49:1025
#   ./benchmarks_gdb_r1s3p5.sh --target=10.63.56.49:1025 --no-build
#   ./benchmarks_gdb_r1s3p5.sh --target=10.63.56.49:1025 --dsp-only \
#                     --only=bench_softmax_s8 --wait=15
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XTSIS_NN_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# ---- Defaults tuned for Xuantie FPGA (smartl) ----
GDB_TARGET="${GDB_TARGET:-}"
CROSS_COMPILE="${CROSS_COMPILE:-riscv64-unknown-elf-}"
GDB="${GDB:-${CROSS_COMPILE}gdb}"
PLATFORM="${PLATFORM:-${SCRIPT_DIR}/Platform/R1S3P5}"
UART="${UART:-0x40015000}"        # smartl DW_UART0 (rtos_sdk soc.h)
UART_DIVISOR=""
WAIT_SEC=8
DO_BUILD=1
RUN_DSP=1
RUN_NODSP=1
ONLY_BENCH=""
BUILD_DSP_DIR="build-fpga-dsp"
BUILD_NODSP_DIR="build-fpga-nodsp"

for arg in "$@"; do
    case $arg in
        --target=*)    GDB_TARGET="${arg#*=}" ;;
        --gdb=*)       GDB="${arg#*=}" ;;
        --platform=*)  PLATFORM="${arg#*=}" ;;
        --uart=*)      UART="${arg#*=}" ;;
        --divisor=*)   UART_DIVISOR="${arg#*=}" ;;
        --wait=*)      WAIT_SEC="${arg#*=}" ;;
        --only=*)      ONLY_BENCH="${arg#*=}" ;;
        --no-build)    DO_BUILD=0 ;;
        --dsp-only)    RUN_NODSP=0 ;;
        --nodsp-only)  RUN_DSP=0 ;;
        --clean)
            rm -rf "${SCRIPT_DIR}/${BUILD_DSP_DIR}" "${SCRIPT_DIR}/${BUILD_NODSP_DIR}"
            echo "Cleaned ${BUILD_DSP_DIR}/ and ${BUILD_NODSP_DIR}/."
            exit 0 ;;
        --help|-h)
            cat <<'EOF'
Usage: benchmarks_gdb_r1s3p5.sh [options]

Build and run xtsis-nn benchmarks on Xuantie FPGA (smartl) via GDB remote.
Boot/load sequence mirrors rtos_sdk/solutions/bare_helloworld/gdbinit.e907fdp.

Required (one of):
  --target=HOST:PORT    GDB remote target (e.g., 10.63.56.49:1025)
                        Or set GDB_TARGET environment variable

Common options:
  --no-build            Skip build, run existing binaries
  --dsp-only            Run DSP benchmarks only
  --nodsp-only          Run non-DSP benchmarks only
  --only=NAME           Run a single benchmark by name (e.g. bench_softmax_s8)
  --wait=SECONDS        Per-benchmark wait time (default: 8)
  --clean               Remove build directories and exit

Advanced options:
  --gdb=PATH            GDB binary path (default: ${CROSS_COMPILE}gdb)
  --platform=DIR        Platform directory (default: Platform/R1S3P5)
  --uart=ADDR           UART base address (default: 0x40015000, smartl)
  --divisor=N           UART baud divisor override (default 11, see retarget.c)
  --help, -h            Show this help

Examples:
  # Full clean build + run all (DSP and non-DSP)
  ./benchmarks_gdb_r1s3p5.sh --target=10.63.56.49:1025

  # Re-run without rebuilding
  ./benchmarks_gdb_r1s3p5.sh --target=10.63.56.49:1025 --no-build

  # One benchmark only, generous wait, DSP only
  ./benchmarks_gdb_r1s3p5.sh --target=10.63.56.49:1025 --dsp-only \
                    --only=bench_ds_cnn_s_s8 --wait=30
EOF
            exit 0 ;;
        *) echo "Unknown option: $arg (try --help)"; exit 1 ;;
    esac
done

if [ -z "$GDB_TARGET" ]; then
    echo "Error: GDB target not specified."
    echo "  Use --target=HOST:PORT or set GDB_TARGET."
    exit 1
fi

if ! command -v "$GDB" &>/dev/null; then
    echo "Error: GDB not found: $GDB"
    exit 1
fi

if [ ! -d "$PLATFORM" ]; then
    echo "Error: Platform directory not found: $PLATFORM"
    exit 1
fi

# ---- Banner ----
echo "============================================================"
echo "  xtsis-nn Benchmark — Xuantie FPGA (smartl) Runner"
echo "  Platform : ${PLATFORM}"
echo "  UART     : ${UART}${UART_DIVISOR:+ (divisor=${UART_DIVISOR})}"
echo "  GDB      : ${GDB}"
echo "  Target   : ${GDB_TARGET}"
echo "  Wait     : ${WAIT_SEC}s per benchmark"
[ -n "$ONLY_BENCH" ] && echo "  Only     : ${ONLY_BENCH}"
echo "============================================================"

# ---- Build function ----
build_variant() {
    local cpu="$1"
    local build_dir="${SCRIPT_DIR}/$2"
    local label="$3"

    echo ""
    echo "------------------------------------------------------------"
    echo "  Build: $label  ->  $2/"
    [ -n "$ONLY_BENCH" ] && echo "  Target: ${ONLY_BENCH} (single)"
    echo "------------------------------------------------------------"

    cmake -S "${SCRIPT_DIR}" -B "${build_dir}" \
        -DXTSIS_NN_PATH="${XTSIS_NN_PATH}" \
        -DCMAKE_TOOLCHAIN_FILE="${SCRIPT_DIR}/toolchain-riscv-gcc.cmake" \
        -DCROSS_COMPILE="${CROSS_COMPILE}" \
        -DCPU="${cpu}" \
        -DBUILD_RTOS=ON \
        -DPLATFORM_DIR="${PLATFORM}" \
        -DBENCH_UART_BASE="${UART}" \
        ${UART_DIVISOR:+-DBENCH_UART_DIVISOR="${UART_DIVISOR}"} \
        > "${build_dir}.cmake.log" 2>&1 || {
            echo "CMake configure failed. See ${build_dir}.cmake.log"
            tail -20 "${build_dir}.cmake.log"
            exit 1
        }

    local build_target_args=()
    [ -n "$ONLY_BENCH" ] && build_target_args=(--target "$ONLY_BENCH")

    cmake --build "${build_dir}" "${build_target_args[@]}" -j"$(nproc)" \
        > "${build_dir}.build.log" 2>&1 || {
            echo "Build failed. See ${build_dir}.build.log"
            tail -30 "${build_dir}.build.log"
            exit 1
        }

    local n
    n=$(find "${build_dir}/BenchmarkCases" -maxdepth 2 -type f -name 'bench_*' \
            ! -name '*.map' ! -name '*.o' ! -name '*.obj' 2>/dev/null | wc -l)
    echo "  Built: ${n} ELFs."
}

# ---- Build ----
if [ "$DO_BUILD" -eq 1 ]; then
    rm -rf "${SCRIPT_DIR}/${BUILD_DSP_DIR}" "${SCRIPT_DIR}/${BUILD_NODSP_DIR}"
    [ "$RUN_DSP"   -eq 1 ] && build_variant "e907fdp" "${BUILD_DSP_DIR}"   "DSP (-mcpu=e907fdp)"
    [ "$RUN_NODSP" -eq 1 ] && build_variant "e907fd"  "${BUILD_NODSP_DIR}" "non-DSP (-mcpu=e907fd)"
fi

# ---- Generate per-run gdbinit (verbatim from rtos_sdk gdbinit.e907fdp) ----
GDBINIT_FILE=$(mktemp -t xtsis-nn-fpga-gdbinit.XXXXXX)
trap 'rm -f "${GDBINIT_FILE}"' EXIT

cat > "${GDBINIT_FILE}" <<EOF
# Auto-generated by benchmarks_gdb_r1s3p5.sh, mirroring
# rtos_sdk/solutions/bare_helloworld/gdbinit.e907fdp
set confirm off
set pagination off
set remotetimeout 30
target remote ${GDB_TARGET}
set \$mhcr = 0
set *0x0 = 0x6f
monitor nreset halt
load
set \$pc = Reset_Handler
continue
EOF

# ---- Run a single benchmark ----
run_bench() {
    local binary="$1"
    local label="$2"
    local name
    name=$(basename "$binary")

    echo ""
    echo "------------------------------------------------------------"
    echo "  ${label}  |  ${name}"
    echo "------------------------------------------------------------"

    if [ ! -f "$binary" ]; then
        echo "  SKIP: binary not found: $binary"
        return
    fi

    # Sanity check: confirm ELF entry is in smartl ISRAM (0x00000000-0x00030000)
    local entry entry_val
    entry=$(${CROSS_COMPILE}readelf -h "$binary" 2>/dev/null \
            | awk '/Entry point/ {print $NF}')
    if [ -n "$entry" ]; then
        entry_val=$((entry))
        if [ "$entry_val" -lt 0 ] || [ "$entry_val" -ge $((0x30000)) ]; then
            echo "  WARNING: entry $entry is NOT in ISRAM (0x00000000-0x00030000)."
            echo "           This ELF was built for a different platform."
        fi
    fi

    "$GDB" -batch -nx -x "${GDBINIT_FILE}" "$binary" &
    local gdb_pid=$!

    sleep "$WAIT_SEC"

    # Stop GDB cleanly: SIGINT first, escalate to SIGTERM after 3s.
    kill -INT "$gdb_pid" 2>/dev/null || true
    local i=0
    while kill -0 "$gdb_pid" 2>/dev/null && [ $i -lt 30 ]; do
        sleep 0.1
        i=$((i + 1))
    done
    kill -TERM "$gdb_pid" 2>/dev/null || true
    wait "$gdb_pid" 2>/dev/null || true
}

# ---- Run all benchmarks in a build dir ----
run_all() {
    local build_dir="${SCRIPT_DIR}/$1"
    local label="$2"

    if [ ! -d "$build_dir/BenchmarkCases" ]; then
        echo "WARNING: $build_dir/BenchmarkCases not found, skipping $label"
        return
    fi

    echo ""
    echo "============================================================"
    echo "  Running $label benchmarks on FPGA"
    echo "============================================================"

    if [ -n "$ONLY_BENCH" ]; then
        run_bench "$build_dir/BenchmarkCases/$ONLY_BENCH/$ONLY_BENCH" "$label"
        return
    fi

    for bench_dir in "$build_dir"/BenchmarkCases/*/; do
        local name
        name=$(basename "$bench_dir")
        local binary="$bench_dir$name"
        [ -f "$binary" ] && run_bench "$binary" "$label"
    done
}

[ "$RUN_DSP"   -eq 1 ] && run_all "${BUILD_DSP_DIR}"   "DSP"
[ "$RUN_NODSP" -eq 1 ] && run_all "${BUILD_NODSP_DIR}" "non-DSP"

echo ""
echo "============================================================"
echo "  All benchmarks done. UART output captured on the serial console."
echo "============================================================"
