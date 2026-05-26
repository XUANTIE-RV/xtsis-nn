#!/bin/bash
#
# Build and run xtsis-nn unit tests on Xuantie FPGA (smartl bitstream)
# via T-Head DebugServer GDB-remote.
#
# Boot/load sequence mirrors rtos_sdk/solutions/bare_helloworld/gdbinit.e907fdp.
#
# Prerequisites:
#   - DebugServer running on the FPGA host, exposing GDB-remote (default :1025)
#   - riscv64-unknown-elf-gdb in PATH (or set CROSS_COMPILE / --gdb=)
#   - UART output monitored separately, e.g.
#       minicom -D /dev/ttyUSBx -b 115200
#
# Usage:
#   ./unittests_gdb_r1s3p5.sh --target=10.63.56.49:1025
#   ./unittests_gdb_r1s3p5.sh --target=10.63.56.49:1025 --no-build
#   ./unittests_gdb_r1s3p5.sh --target=10.63.56.49:1025 --dsp-only \
#                     --only=test_riscv_convolve_s8 --wait=15
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XTSIS_NN_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# ---- Defaults tuned for Xuantie FPGA (smartl) ----
GDB_TARGET="${GDB_TARGET:-}"
CROSS_COMPILE="${CROSS_COMPILE:-riscv64-unknown-elf-}"
GDB="${GDB:-${CROSS_COMPILE}gdb}"
PLATFORM="${PLATFORM:-${SCRIPT_DIR}/../BenchmarkTest/Platform/R1S3P5}"
UART="${UART:-0x40015000}"
UART_DIVISOR=""
WAIT_SEC=7
DO_BUILD=1
RUN_DSP=1
RUN_NODSP=1
ONLY_TEST=""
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
        --only=*)      ONLY_TEST="${arg#*=}" ;;
        --no-build)    DO_BUILD=0 ;;
        --dsp-only)    RUN_NODSP=0 ;;
        --nodsp-only)  RUN_DSP=0 ;;
        --clean)
            rm -rf "${SCRIPT_DIR}/${BUILD_DSP_DIR}" "${SCRIPT_DIR}/${BUILD_NODSP_DIR}"
            echo "Cleaned ${BUILD_DSP_DIR}/ and ${BUILD_NODSP_DIR}/."
            exit 0 ;;
        --help|-h)
            cat <<'EOF'
Usage: unittests_gdb_r1s3p5.sh [options]

Build and run xtsis-nn unit tests on Xuantie FPGA (smartl) via GDB remote.
Boot/load sequence mirrors rtos_sdk/solutions/bare_helloworld/gdbinit.e907fdp.

Required (one of):
  --target=HOST:PORT    GDB remote target (e.g., 10.63.56.49:1025)
                        Or set GDB_TARGET environment variable

Common options:
  --no-build            Skip build, run existing binaries
  --dsp-only            Run DSP tests only
  --nodsp-only          Run non-DSP tests only
  --only=NAME           Run a single test by name (e.g. test_riscv_convolve_s8)
  --wait=SECONDS        Per-test wait time (default: 15)
  --clean               Remove build directories and exit

Advanced options:
  --gdb=PATH            GDB binary path (default: ${CROSS_COMPILE}gdb)
  --platform=DIR        Platform directory (default: ../BenchmarkTest/Platform/R1S3P5)
  --uart=ADDR           UART base address (default: 0x40015000, smartl)
  --divisor=N           UART baud divisor override (default 11, see retarget.c)
  --help, -h            Show this help

Examples:
  # Full clean build + run all (DSP and non-DSP)
  ./unittests_gdb_r1s3p5.sh --target=10.63.56.49:1025

  # Re-run without rebuilding (--wait default is 7 seconds)
  ./unittests_gdb_r1s3p5.sh --target=10.63.56.49:1025 --no-build

  # One test only, DSP only
  ./unittests_gdb_r1s3p5.sh --target=10.63.56.49:1025 --dsp-only \
                    --only=test_riscv_convolve_s8 --wait=20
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
echo "  xtsis-nn Unit Tests — Xuantie FPGA (smartl) Runner"
echo "  Platform : ${PLATFORM}"
echo "  UART     : ${UART}${UART_DIVISOR:+ (divisor=${UART_DIVISOR})}"
echo "  GDB      : ${GDB}"
echo "  Target   : ${GDB_TARGET}"
echo "  Wait     : ${WAIT_SEC}s per test"
[ -n "$ONLY_TEST" ] && echo "  Only     : ${ONLY_TEST}"
echo "============================================================"

# ---- Build function ----
build_variant() {
    local cpu="$1"
    local build_dir="${SCRIPT_DIR}/$2"
    local label="$3"

    echo ""
    echo "------------------------------------------------------------"
    echo "  Build: $label  ->  $2/"
    [ -n "$ONLY_TEST" ] && echo "  Target: ${ONLY_TEST} (single)"
    echo "------------------------------------------------------------"

    cmake -S "${SCRIPT_DIR}" -B "${build_dir}" \
        -DXTSIS_NN_PATH="${XTSIS_NN_PATH}" \
        -DCMAKE_TOOLCHAIN_FILE="${SCRIPT_DIR}/toolchain-riscv-gcc.cmake" \
        -DCROSS_COMPILE="${CROSS_COMPILE}" \
        -DCPU="${cpu}" \
        -DBUILD_RTOS=ON \
        -DBUILD_XTSIS_NN_UNIT=ON \
        -DPLATFORM_DIR="${PLATFORM}" \
        -DBENCH_UART_BASE="${UART}" \
        ${UART_DIVISOR:+-DBENCH_UART_DIVISOR="${UART_DIVISOR}"} \
        > "${build_dir}.cmake.log" 2>&1 || {
            echo "CMake configure failed. See ${build_dir}.cmake.log"
            tail -20 "${build_dir}.cmake.log"
            exit 1
        }

    local build_target_args=()
    [ -n "$ONLY_TEST" ] && build_target_args=(--target "$ONLY_TEST")

    cmake --build "${build_dir}" "${build_target_args[@]}" -j"$(nproc)" \
        > "${build_dir}.build.log" 2>&1 || {
            echo "Build failed. See ${build_dir}.build.log"
            tail -30 "${build_dir}.build.log"
            exit 1
        }

    local n
    n=$(find "${build_dir}/TestCases" -maxdepth 2 -type f -name 'test_riscv_*' \
            ! -name '*.map' ! -name '*.o' ! -name '*.obj' ! -name '*.c' \
            ! -name '*.cmake' ! -name 'Makefile' 2>/dev/null | wc -l)
    echo "  Built: ${n} ELFs."
}

# ---- Build ----
if [ "$DO_BUILD" -eq 1 ]; then
    rm -rf "${SCRIPT_DIR}/${BUILD_DSP_DIR}" "${SCRIPT_DIR}/${BUILD_NODSP_DIR}"
    [ "$RUN_DSP"   -eq 1 ] && build_variant "e907fdp" "${BUILD_DSP_DIR}"   "DSP (-mcpu=e907fdp)"
    [ "$RUN_NODSP" -eq 1 ] && build_variant "e907fd"  "${BUILD_NODSP_DIR}" "non-DSP (-mcpu=e907fd)"
fi

# ---- Generate per-run gdbinit (verbatim from rtos_sdk gdbinit.e907fdp) ----
GDBINIT_FILE=$(mktemp -t xtsis-nn-unittest-gdbinit.XXXXXX)
trap 'rm -f "${GDBINIT_FILE}"' EXIT

cat > "${GDBINIT_FILE}" <<EOF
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

# ---- Run a single test ----
run_test() {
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

    local entry entry_val
    entry=$(${CROSS_COMPILE}readelf -h "$binary" 2>/dev/null \
            | awk '/Entry point/ {print $NF}')
    if [ -n "$entry" ]; then
        entry_val=$((entry))
        if [ "$entry_val" -lt 0 ] || [ "$entry_val" -ge $((0x30000)) ]; then
            echo "  WARNING: entry $entry is NOT in ISRAM (0x00000000-0x00030000)."
        fi
    fi

    "$GDB" -batch -nx -x "${GDBINIT_FILE}" "$binary" &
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

# ---- Run all tests in a build dir ----
run_all() {
    local build_dir="${SCRIPT_DIR}/$1"
    local label="$2"

    if [ ! -d "$build_dir/TestCases" ]; then
        echo "WARNING: $build_dir/TestCases not found, skipping $label"
        return
    fi

    echo ""
    echo "============================================================"
    echo "  Running $label unit tests on FPGA"
    echo "============================================================"

    if [ -n "$ONLY_TEST" ]; then
        run_test "$build_dir/TestCases/$ONLY_TEST/$ONLY_TEST" "$label"
        return
    fi

    for test_dir in "$build_dir"/TestCases/test_riscv_*/; do
        local name
        name=$(basename "$test_dir")
        local binary="$test_dir$name"
        [ -f "$binary" ] && run_test "$binary" "$label"
    done
}

[ "$RUN_DSP"   -eq 1 ] && run_all "${BUILD_DSP_DIR}"   "DSP"
[ "$RUN_NODSP" -eq 1 ] && run_all "${BUILD_NODSP_DIR}" "non-DSP"

echo ""
echo "============================================================"
echo "  All unit tests done. Check UART serial console for PASS/FAIL results."
echo "============================================================"
