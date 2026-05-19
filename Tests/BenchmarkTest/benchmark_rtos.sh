#!/bin/bash
#
# Build and run CMSIS-NN benchmarks as baremetal ELF (self-contained, no rtos_sdk).
#
# Usage:
#   ./benchmark_rtos.sh                     # Build DSP version + run via QEMU
#   ./benchmark_rtos.sh --no-dsp            # Build non-DSP version
#   ./benchmark_rtos.sh --build-only        # Build only (for FPGA loading)
#   ./benchmark_rtos.sh --uart=0x40015000   # Custom UART base address
#   ./benchmark_rtos.sh --timeout=30        # Per-benchmark QEMU timeout
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMSIS_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PLATFORM_DIR="${SCRIPT_DIR}/Platform/d133cbs"
UART_BASE="0x40015000"
UART_DIVISOR=""
CROSS_COMPILE="${CROSS_COMPILE:-riscv64-unknown-elf-}"

QEMU="${QEMU:-qemu-system-riscv32}"
QEMU_MACHINE="${QEMU_MACHINE:-smartl}"
QEMU_CPU="${QEMU_CPU:-e907fdp}"
QEMU_TIMEOUT="${QEMU_TIMEOUT:-120}"
BUILD_ONLY=0
NO_DSP=0

BENCHMARKS=(bench_softmax_s8 bench_avgpool_s8 bench_fully_connected_s8 bench_convolve_s8 bench_depthwise_conv_s8)

for arg in "$@"; do
    case $arg in
        --uart=*)      UART_BASE="${arg#*=}" ;;
        --divisor=*)   UART_DIVISOR="${arg#*=}" ;;
        --platform=*)  PLATFORM_DIR="${arg#*=}" ;;
        --timeout=*)   QEMU_TIMEOUT="${arg#*=}" ;;
        --qemu-cpu=*)  QEMU_CPU="${arg#*=}" ;;
        --no-dsp)      NO_DSP=1 ;;
        --build-only)  BUILD_ONLY=1 ;;
        --clean)       rm -rf "${SCRIPT_DIR}/build-rtos-dsp" "${SCRIPT_DIR}/build-rtos-nodsp"; echo "Cleaned."; exit 0 ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo "  --no-dsp              Build with -mcpu=e907fd (no P extension)"
            echo "  --build-only          Build ELFs without running QEMU"
            echo "  --uart=0x40015000     UART base address"
            echo "  --platform=dir        Platform support directory"
            echo "  --qemu-cpu=e907fdp    QEMU CPU model"
            echo "  --timeout=120         Per-benchmark QEMU timeout in seconds"
            echo "  --clean               Remove all build directories"
            exit 0 ;;
        *) echo "Unknown: $arg"; exit 1 ;;
    esac
done

# DSP vs non-DSP: only the -mcpu flag differs.
#   DSP:    -mcpu=e907fdp  (P extension → __riscv_dsp → RISCV_MATH_DSP)
#   no-DSP: -mcpu=e907fd   (no P extension → scalar C fallback)
if [ "${NO_DSP}" -eq 1 ]; then
    CPU="e907fd"
    BUILD_DIR="${SCRIPT_DIR}/build-rtos-nodsp"
    DSP_LABEL="non-DSP (-mcpu=e907fd)"
else
    CPU="e907fdp"
    BUILD_DIR="${SCRIPT_DIR}/build-rtos-dsp"
    DSP_LABEL="DSP (-mcpu=e907fdp)"
fi

echo "============================================================"
echo "  CMSIS-NN Benchmark RTOS Build"
echo "  Mode:     ${DSP_LABEL}"
echo "  UART:     ${UART_BASE}"
echo "  Platform: ${PLATFORM_DIR}"
if [ "${BUILD_ONLY}" -eq 0 ]; then
echo "  QEMU:     ${QEMU} -machine ${QEMU_MACHINE} -cpu ${QEMU_CPU}"
fi
echo "============================================================"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMSIS_PATH="${CMSIS_PATH}" \
    -DCMAKE_TOOLCHAIN_FILE="${SCRIPT_DIR}/toolchain-riscv-gcc.cmake" \
    -DCROSS_COMPILE="${CROSS_COMPILE}" \
    -DCPU="${CPU}" \
    -DBUILD_RTOS=ON \
    -DPLATFORM_DIR="${PLATFORM_DIR}" \
    -DBENCH_UART_BASE="${UART_BASE}" \
    ${UART_DIVISOR:+-DBENCH_UART_DIVISOR="${UART_DIVISOR}"}

cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo ""
echo "=== Build complete ==="

if [ "${BUILD_ONLY}" -eq 1 ]; then
    for b in "${BENCHMARKS[@]}"; do echo "  ${BUILD_DIR}/BenchmarkCases/${b}/${b}"; done
    exit 0
fi

# ---- Run via QEMU system-mode ----
RESULTS=$(mktemp)
trap "rm -f ${RESULTS}" EXIT

echo ""
echo "=== Running via QEMU (${QEMU_MACHINE}/${QEMU_CPU}) ==="
for bench in "${BENCHMARKS[@]}"; do
    BIN="${BUILD_DIR}/BenchmarkCases/${bench}/${bench}"
    [ -f "${BIN}" ] || { echo "  ${bench}: NOT FOUND"; continue; }

    echo -n "  ${bench}... "
    OUTPUT=$(timeout "${QEMU_TIMEOUT}" "${QEMU}" \
        -machine "${QEMU_MACHINE}" -cpu "${QEMU_CPU}" \
        -nographic -kernel "${BIN}" </dev/null 2>/dev/null || true)

    LINES=$(echo "${OUTPUT}" | grep "^BENCH_RESULT," || true)
    if [ -n "${LINES}" ]; then
        echo "OK ($(echo "${LINES}" | wc -l) results)"
        echo "${LINES}" >> "${RESULTS}"
    else
        echo "NO OUTPUT"
    fi
done

if [ -s "${RESULTS}" ]; then
    echo ""
    echo "============================================================"
    printf "%-40s %12s %12s %12s\n" "Benchmark" "Min" "Avg" "Max"
    printf "%-40s %12s %12s %12s\n" "----------------------------------------" "------------" "------------" "------------"
    while IFS=',' read -r _ name min_c avg_c max_c _; do
        printf "%-40s %12s %12s %12s\n" "${name}" "${min_c}" "${avg_c}" "${max_c}"
    done < "${RESULTS}"
    echo "============================================================"
else
    echo ""
    echo "No results. Check UART address (--uart=) or increase timeout (--timeout=)."
fi
echo "Done."
