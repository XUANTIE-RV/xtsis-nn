#!/usr/bin/env python3
"""
Standalone generator for mul_acc_s16 / mul_acc_s16_spill test data.
Does NOT require TensorFlow - uses only NumPy.
"""
import os
import shutil
import subprocess
import numpy as np

OUTDIR = 'TestCases/TestData/'
PREGEN = 'PregeneratedData/'
CLANG_FORMAT = 'clang-format-12 -i'


def load_multiple_dim_array_from_txt(filepath):
    with open(filepath) as f:
        shape = list(map(int, next(f)[1:].split(',')))
        data = np.genfromtxt(f, delimiter=',').reshape(shape)
    return data.astype(np.float32)


def save_multiple_dim_array_in_txt(filepath, data):
    header = ','.join(map(str, data.shape))
    np.savetxt(filepath, data.reshape(-1, data.shape[-1]), header=header, delimiter=',')


def format_file(filepath):
    parts = CLANG_FORMAT.split(' ')
    parts.append(filepath)
    if shutil.which(parts[0]) is None:
        print(f"WARNING: {parts[0]} not found, skipping formatting for {filepath}")
        return
    subprocess.run(parts)


def write_c_array(headers_dir, dataset, name, array, datatype="int16_t", generated_files=None):
    filename = name + "_data.h"
    filepath = headers_dir + filename
    if generated_files is not None:
        generated_files.append(filename)

    w = array.ravel()
    size = w.size

    print(f"Generating C header {filepath}...")
    with open(filepath, "w+") as f:
        f.write("#pragma once\n")
        f.write("#include <stdint.h>\n\n")
        if size > 0:
            f.write(f"const {datatype} {dataset}_{name}[{size}] =\n{{\n")
            for i in range(size - 1):
                f.write(f"  {int(w[i])},\n")
            f.write(f"  {int(w[size - 1])}\n")
            f.write("};\n")
    format_file(filepath)


def write_config(headers_dir, dataset, dst_size, out_act_min, out_act_max,
                 input1_offset, input2_offset, output_mult, output_shift, output_offset,
                 generated_files=None):
    filename = "config_data.h"
    filepath = headers_dir + filename
    if generated_files is not None:
        generated_files.append(filename)

    prefix = dataset.upper()
    print(f"Writing C header with config data {filepath}...")
    with open(filepath, "w+") as f:
        f.write("#pragma once\n")
        f.write(f"#define {prefix}_DST_SIZE {dst_size}\n")
        f.write(f"#define {prefix}_OUT_ACTIVATION_MIN {out_act_min}\n")
        f.write(f"#define {prefix}_OUT_ACTIVATION_MAX {out_act_max}\n")
        f.write(f"#define {prefix}_INPUT1_OFFSET {input1_offset}\n")
        f.write(f"#define {prefix}_INPUT2_OFFSET {input2_offset}\n")
        f.write(f"#define {prefix}_OUTPUT_MULT {output_mult}\n")
        f.write(f"#define {prefix}_OUTPUT_SHIFT {output_shift}\n")
        f.write(f"#define {prefix}_OUTPUT_OFFSET {output_offset}\n")
    format_file(filepath)


def write_wrapper(headers_dir, generated_files):
    filepath = headers_dir + "test_data.h"
    print(f"Generating C header wrapper {filepath}...")
    with open(filepath, "w+") as f:
        f.write("#pragma once\n")
        for hdr in generated_files:
            f.write(f'#include "{hdr}"\n')
    format_file(filepath)


# --- requantize logic (matches MulAccSettings) ---
def to_int32(value):
    value &= 0xFFFFFFFF
    if value >= 0x80000000:
        value -= 0x100000000
    return value


def doubling_high_mult_no_sat(multiplicand, multiplier):
    product = (1 << 30) + int(multiplicand) * int(multiplier)
    return to_int32(product >> 31)


def divide_by_power_of_two(dividend, exponent):
    if exponent == 0:
        return dividend
    remainder_mask = (1 << exponent) - 1
    remainder = remainder_mask & dividend
    result = dividend >> exponent
    threshold = remainder_mask >> 1
    if result < 0:
        threshold += 1
    if remainder > threshold:
        result += 1
    return result


def requantize(value, multiplier, shift):
    left_shift = shift if shift > 0 else 0
    right_shift = -shift if shift < 0 else 0
    shifted_value = to_int32(int(np.int64(value)) * (1 << left_shift))
    multiplied = doubling_high_mult_no_sat(shifted_value, multiplier)
    return divide_by_power_of_two(multiplied, right_shift)


def generate_mul_acc(dataset, x_in, y_in, channels, randmin, randmax,
                     output_init_min, output_init_max,
                     out_act_min, out_act_max, output_mult, output_shift):
    headers_dir = OUTDIR + dataset + '/'
    os.makedirs(headers_dir, exist_ok=True)
    pregen_dir = PREGEN + dataset + '/'

    input_shape = (1, y_in, x_in, channels)

    # Load pre-generated data
    input1 = load_multiple_dim_array_from_txt(pregen_dir + 'input.txt')
    input2 = load_multiple_dim_array_from_txt(pregen_dir + 'kernel.txt')
    output_init = load_multiple_dim_array_from_txt(pregen_dir + 'output_init.txt')

    input1 = input1.astype(np.int32).ravel()
    input2 = input2.astype(np.int32).ravel()
    output_init = output_init.astype(np.int32).ravel()

    # Compute reference output
    output_ref = np.empty_like(output_init)
    for i in range(output_init.size):
        multiplied = input1[i] * input2[i]
        requantized = requantize(multiplied, output_mult, output_shift)
        accumulated = requantized + output_init[i]
        output_ref[i] = np.clip(accumulated, out_act_min, out_act_max)

    dst_size = 1 * y_in * x_in * channels
    generated_files = []

    write_c_array(headers_dir, dataset, "input1", input1.astype(np.int16), generated_files=generated_files)
    write_c_array(headers_dir, dataset, "input2", input2.astype(np.int16), generated_files=generated_files)
    write_c_array(headers_dir, dataset, "output_init", output_init.astype(np.int16), generated_files=generated_files)
    write_c_array(headers_dir, dataset, "output_ref", output_ref.astype(np.int16), generated_files=generated_files)
    write_config(headers_dir, dataset, dst_size, out_act_min, out_act_max,
                 0, 0, output_mult, output_shift, 0, generated_files=generated_files)
    write_wrapper(headers_dir, generated_files)
    print(f"=== {dataset} done ===\n")


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    generate_mul_acc('mul_acc_s16',
                     x_in=8, y_in=1, channels=1,
                     randmin=-100, randmax=100,
                     output_init_min=-1000, output_init_max=1000,
                     out_act_min=-10000, out_act_max=10000,
                     output_mult=1073741824, output_shift=1)

    generate_mul_acc('mul_acc_s16_spill',
                     x_in=9, y_in=1, channels=1,
                     randmin=-40, randmax=40,
                     output_init_min=-450, output_init_max=450,
                     out_act_min=-500, out_act_max=500,
                     output_mult=1073741824, output_shift=1)
