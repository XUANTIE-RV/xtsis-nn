# SPDX-FileCopyrightText: Copyright 2010-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-FileCopyrightText: Copyright 2024-2026 C-SKY Microsystems Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the License); you may
# not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an AS IS BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
from test_settings import TestSettings

import numpy as np


class MulAccSettings(TestSettings):

    def __init__(self,
                 dataset,
                 testtype,
                 regenerate_weights,
                 regenerate_input,
                 regenerate_biases,
                 schema_file,
                 channels=1,
                 x_in=8,
                 y_in=1,
                 randmin=-100,
                 randmax=100,
                 output_init_min=-1000,
                 output_init_max=1000,
                 out_activation_min=TestSettings.INT16_MIN,
                 out_activation_max=TestSettings.INT16_MAX,
                 output_mult=1073741824,
                 output_shift=1,
                 interpreter="tensorflow"):
        super().__init__(dataset,
                         testtype,
                         regenerate_weights,
                         regenerate_input,
                         regenerate_biases,
                         schema_file,
                         in_ch=channels,
                         out_ch=channels,
                         x_in=x_in,
                         y_in=y_in,
                         w_x=1,
                         w_y=1,
                         stride_x=1,
                         stride_y=1,
                         pad=False,
                         randmin=randmin,
                         randmax=randmax,
                         batches=1,
                         generate_bias=False,
                         relu6=False,
                         out_activation_min=out_activation_min,
                         out_activation_max=out_activation_max,
                         int16xint8=True,
                         interpreter=interpreter)

        self.x_output = x_in
        self.y_output = y_in
        self.output_mult = output_mult
        self.output_shift = output_shift
        self.input1_zero_point = 0
        self.input2_zero_point = 0
        self.output_zero_point = 0
        self.output_init_mins = output_init_min
        self.output_init_maxs = output_init_max
        self.output_init_table_file = self.pregenerated_data_dir + self.testdataset + '/' + 'output_init.txt'

    @staticmethod
    def _to_int32(value):
        value &= 0xFFFFFFFF
        if value >= 0x80000000:
            value -= 0x100000000
        return value

    @classmethod
    def _doubling_high_mult_no_sat(cls, multiplicand, multiplier):
        product = (1 << 30) + int(multiplicand) * int(multiplier)
        return cls._to_int32(product >> 31)

    @staticmethod
    def _divide_by_power_of_two(dividend, exponent):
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

    @classmethod
    def _requantize(cls, value, multiplier, shift):
        left_shift = shift if shift > 0 else 0
        right_shift = -shift if shift < 0 else 0

        shifted_value = cls._to_int32(int(np.int64(value)) * (1 << left_shift))
        multiplied = cls._doubling_high_mult_no_sat(shifted_value, multiplier)
        return cls._divide_by_power_of_two(multiplied, right_shift)

    def generate_data(self, input_data1=None, input_data2=None, output_init=None) -> None:
        input_shape = (1, self.y_input, self.x_input, self.input_ch)

        input_data1 = self.get_randomized_data(list(input_shape),
                                               self.inputs_table_file,
                                               regenerate=self.regenerate_new_input,
                                               decimals=0)
        input_data2 = self.get_randomized_data(list(input_shape),
                                               self.kernel_table_file,
                                               regenerate=self.regenerate_new_weights,
                                               decimals=0)
        output_init = self.get_randomized_data(list(input_shape),
                                               self.output_init_table_file,
                                               regenerate=self.regenerate_new_bias,
                                               decimals=0,
                                               minrange=self.output_init_mins,
                                               maxrange=self.output_init_maxs)

        input_data1 = input_data1.numpy().astype(np.int32).ravel()
        input_data2 = input_data2.numpy().astype(np.int32).ravel()
        output_init = output_init.numpy().astype(np.int32).ravel()

        output_ref = np.empty_like(output_init)
        for i in range(output_init.size):
            multiplied = input_data1[i] * input_data2[i]
            requantized = self._requantize(multiplied, self.output_mult, self.output_shift)
            accumulated = requantized + output_init[i]
            output_ref[i] = np.clip(accumulated, self.out_activation_min, self.out_activation_max)

        self.generate_c_array("input1", input_data1.astype(np.int16), datatype="int16_t")
        self.generate_c_array("input2", input_data2.astype(np.int16), datatype="int16_t")
        self.generate_c_array("output_init", output_init.astype(np.int16), datatype="int16_t")
        self.generate_c_array(self.output_data_file_prefix, output_ref.astype(np.int16), datatype="int16_t")

        self.write_c_config_header()
        self.write_c_header_wrapper()

    def write_c_config_header(self) -> None:
        super().write_c_config_header(write_common_parameters=False)

        filename = self.config_data
        filepath = self.headers_dir + filename
        prefix = self.testdataset.upper()

        with open(filepath, "a") as f:
            f.write("#define {}_DST_SIZE {}\n".format(prefix,
                                                      self.batches * self.y_input * self.x_input * self.input_ch))
            f.write("#define {}_OUT_ACTIVATION_MIN {}\n".format(prefix, self.out_activation_min))
            f.write("#define {}_OUT_ACTIVATION_MAX {}\n".format(prefix, self.out_activation_max))
            f.write("#define {}_INPUT1_OFFSET {}\n".format(prefix, self.input1_zero_point))
            f.write("#define {}_INPUT2_OFFSET {}\n".format(prefix, self.input2_zero_point))
            f.write("#define {}_OUTPUT_MULT {}\n".format(prefix, self.output_mult))
            f.write("#define {}_OUTPUT_SHIFT {}\n".format(prefix, self.output_shift))
            f.write("#define {}_OUTPUT_OFFSET {}\n".format(prefix, self.output_zero_point))
