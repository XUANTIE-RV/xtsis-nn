# SPDX-FileCopyrightText: Copyright 2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
import Lib.op_utils
import numpy as np


class Op_reshape(Lib.op_utils.Op_type):

    @staticmethod
    def get_shapes(params):
        shapes = {}
        shapes["input_tensor"] = (params["input_n"], params["input_h"], params["input_w"], params["input_c"])
        shapes["representational_dataset"] = shapes["input_tensor"]
        return shapes

    def generate_data_json(shapes, params):
        tensors = {}
        effective_scales = {}
        scales = {}
        generated_params = {}

        total_size = 1
        for dim in shapes["input_tensor"]:
            total_size *= dim

        generated_params["total_size"] = total_size

        # Generate random int8 input
        rng = np.random.default_rng(seed=params.get("seed", 42))
        input_data = rng.integers(-128, 127, size=total_size, dtype=np.int8)
        tensors["input_tensor"] = input_data

        # Reshape output is identical to input (memcpy)
        tensors["output"] = input_data.copy()

        return Lib.op_utils.Generated_data(generated_params, tensors, scales, effective_scales)
