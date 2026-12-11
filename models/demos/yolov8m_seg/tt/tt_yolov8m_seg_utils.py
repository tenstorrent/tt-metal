# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.yolov8m.tt.tt_yolov8m_utils import custom_preprocessor as yolov8m_custom_preprocessor
from models.demos.yolov8m.tt.tt_yolov8m_utils import preprocess_parameters


def custom_preprocessor(device, state_dict, inp_h=640, inp_w=640, mesh_mapper=None):
    # Backbone/neck/Detect + every Conv+BN of the Segment head (proto.cv1/cv2/cv3, cv4.i.0/.1).
    parameters = yolov8m_custom_preprocessor(device, state_dict, inp_h=inp_h, inp_w=inp_w, mesh_mapper=mesh_mapper)

    # Mask-coefficient branch final 1x1 Conv2d (bias, no BN), stored under the branch path
    # the same way Detect cv2/cv3 are (TtDetectCv2 looks up "<path>" for its last conv).
    for i in range(3):
        parameters[f"model.22.cv4.{i}"] = preprocess_parameters(
            state_dict, f"model.22.cv4.{i}", bfloat8=True, mesh_mapper=mesh_mapper
        )

    # Proto upsample: ConvTranspose2d(c_, c_, 2, 2) with bias; weight layout [in, out, kH, kW].
    up_w = state_dict["model.22.proto.upsample.weight"]
    up_b = state_dict["model.22.proto.upsample.bias"].reshape(1, 1, 1, -1)
    parameters["model.22.proto.upsample"] = (
        ttnn.from_torch(up_w, dtype=ttnn.float32, mesh_mapper=mesh_mapper),
        ttnn.from_torch(up_b, dtype=ttnn.float32, mesh_mapper=mesh_mapper),
    )
    return parameters


def create_custom_mesh_preprocessor(device, mesh_mapper=None, inp_h=640, inp_w=640):
    def custom_mesh_preprocessor(model, name, ttnn_module_args, convert_to_ttnn):
        return custom_preprocessor(device, model.state_dict(), inp_h=inp_h, inp_w=inp_w, mesh_mapper=mesh_mapper)

    return custom_mesh_preprocessor
