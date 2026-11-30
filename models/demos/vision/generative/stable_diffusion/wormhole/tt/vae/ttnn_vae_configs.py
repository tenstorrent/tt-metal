# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn

GROUPNORM_EPSILON = 1e-6
GROUPNORM_GROUPS = 32


def get_default_conv_config():
    return ttnn.Conv2dConfig(
        weights_dtype=ttnn.bfloat8_b,
        deallocate_activation=True,
    )


def get_default_conv_output_dtype():
    return ttnn.bfloat16


def get_default_compute_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
