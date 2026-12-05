# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo's ungated ReLU^2 MLP, tensor-parallel over the TP columns.

``down(relu(up(x))^2)``: the dense MLP of layer 0 (8192 -> 32768) and the shared expert of every MoE layer
(8192 -> 8192). ``up`` is column-parallel, ``down`` row-parallel, and the partial sums are reduce-scattered
over TP into the hidden slice of the sharded residual stream.
"""

import ttnn
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name


class ReluSquaredMLP:
    def __init__(self, mesh_device, up, down, ccl_manager, mesh_config, cache_path):
        """``up`` ``[hidden, inter]`` and ``down`` ``[inter, hidden]`` as ``[in, out]``, or None from cache."""
        self.ccl = ccl_manager
        self.mesh_config = mesh_config
        self.up, self.down = (
            ttnn.as_tensor(
                None if w is None else w[None, None],
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
                cache_file_name=get_cache_file_name(cache_path, name),
            )
            for w, mapper, name in (
                (up, mesh_config.column_parallel(mesh_device), "up"),
                (down, mesh_config.row_parallel(mesh_device), "down"),
            )
        )
        self.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def __call__(self, x):
        h = ttnn.linear(x, self.up, dtype=ttnn.bfloat16, activation="relu", compute_kernel_config=self.compute)
        h2 = ttnn.square(h)
        h.deallocate(True)
        partial = ttnn.linear(h2, self.down, dtype=ttnn.bfloat16, compute_kernel_config=self.compute)
        h2.deallocate(True)
        return self.mesh_config.reduce_scatter(partial, self.ccl, axis=self.mesh_config.tp_axis)
