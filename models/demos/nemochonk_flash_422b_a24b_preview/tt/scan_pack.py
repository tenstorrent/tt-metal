# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Pack three GDP updates per token into K3.1 scan tiles."""

from pathlib import Path

import ttnn

from .gdp import STEPS
from .wide import tile_work

E = ttnn.experimental
_KERNELS = Path(__file__).with_name("kernels") / "gdp"
_FIELDS = ("q", "k", "v", "gate", "beta")
_WIDTHS = (1536, 1536, 1536, 12, 32)


def _program(mesh, tensors, rows):
    # Each work item processes 32 chronological tokens for one column tile.
    cores, work = tile_work(mesh, rows // 32 * sum((width + 31) // 32 for width in _WIDTHS))

    def dm(name, config, binding, keys):
        return E.KernelSpec(
            unique_id=name,
            source=str(_KERNELS / (name + ".cpp")),
            hw_config=config,
            dfb_bindings=[binding],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name=k, accessor_name=k) for k in keys],
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
                runtime_arg_names=["count", "start"], common_runtime_arg_names=["length"]
            ),
        )

    spec = E.ProgramSpec(
        name="flash_gdp_scan_pack",
        kernels=[
            dm("reader", E.create_reader_datamovement_config(), E.producer_of("data", "data"), _FIELDS),
            dm(
                "writer",
                E.create_writer_datamovement_config(),
                E.consumer_of("data", "data"),
                ["out_" + k for k in _FIELDS],
            ),
        ],
        dataflow_buffers=[
            E.DataflowBufferSpec(unique_id="data", entry_size=2048, num_entries=18, data_format_metadata=ttnn.bfloat16)
        ],
        tensor_parameters=[E.TensorParameter(unique_id=k, spec=t.spec) for k, t in tensors.items()],
        work_units=[E.WorkUnitSpec(name="pack", kernels=["reader", "writer"], target_nodes=cores)],
    )
    return spec, work


class ScanPacker:
    """Expand one SP shard. The convolution orders each branch by owner, update and head."""

    def __init__(self, mesh, rows):
        if STEPS != 3 or rows <= 0 or rows % 32:
            raise ValueError("Expected a whole number of 32-token groups with three updates per token")
        self.mesh = mesh
        self.rows = rows
        self.program = None

    def __call__(self, q, k, v, gate, beta, length):
        if not 0 < length <= self.rows:
            raise ValueError("Invalid valid prefix length")
        tensors = dict(zip(_FIELDS, (q, k, v, gate, beta)))
        outputs = {}
        for name, width, cols in zip(_FIELDS, _WIDTHS, (1536, 4608, 2304, 32, 96)):
            x = tensors[name]
            if (
                tuple(x.shape) != (1, self.rows, cols)
                or x.dtype != ttnn.bfloat16
                or x.layout != ttnn.TILE_LAYOUT
                or x.memory_config() != (ttnn.L1_MEMORY_CONFIG if name != "gate" else ttnn.DRAM_MEMORY_CONFIG)
            ):
                raise ValueError(f"Expected tiled BF16 {name} in the expected interleaved storage with {cols} columns")
            out = ttnn.empty(
                [1, self.rows * STEPS, width],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            out.update_tensor_topology(x.tensor_topology())
            tensors["out_" + name] = out
            outputs[name] = out
        if self.program is None:
            self.program = _program(self.mesh, tensors, self.rows)
        spec, work = self.program
        args = E.ProgramRunArgs(
            kernel_run_args=[
                E.KernelRunArgs(
                    kernel="reader", runtime_arg_values=work, common_runtime_arg_values=dict(length=length)
                ),
                E.KernelRunArgs(
                    kernel="writer", runtime_arg_values=work, common_runtime_arg_values=dict(length=length)
                ),
            ],
            tensor_args=tensors,
        )
        E.generic_op(list(tensors.values()), spec, args)
        return outputs
