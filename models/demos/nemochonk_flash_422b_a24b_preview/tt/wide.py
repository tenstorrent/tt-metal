# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash three-stream residuals. Each invocation makes one pass over the local TP slice."""

import struct
from pathlib import Path

import ttnn

E = ttnn.experimental
_KERNELS = Path(__file__).with_name("kernels") / "wide"
_TILE_BYTES = 32 * 32 * 2


def tile_work(mesh, n):
    _, cores, first, second, long, short = ttnn.split_work_to_cores(
        mesh.compute_with_storage_grid_size(), n, row_wise=True
    )
    counts, offsets = {}, {}
    start = 0
    for group, count in ((first, long), (second, short)):
        if count:
            for core in ttnn.corerange_to_cores(group, None, True):
                counts[core] = count
                offsets[core] = start
                start += count
    return cores, dict(count=counts, start=offsets)


def _program(mesh, tensors, names, width, rows):
    write = "update" in tensors
    shortcut = "shortcut" in tensors
    n = rows * width // (32 * 32)
    cores, work = tile_work(mesh, n)
    options = E.KernelSpec.CompilerOptions(
        defines={
            "LOCAL_TILES": str(width // 32),
            **({"WRITER": "1"} if write else {}),
            **({"SHORTCUT": "1"} if shortcut else {}),
            **({"FP32_OUT": "1"} if tensors["out"].dtype == ttnn.float32 else {}),
        }
    )

    def dm(name, hw, binding, tensors):
        return E.KernelSpec(
            unique_id=name,
            source=str(_KERNELS / (name + ".cpp")),
            hw_config=hw,
            dfb_bindings=[binding],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name=k, accessor_name=k) for k in tensors],
            compiler_options=options,
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["count", "start"]),
        )

    spec = E.ProgramSpec(
        name="flash_wide_write" if write else "flash_wide_read_shortcut" if shortcut else "flash_wide_read",
        kernels=[
            dm(
                "reader",
                E.create_reader_datamovement_config(),
                E.producer_of("src", "src"),
                ["streams", "update"] if write else ["streams"],
            ),
            E.KernelSpec(
                unique_id="compute",
                source=str(_KERNELS / "compute.cpp"),
                hw_config=E.ComputeHardwareConfig(
                    fpu_math_fidelity=ttnn.MathFidelity.HiFi4,
                    sfpu_precision_mode=E.Precision.Precise,
                    enable_32_bit_dest=True,
                    unpack_modes={"src": E.UnpackMode.UnpackToDest} if tensors["streams"].dtype == ttnn.float32 else {},
                ),
                dfb_bindings=[E.consumer_of("src", "src"), E.producer_of("dst", "dst")],
                compiler_options=options,
                runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
                    runtime_arg_names=["count"], common_runtime_arg_names=list(names)
                ),
            ),
            dm(
                "writer",
                E.create_writer_datamovement_config(),
                E.consumer_of("dst", "dst"),
                ["out", "shortcut"] if shortcut else ["out"],
            ),
        ],
        dataflow_buffers=[
            E.DataflowBufferSpec(
                unique_id=k,
                entry_size=_TILE_BYTES * (2 if dtype == ttnn.float32 else 1),
                num_entries=tiles * 3,
                data_format_metadata=dtype,
            )
            for k, tiles, dtype in (
                ("src", 4 if write else 3, tensors["streams"].dtype),
                ("dst", 3 if write else 2 if shortcut else 1, tensors["out"].dtype),
            )
        ],
        tensor_parameters=[E.TensorParameter(unique_id=k, spec=t.spec) for k, t in tensors.items()],
        work_units=[E.WorkUnitSpec(name="wide", kernels=["reader", "compute", "writer"], target_nodes=cores)],
    )
    return spec, work


class WideMix:
    """Keep residual precision on writes. Reads return BF16 for the sublayer."""

    def __init__(self, mesh, factors, update_factors=None):
        self.mesh = mesh
        self.write = update_factors is not None
        if len(factors) != 3 or (self.write and len(update_factors) != 3):
            raise ValueError("Flash requires three residual streams")
        values = list(factors) + (list(update_factors) if self.write else [])
        self.coefficients = {k: struct.unpack("<I", struct.pack("<f", v))[0] for k, v in zip("abcuvw", values)}
        self.programs = {}

    def __call__(self, h, u=None, *, read_memory_config=ttnn.DRAM_MEMORY_CONFIG, shortcut=None):
        if shortcut is not None and (self.write or shortcut.write or shortcut.mesh is not self.mesh):
            raise ValueError("A shared stream read needs two readers on the same mesh")
        if (u is not None) != self.write:
            raise ValueError("The residual writer requires one update")
        if read_memory_config not in (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG):
            raise ValueError("Flash mixtures require interleaved DRAM or L1")
        if self.write and read_memory_config != ttnn.DRAM_MEMORY_CONFIG:
            raise ValueError("The three residual streams must stay in DRAM")
        rows = h.shape[2]
        width = 1408
        if (
            tuple(h.shape) != (1, 1, rows, 3 * width)
            or rows % 32
            or (self.write and tuple(u.shape) != (1, 1, rows, width))
        ):
            raise ValueError("Expected three tile-aligned 1408-wide residual streams")
        tensors = {"streams": h}
        if self.write:
            if u.dtype != ttnn.bfloat16:
                raise ValueError("Expected a BF16 sublayer update")
            tensors["update"] = ttnn.typecast(u, h.dtype) if h.dtype == ttnn.float32 else u
        if any(
            t.dtype not in (ttnn.bfloat16, ttnn.float32)
            or t.layout != ttnn.TILE_LAYOUT
            or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            for t in tensors.values()
        ):
            raise ValueError("Flash residuals require tiled BF16 or FP32 in interleaved DRAM")

        def allocate():
            output = ttnn.empty(
                [1, 1, rows, 3 * width if self.write else width],
                dtype=h.dtype if self.write else ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=read_memory_config,
            )
            output.update_tensor_topology(h.tensor_topology())
            return output

        out = allocate()
        tensors["out"] = out
        coefficients = self.coefficients
        if shortcut is not None:
            # The first mixture uses a,b,c and the shortcut uses u,v,w. Both
            # coefficient triples are runtime arguments, including on cache hits.
            coefficients = coefficients | {
                dst: shortcut.coefficients[src] for dst, src in zip("uvw", "abc", strict=True)
            }
            tensors["shortcut"] = allocate()
        key = rows, h.dtype, read_memory_config == ttnn.L1_MEMORY_CONFIG, shortcut is not None
        if key not in self.programs:
            self.programs[key] = _program(self.mesh, tensors, coefficients, width, rows)
        spec, work = self.programs[key]
        args = E.ProgramRunArgs(
            kernel_run_args=[
                E.KernelRunArgs(kernel="reader", runtime_arg_values=work),
                E.KernelRunArgs(
                    kernel="compute",
                    runtime_arg_values={"count": work["count"]},
                    common_runtime_arg_values=coefficients,
                ),
                E.KernelRunArgs(kernel="writer", runtime_arg_values=work),
            ],
            tensor_args=tensors,
        )
        E.generic_op(list(tensors.values()), spec, args)
        return out if shortcut is None else (out, tensors["shortcut"])
