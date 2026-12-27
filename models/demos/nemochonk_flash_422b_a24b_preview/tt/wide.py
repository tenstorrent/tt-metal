# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash three-stream residuals. Each invocation makes one pass over the local TP slice."""

import struct
from pathlib import Path

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm

from .stage import CHUNK

E = ttnn.experimental
_KERNELS = Path(__file__).with_name("kernels") / "wide"
_TILE_BYTES = 32 * 32 * 2


def tile_work(mesh, n):
    _, cores, first, second, long, short = ttnn.split_work_to_cores(
        mesh.compute_with_storage_grid_size(), n, row_wise=True
    )
    # Consecutive cores start on consecutive tiles so the three planes
    # do not concentrate simultaneous reads on a single DRAM bank.
    counts = {
        c: count
        for group, count in ((first, long), (second, short))
        if count
        for c in ttnn.corerange_to_cores(group, None, True)
    }
    return cores, dict(count=counts, start={c: i for i, c in enumerate(counts)})


def _program(mesh, tensors, names, width, rows):
    write = "update" in tensors
    shortcut = "shortcut" in tensors
    n = rows * width // (32 * 32)
    cores, work = tile_work(mesh, n)
    options = E.KernelSpec.CompilerOptions(
        defines={
            "PLANE_TILES": str(n),
            "TILE_STRIDE": str(len(work["count"])),
            **({"WRITER": "1"} if write else {}),
            **({"SHORTCUT": "1"} if shortcut else {}),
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
                entry_size=_TILE_BYTES,
                num_entries=tiles * 3,
                data_format_metadata=ttnn.bfloat16,
            )
            for k, tiles in (("src", 4 if write else 3), ("dst", 3 if write else 2 if shortcut else 1))
        ],
        tensor_parameters=[E.TensorParameter(unique_id=k, spec=t.spec) for k, t in tensors.items()],
        work_units=[E.WorkUnitSpec(name="wide", kernels=["reader", "compute", "writer"], target_nodes=cores)],
    )
    return spec, work


class WideMix:
    """Mix the BF16 streams with FP32 accumulation and round once to BF16."""

    def __init__(self, mesh, factors, update_factors=None):
        self.mesh = mesh
        self.write = update_factors is not None
        if len(factors) != 3 or (self.write and len(update_factors) != 3):
            raise ValueError("Flash requires three residual streams")
        values = list(factors) + (list(update_factors) if self.write else [])
        self.coefficients = {k: struct.unpack("<I", struct.pack("<f", v))[0] for k, v in zip("abcuvw", values)}
        self.programs = {}

    @classmethod
    def writer(cls, mesh, write_logit, retention_logit, max_forget):
        write = 2.0 * torch.sigmoid(write_logit.float())
        retention = 1.0 - max_forget * torch.sigmoid(-retention_logit.float())
        return cls(mesh, retention.tolist(), write.tolist())

    def __call__(self, h, u=None, *, shortcut=None):
        if shortcut is not None and (self.write or shortcut.write or shortcut.mesh is not self.mesh):
            raise ValueError("A shared stream read needs two readers on the same mesh")
        if (u is not None) != self.write:
            raise ValueError("The residual writer requires one update")
        rows = h.shape[2]
        width = 1408
        if tuple(h.shape) != (1, 3, rows, width) or rows % 32 or (self.write and tuple(u.shape) != (1, 1, rows, width)):
            raise ValueError("Expected three tile-aligned 1408-wide residual streams")
        tensors = {"streams": h}
        if self.write:
            tensors["update"] = u
        if any(
            t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            for t in tensors.values()
        ):
            raise ValueError("Flash residuals require tiled BF16 in interleaved DRAM")

        def allocate():
            output = ttnn.empty(
                [1, 3 if self.write else 1, rows, width],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                # Up to four 640-row BF16 mixtures fit in L1 and die before attention.
                memory_config=ttnn.DRAM_MEMORY_CONFIG if self.write else ttnn.L1_MEMORY_CONFIG,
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
        key = rows, shortcut is not None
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


def reader_mix(mesh, read_logit):
    # Round the factors once before accumulating each mixture in FP32.
    return WideMix(mesh, torch.sigmoid(read_logit.float()).bfloat16().tolist())


class TtWideRead:
    def __init__(self, mesh, read_logit, norm_w, eps, *, row_capacity=None):
        self.mix = reader_mix(mesh, read_logit)
        width = norm_w.numel()
        self.distributed = TtDistributedRmsNorm(
            mesh,
            emb_dim=width,
            epsilon=eps,
            torch_weight=norm_w,
            cluster_axis=1,
            num_links=2,
            topology=ttnn.Topology.Ring,
            use_fused=True,
            row_capacity=row_capacity,
        )
        # As in Kimi / GLM MLA, reserve the persistent semaphore pair
        # before temporary L1 tensors can fragment space for the GDP relay.
        norm = self.distributed
        norm.tt_ccl.preallocate_fused_rmsnorm_resources(
            [1, 1, row_capacity or CHUNK // mesh.shape[0], width // mesh.shape[1]],
            ttnn.bfloat16,
            norm.fused_weight,
            1,
            norm.num_links,
            row_capacity=row_capacity,
        )

    def _normalize_shard(self, xb):
        out = self.distributed(xb)
        ttnn.deallocate(xb)
        return out

    def read_with_shortcut(self, h: ttnn.Tensor, shortcut):
        """Read a single TP shard once, then apply each reader's own distributed RMSNorm."""
        xb, sc = self.mix(h, shortcut=shortcut.mix)
        return self._normalize_shard(xb), shortcut._normalize_shard(sc)

    def __call__(self, h: ttnn.Tensor) -> ttnn.Tensor:
        return self._normalize_shard(self.mix(h))
