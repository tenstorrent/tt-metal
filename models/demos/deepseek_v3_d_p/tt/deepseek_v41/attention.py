# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Local queries over a replicated sliding window on one 8 by 4 Galaxy."""

from pathlib import Path

import ttnn

from .norm import TtLocalRmsNorm
from .output import TtV41Output
from .query import TtV41Query
from .window_kv import TtV41WindowKV

WINDOW = 128
DEPTH = 5120 + WINDOW


def run_workers(source, tensors, constants, scratch):
    """A 32-worker dataflow launch per chip with a private scratch page per worker."""
    addresses = [t.buffer_address() for t in tensors]
    args = list(constants)
    for t in tensors:
        args.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    workers = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))])
    cb = ttnn.CBDescriptor(
        total_size=scratch, core_ranges=workers, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, scratch)]
    )
    program = ttnn.MeshProgramDescriptor()
    for chip in range(32):
        coord = ttnn.MeshCoordinate(*divmod(chip, 4))
        rt = ttnn.RuntimeArgs()
        for i in range(32):
            rt[i % 8][i // 8] = [*addresses, chip, i]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).with_name(source)),
            core_ranges=workers,
            compile_time_args=args,
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
            kernels=[kernel], cbs=[cb], semaphores=[]
        )
    ttnn.generic_op(tensors, program)


class Window:
    """One ring per slot per layer, with space for one pulled-back chunk.

    Input is a validated single-user record. The runner must never resume
    further than one chunk behind the previous end without replaying the prefix.
    Both the indices and the cache are borrowed until the next invocation.
    """

    def __init__(self, mesh, slots):
        self.slots = slots
        self.mesh = mesh
        self.cache = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, slots * DEPTH, 512]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.indices = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 160, 128]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def __call__(self, kv, metadata):
        # The column varies fastest in the logical token numbering.
        row = ttnn.all_gather(kv, dim=2, cluster_axis=1)
        gathered = ttnn.all_gather(row, dim=2, cluster_axis=0)
        values = ttnn.to_layout(gathered, ttnn.ROW_MAJOR_LAYOUT)
        tensors = [metadata, values, self.cache, self.indices]
        run_workers("window.cpp", tensors, [self.slots], 16448)
        return self.cache, self.indices


class FlashAttention:
    """Flash sliding and compressed attention. All 64 heads run on each chip."""

    def __init__(self, mesh, checkpoint, layer, slots, *, pairs=None, owner=False):
        self.pairs, self.owner = pairs, owner
        if (layer >= 2) != (pairs is not None) or (owner and pairs is None):
            raise ValueError("Subsequent Flash blocks require compressed attention")
        prefix = f"layers.{layer}."
        names = [
            "attn_norm.weight",
            "attn.attn_sink",
            *(f"attn.{key}.weight" for key in ("wq_a", "q_norm", "wq_b", "wkv", "kv_norm", "wo_a", "wo_b")),
        ]
        state = checkpoint.load(*(prefix + k for k in names))
        norm, sink, a, q_norm, b, wkv, kv_norm, wo_a, wo_b = [state[prefix + k] for k in names]
        eps = 1e-20
        self.norm = TtLocalRmsNorm(mesh, weight=norm.bfloat16(), norm_eps=eps)
        self.query = TtV41Query(mesh, wq_a=a, q_norm=q_norm, wq_b=b, norm_eps=eps)
        self.kv = TtV41WindowKV(mesh, wkv=wkv, kv_norm=kv_norm, norm_eps=eps)
        self.output = TtV41Output(mesh, wo_a=wo_a, wo_b=wo_b, o_groups=8)
        self.window = Window(mesh, slots)
        self.scale = 512**-0.5
        self.sink = ttnn.from_torch(
            sink.float().reshape(1, 1, 1, -1) / self.scale,
            dtype=ttnn.bfloat16,
            device=mesh,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )

    def __call__(self, x, rope, metadata, *, angles=None, positions=None):
        norm = self.norm(ttnn.typecast(x, ttnn.bfloat16))
        latent, q = self.query(norm, rope)
        kv = self.kv(norm, rope)
        table, indices = self.window(kv, metadata)
        if self.pairs is not None:
            if self.owner:
                self.pairs.update(norm, latent, rope, metadata, angles, positions)
            table, indices = self.pairs.extend(table)
        result = ttnn.transformer.sparse_sdpa(
            ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT),
            table,
            indices,
            512,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=self.scale,
            k_chunk_size=128,
            attention_sink=self.sink,
            compute_kernel_config=self.query.compute,
        )
        return self.output(ttnn.to_layout(result, ttnn.TILE_LAYOUT), rope)
