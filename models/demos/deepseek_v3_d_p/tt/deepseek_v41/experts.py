# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Full-width Flash expert parallelism. All chips keep complete token vectors."""

import torch

import ttnn

from .expert_cache import EXPERTS, HIDDEN, INNER, load_experts
from .norm import TtLocalRmsNorm
from .router import TtLocalRouter

LOCAL = EXPERTS // 32
GROUPS = 20


def _program(width):
    # 144 and 160 output tiles respectively. Four columns per worker.
    grid = {2 * INNER: (9, 4), HIDDEN: (10, 4)}[width]
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=4,
        out_subblock_h=1,
        out_subblock_w=4,
        out_block_h=1,
        out_block_w=4,
        per_core_M=1,
        per_core_N=4,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def _gather(x):
    row = ttnn.all_gather(x, dim=2, cluster_axis=1)
    return ttnn.all_gather(row, dim=2, cluster_axis=0)


class FlashExperts:
    """One shared expert on every chip and 12 complete routed experts per chip.

    A chip scores its own 160 tokens. Gather the inputs and the six nonzero
    weights per row (stored densely) in the same order. A device-local selection
    matrix picks the scores for the experts resident there. Only 32-token
    groups with a live assignment run that expert. Sum across chips in the
    reverse order of the gathers, returning each token to its original chip.
    """

    def __init__(self, mesh, checkpoint, layer, config, cache):
        if tuple(mesh.shape) != (8, 4) or (
            config["n_routed_experts"],
            config["num_experts_per_tok"],
            config["moe_intermediate_size"],
            config["n_shared_experts"],
            config["swiglu_limit"],
            config["routed_scaling_factor"],
        ) != (384, 6, 2304, 1, 10, 1.5):
            raise ValueError("Expected Flash 1017 experts on an 8 by 4 Galaxy")
        prefix = f"layers.{layer}."
        names = ["ffn_norm.weight", "ffn.gate.weight", "ffn.gate.bias"]
        names.extend(f"ffn.shared_experts.w{i}.weight" for i in (1, 2, 3))
        state = checkpoint.load(*(prefix + n for n in names))
        norm, gate, bias, w1, w2, w3 = (state[prefix + n] for n in names)
        self.norm = TtLocalRmsNorm(mesh, weight=norm.bfloat16(), norm_eps=config["rms_norm_eps"])
        self.router = TtLocalRouter(mesh, weight=gate, bias=bias)

        def upload(t, *, dtype=ttnn.bfloat16, dim=None):
            mapper = ttnn.ShardTensorToMesh(mesh, dim=dim) if dim is not None else ttnn.ReplicateTensorToMesh(mesh)
            return ttnn.from_torch(
                t.contiguous(), dtype=dtype, device=mesh, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
            )

        self.shared = [upload(w.T) for w in (w1, w2, w3)]
        self.zeros = upload(torch.zeros((1, 1, 160, EXPERTS)))
        self.select = upload(torch.eye(EXPERTS), dim=1)
        self.gate_up, self.down = [
            upload(load_experts(cache, layer, key), dtype=ttnn.bfloat4_b, dim=1) for key in ("gate_up", "down")
        ]
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        self.first = _program(2 * INNER)
        self.second = _program(HIDDEN)

    def route(self, x, positions):
        weights, ids = self.router(ttnn.reshape(x, (160, HIDDEN)))
        ids = ttnn.unsqueeze_to_4D(ttnn.typecast(ids, ttnn.uint32))
        weights = ttnn.unsqueeze_to_4D(ttnn.to_layout(weights, ttnn.TILE_LAYOUT))
        dense = ttnn.scatter(self.zeros, -1, ids, weights)
        # Invalid offsets are UINT32_MAX. A padded token must not activate experts.
        live = ttnn.to_layout(ttnn.typecast(ttnn.lt(positions, 1 << 30), ttnn.bfloat16), ttnn.TILE_LAYOUT)
        return ttnn.multiply(dense, ttnn.reshape(live, (1, 1, 160, 1)))

    def _routed(self, x, scores):
        # Bound scratch to 640 tokens. No per-expert token cap, even with skew.
        tokens = GROUPS * 32
        x = ttnn.reshape(x, (1, GROUPS, 32, HIDDEN))
        scores = ttnn.reshape(scores, (1, GROUPS, 32, LOCAL))
        mask = ttnn.to_layout(ttnn.sum(scores, dim=2, keepdim=True), ttnn.ROW_MAJOR_LAYOUT)
        kw = dict(
            nnz=None, dtype=ttnn.bfloat16, compute_kernel_config=self.compute, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        gu = ttnn.sparse_matmul(
            x,
            self.gate_up,
            sparsity=mask,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            program_config=self.first,
            **kw,
        )
        gu = ttnn.reshape(gu, (GROUPS, LOCAL, 32, 2 * INNER))
        h = ttnn.clamped_silu_glu(gu[..., :INNER], gu[..., INNER:], 10.0)
        weighted = ttnn.multiply(h, ttnn.permute(scores, (1, 3, 2, 0)))
        down = ttnn.sparse_matmul(
            weighted,
            self.down,
            sparsity=ttnn.reshape(mask, (1, 1, GROUPS, LOCAL)),
            is_input_a_sparse=True,
            is_input_b_sparse=False,
            program_config=self.second,
            **kw,
        )
        return ttnn.reshape(ttnn.sum(down, dim=1, keepdim=True), (1, 1, tokens, HIDDEN))

    def __call__(self, x, positions):
        x = self.norm(ttnn.typecast(x, ttnn.bfloat16))
        scores = self.route(x, positions)
        return self.combine(x, scores)

    def combine(self, x, scores):
        gathered = _gather(x)
        own = ttnn.matmul(_gather(scores), self.select, compute_kernel_config=self.compute)
        batch = GROUPS * 32
        parts = [
            self._routed(gathered[:, :, i : i + batch, :], own[:, :, i : i + batch, :]) for i in range(0, 5120, batch)
        ]
        routed = ttnn.concat(parts, dim=2)
        for axis in (0, 1):
            routed = ttnn.reduce_scatter(routed, dim=2, cluster_axis=axis, num_links=2, topology=ttnn.Topology.Ring)
        w1, w2, w3 = self.shared

        def mm(t, w):
            return ttnn.matmul(t, w, compute_kernel_config=self.compute)

        shared = mm(ttnn.clamped_silu_glu(mm(x, w1), mm(x, w3), 10.0), w2)
        return ttnn.add(routed, shared)
