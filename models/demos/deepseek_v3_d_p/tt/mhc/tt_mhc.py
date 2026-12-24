# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Manifold-Constrained Hyper-Connections (mHC) on device:

    X' = H_res @ X + H_post.T @ F(H_pre @ X)

Mirrors the pure-torch ground truth in ../../reference/mhc/mhc_reference.py class for class
(MHCWrap -> TtMHCWrap, MHCHead -> TtMHCHead, mhc_expand -> mhc_expand) so the PCC tests can
compare method against method.

The implementation splits along the design boundary:
  - Parametrization (X -> the H matrices, including the Sinkhorn projection of H_res onto the
    doubly-stochastic manifold) is the fused kernel
    ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn, fed by `project`.
  - Computation (apply the H matrices around the sublayer F) uses fused FP32 mixing for V4.1 carried pre.

Tensor convention: the n residual streams are packed along the last dim, x [1, 1, T, n*C] with
stream i at columns [i*C, (i+1)*C) and the T = B*S tokens down the tile rows. Both tiled dims
are then tile-aligned, which is the point: giving n a dim of its own pads it 4 -> 32, so every
stage tensor costs 8x its logical size (587 MB against 73.4 MB at T=640, C=7168, fp32) and the
single stream handed to F pads 1 -> 32 for 32x. These stages are bandwidth-bound, so that
padding is the cost. In the generic forward, F is a callable [1,1,T,C] -> [1,1,T,C] with
its own pre-norm. Flash supplies already normalized rows to each sublayer via post_norm
or engram_norm, with separate normalization only at stage entry.
"""

from __future__ import annotations

from collections.abc import Callable
from math import gcd

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl

W = 32  # one tile wide; the packed Sinkhorn state requires n*n <= W


def _compute_kernel_config(fidelity=ttnn.MathFidelity.HiFi4):
    """mHC projection fidelity; the Sinkhorn kernel configures its own math."""
    kwargs = dict(
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    return (
        ttnn.types.BlackholeComputeKernelConfig(**kwargs)
        if is_blackhole()
        else ttnn.types.WormholeComputeKernelConfig(**kwargs)
    )


def _selection_row_col(n):
    """Row-sum (RB) and col-sum (CB) broadcast matrices for the matmul-form Sinkhorn.

    Sinkhorn alternates row and column normalisations of a tiny n x n matrix per token --
    awkward on tile hardware. Flattening each token's matrix to a row of length n*n (entry
    (i,j) at column i*n+j) and packing the T tokens as M[T, W] turns

        row-sum broadcast == M @ RB        col-sum broadcast == M @ CB

    so every normalisation becomes `M / (M @ K)`: a same-shape elementwise divide, with no
    sub-tile broadcast or reduction. The pad columns [n*n, W) carry an identity block so their
    divisor is never zero (the softmax step has no eps in its denominator).
    """
    RB = torch.zeros(W, W, dtype=torch.float32)
    CB = torch.zeros(W, W, dtype=torch.float32)
    for p in range(n * n):
        pi, pj = divmod(p, n)
        for q in range(n * n):
            qi, qj = divmod(q, n)
            if qi == pi:
                RB[q, p] = 1.0  # q shares p's row -> contributes to p's row sum
            if qj == pj:
                CB[q, p] = 1.0  # q shares p's column -> contributes to p's column sum
    for p in range(n * n, W):
        RB[p, p] = 1.0
        CB[p, p] = 1.0
    return RB, CB


def build_consts(cfg, scale, base) -> torch.Tensor:
    """Bake a, b and the Sinkhorn selection matrices into the kernel's constant tensor.

    -> [8, 32, 32] fp32. The kernel is pure tile ops, so the host owns this layout; tile order
    is the host <-> kernel contract:
        0 SEL_pre   1 SEL_post   2 SEL_comb   3 base_pre   4 base_post   5 base_comb   6 RB   7 CB

    SEL_* extract and left-align each group out of the mix_hc-wide mixes and fold in the scalar
    a, so `mixes @ SEL_g` yields `a_g * raw_g` left-aligned. RB/CB are the Sinkhorn row/col-sum
    matrices (see _selection_row_col).
    """
    n = cfg.n
    a_pre, a_post, a_res = (float(scale[0]), float(scale[1]), float(scale[2]))
    base = base.float()

    sel_pre = torch.zeros(W, W)
    sel_post = torch.zeros(W, W)
    sel_comb = torch.zeros(W, W)
    for p in range(n):
        sel_pre[p, p] = a_pre
        sel_post[n + p, p] = a_post
    for p in range(n * n):
        sel_comb[2 * n + p, p] = a_res

    # per-column bias replicated down every token row (the kernel's add is tile + tile)
    base_pre = torch.zeros(W, W)
    base_post = torch.zeros(W, W)
    base_comb = torch.zeros(W, W)
    base_pre[:, :n] = base[0:n]
    base_post[:, :n] = base[n : 2 * n]
    base_comb[:, : n * n] = base[2 * n :]

    RB, CB = _selection_row_col(n)
    return torch.stack([sel_pre, sel_post, sel_comb, base_pre, base_post, base_comb, RB, CB], dim=0)


def _upload(device, t, shape, dtype):
    return ttnn.from_torch(t.contiguous().reshape(shape), layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype)


def _streams(x, n):
    """The n per-stream slices of a packed [1,1,T,n*C] tensor."""
    T, C = x.shape[-2], x.shape[-1] // n
    return [ttnn.slice(x, [0, 0, 0, i * C], [1, 1, T, (i + 1) * C]) for i in range(n)]


def _cols(t, k):
    """The k single-column slices of [1,1,T,k], each broadcastable across a stream's C."""
    T = t.shape[-2]
    return [ttnn.slice(t, [0, 0, 0, j], [1, 1, T, j + 1]) for j in range(k)]


def _mix(streams, coeffs):
    """sum_i coeffs[i] * streams[i], with each [1,1,T,1] coefficient broadcast down its stream.

    addcmul rather than mac: mac lowers to a separate multiply and add, so it moves the
    accumulator through DRAM twice per term and measures 1.63x slower here.
    """
    y = ttnn.multiply(coeffs[0], streams[0])
    for s, c in zip(streams[1:], coeffs[1:]):
        y = ttnn.addcmul(y, s, c)
    return y


def mhc_collapse(x: ttnn.Tensor, pre: ttnn.Tensor, n: int) -> ttnn.Tensor:
    """Collapse the four Flash streams using the preceding sublayer's coefficients."""
    if n != 4 or tuple(pre.shape) != (1, 1, x.shape[-2], n):
        raise ValueError(f"Expected one pre coefficient per token and stream for four streams, got {pre.shape}")
    return ttnn.experimental.deepseek_prefill.mhc_pre_mix(x, pre)


def _project(x, fn_T, norm_eps, ckc, tp_sum=None, tp_factor=1):
    """[1,1,T,n*C] -> [1,1,T,K] = RMSNorm(x) @ fn_T.

    RMSNorm carries no learned weight, so its rsqrt commutes with the linear and is applied
    after it -- one [T,1] broadcast instead of a full [T,n*C] scale.

    ``tp_sum`` is required once the streams are TP-sharded: the matmul is then a partial inner
    product and the squares a partial sum, both over this chip's slice of n*C. Every TP chip needs
    the same result -- each scales its own slice of every stream by the same scalar -- which is why
    the reduction has to end replicated rather than scattered.
    """
    mixes_un = ttnn.matmul(x, fn_T, compute_kernel_config=ckc)
    ss = ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True)
    width = x.shape[-1] * tp_factor
    if tp_sum is not None:
        mixes_un, ss = tp_sum(mixes_un), tp_sum(ss)
    ms = ttnn.multiply(ss, 1.0 / width)
    return ttnn.multiply(mixes_un, ttnn.rsqrt(ttnn.add(ms, norm_eps)))


def mhc_expand(h, n: int):
    """Embedding [1,1,T,C] -> n identical residual streams [1,1,T,n*C]."""
    return ttnn.repeat(h, [1, 1, 1, n])


class TtMHCWrap(LightweightModule):
    """One mHC-wrapped sublayer. DeepSeek-V4 has two per transformer block -- one around
    attention, one around the MoE FFN -- each with independent parameters.

    Parameters (constant at inference), uploaded once:
        fn:    [mix_hc, n*dim]  fused projection P
        base:  [mix_hc]         bias b
        scale: [3]              scalars a = (a_pre, a_post, a_res)
    The H matrices are not stored: they are recomputed from X every forward pass.
    """

    def __init__(
        self,
        device,
        cfg,
        fn: torch.Tensor,
        base: torch.Tensor,
        scale: torch.Tensor,
        dtype=ttnn.float32,
        tp_axis: int | None = None,
        num_links: int | None = None,
        topology=ttnn.Topology.Linear,
        projection_fidelity=ttnn.MathFidelity.HiFi4,
    ):
        # the fused parametrization op is fp32-only; reject here rather than fail deep in hc_pre
        assert dtype == ttnn.float32, f"TtMHCWrap is fp32-only (fused op requires FLOAT32), got {dtype}"
        self.device = device
        self.cfg = cfg
        self.n = cfg.n
        self.iters = int(cfg.sinkhorn_iters)
        self.eps = float(cfg.eps)
        self.norm_eps = float(cfg.norm_eps)
        self.ckc = _compute_kernel_config(projection_fidelity)
        # tp_axis is None on a single device, where nothing is sharded and no reduction is needed.
        # fn_T is sharded along mesh axis 1 below, so that is the only TP axis supported.
        assert tp_axis in (None, 1), f"tp_axis must be None or 1 (fn_T is sharded along mesh axis 1), got {tp_axis}"
        self.tp_axis = tp_axis
        self.num_links = num_links if num_links is not None else (2 if is_blackhole() else 1)
        self.topology = topology
        self.tp_factor = device.shape[tp_axis] if tp_axis is not None else 1
        self.tt_ccl = get_tt_ccl(device) if self.tp_factor > 1 else None
        # transposed so mixes = xnorm @ fn_T, matching the reference F.linear(xf, fn).
        # Sharded in the 3D (stream, hidden, out) form so fn's rows land in the order x is split
        # across chips: each chip's own hidden slice of every stream, not one whole stream.
        if self.tp_factor > 1:
            assert cfg.dim % self.tp_factor == 0, (
                f"the mHC projection splits hidden {cfg.dim} across the TP axis, which the factor "
                f"{self.tp_factor} does not divide"
            )
            assert fn.shape[1] == self.n * cfg.dim, f"fn is {tuple(fn.shape)}, expected [*, {self.n * cfg.dim}]"
            mix_hc, local = fn.shape[0], cfg.dim // self.tp_factor
            self.fn_T = ttnn.from_torch(
                fn.t().contiguous().reshape(1, self.n, cfg.dim, mix_hc),
                layout=ttnn.TILE_LAYOUT,
                device=device,
                dtype=dtype,
                mesh_mapper=ttnn.ShardTensor2dMesh(device, mesh_shape=tuple(device.shape), dims=(None, 2)),
            )
            self.fn_T = ttnn.reshape(self.fn_T, [1, 1, self.n * local, mix_hc])
        else:
            self.fn_T = _upload(device, fn.t(), (1, 1, fn.shape[1], fn.shape[0]), dtype)
        self.consts = _upload(device, build_consts(cfg, scale, base), (8, W, W), dtype)

    def _tp_sum(self, t):
        """Sum ``t`` across the TP axis, leaving the result on every chip."""
        return ttnn.experimental.all_reduce_async(
            t,
            cluster_axis=self.tp_axis,
            mesh_device=self.device,
            barrier_semaphores=self.tt_ccl.barrier_semaphore_handles[self.tp_axis],
            rs_global_semaphores=self.tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=self.tp_axis),
            ag_global_semaphores=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.tp_axis),
            num_links=self.num_links,
            math_op=ttnn.ReduceType.Sum,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.topology,
        )

    def project(self, x):
        """[1,1,T,n*C] -> mixes [1,1,T,mix_hc], the fused kernel's input."""
        tp_sum = self._tp_sum if self.tp_factor > 1 else None
        return _project(x, self.fn_T, self.norm_eps, self.ckc, tp_sum, self.tp_factor)

    def hc_mixes(self, x: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """V4.1 prefill projection and coefficients for packed, tile-aligned streams."""
        tokens, width = x.shape[-2], x.shape[-1]
        padded = x.padded_shape[-2]
        rows, k_tiles = padded // W, width // W
        # One column of output tiles. Multicast blocks of up to 16 tiles of weights down
        # the active grid column, with one output tile per block even for long chunks.
        height = x.device().compute_with_storage_grid_size().y
        per_core = (rows + height - 1) // height
        program = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(1, (rows + per_core - 1) // per_core),
            in0_block_w=gcd(k_tiles, 16),
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=per_core,
            per_core_N=1,
            transpose_mcast=False,
            fused_activation=None,
            fuse_batch=True,
        )
        raw = ttnn.matmul(x, self.fn_T, dtype=ttnn.float32, compute_kernel_config=self.ckc, program_config=program)

        # Split each row of tiles into independent groups of at most 32 tiles so
        # x^2 stays in L1. A group spans exactly one tile row, preserving tile order.
        groups = k_tiles // gcd(k_tiles, 32)
        shape = [rows, groups, W, width // groups]
        full = ttnn.reshape(x, x.padded_shape, x.padded_shape)
        grouped = ttnn.experimental.view(full, shape)
        parts = ttnn.rms_norm_pre_all_gather(
            grouped, compute_kernel_config=self.ckc, dtype=ttnn.float32, use_2d_core_grid=False
        )
        sums = ttnn.sum(parts, dim=1, keepdim=True, compute_kernel_config=self.ckc)
        # Only column zero holds the sum of squares. Exclude padding before broadcasting.
        ss = ttnn.reshape(sums, ttnn.Shape([1, 1, tokens, 1]), ttnn.Shape([1, 1, padded, W]))
        if self.tp_factor > 1:
            raw, ss = self._tp_sum(raw), self._tp_sum(ss)
        # Compute rsqrt(mean(x^2) + eps) on the broadcast operand in the final multiply.
        inv_rms = [
            ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, 1.0 / (width * self.tp_factor)),
            ttnn.UnaryWithParam(ttnn.UnaryOpType.ADD_UNARY_SFPU, self.norm_eps),
            ttnn.UnaryWithParam(ttnn.UnaryOpType.RSQRT),
        ]
        mixes = ttnn.multiply(raw, ss, input_tensor_b_activations=inv_rms)
        return self.split_sinkhorn(mixes)

    def post_norm(self, streams, h, coefficients, norm_weight):
        """Finish the preceding Flash sublayer and prepare this wrapper's inputs.

        The preceding (pre, post, comb) updates the four BF16 or FP32 streams with BF16 h
        and collapses them with pre. Return those updated streams, the normalized
        BF16 collapse and this wrapper's projected logits for split_sinkhorn.
        """
        if self.tp_factor != 1 or self.n != 4:
            raise ValueError("Flash post_norm requires four full local streams")
        pre, post, comb = coefficients
        return ttnn.experimental.deepseek_prefill.mhc_post_norm(
            streams, h, post, comb, pre, self.fn_T, norm_weight, self.norm_eps
        )

    def engram_norm(self, streams, projected, gates, pre, norm_weight):
        """Add each gate times the shared value, then consume the incoming pre.

        The first four groups of projected are keys. Only the last group is
        added. As with post_norm, this wrapper supplies the next projection.
        """
        if self.tp_factor != 1 or self.n != 4:
            raise ValueError("Flash engram_norm requires four full local streams")
        return ttnn.experimental.deepseek_prefill.mhc_post_norm(
            streams, projected, gates, None, pre, self.fn_T, norm_weight, self.norm_eps
        )

    def split_sinkhorn(self, mixes):
        """Apply this wrapper's learned constants to projected logits and return pre, post, comb."""
        T = mixes.shape[-2]
        pre, post, comb = ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn(
            mixes, self.consts, self.n, self.iters, self.eps
        )
        # the kernel emits rank 2, [T,k]; prepending unit dims is a view, not data movement
        r4 = lambda t: ttnn.reshape(t, [1, 1, T, t.shape[-1]])
        return r4(pre), r4(post), r4(comb)

    def hc_pre(self, x):
        """[1,1,T,n*C] -> (y [1,1,T,C], post [1,1,T,n], comb [1,1,T,n*n]).

        y = sum_i pre_i * x_i is the single stream handed to F. The reduction uses the raw
        stream values; only the projection input is normalised.
        """
        pre, post, comb = self.split_sinkhorn(self.project(x))
        return _mix(_streams(x, self.n), _cols(pre, self.n)), post, comb

    def forward_with_pre(
        self, x: ttnn.Tensor, pre: ttnn.Tensor, sublayer: Callable[[ttnn.Tensor], ttnn.Tensor]
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """DeepSeek V4.1 uses the preceding sublayer's pre [1,1,T,n] for this collapse.

        Return the updated packed streams and the pre coefficients for the next
        sublayer (attention to FFN, FFN to the next layer). All tensors are fp32.
        """
        collapsed = mhc_collapse(x, pre, self.n)
        next_pre, post, comb = self.hc_mixes(x)
        h = sublayer(collapsed)
        return ttnn.experimental.deepseek_prefill.mhc_post_mix(x, h, post, comb), next_pre

    def hc_post(self, x, residual, post, comb):
        """x: F's output [1,1,T,C]; residual: [1,1,T,n*C] -> [1,1,T,n*C].

        Per output stream j:  new_j = post_j * x + sum_i comb[i,j] * residual_i,
        i.e. the residual mixing applies comb^T (still doubly-stochastic).
        """
        n = self.n
        res, cmb = _streams(residual, n), _cols(comb, n * n)
        out = [ttnn.multiply(p, x) for p in _cols(post, n)]
        for i in range(n):
            for j in range(n):
                out[j] = ttnn.addcmul(out[j], res[i], cmb[i * n + j])
        return ttnn.concat(out, dim=-1)

    def forward(self, x, sublayer, sublayer_dtype=None):
        """x: [1,1,T,n*C]; sublayer: [1,1,T,C] -> [1,1,T,C]. Returns [1,1,T,n*C].

        The mHC arithmetic needs fp32 and the sublayer has its own dtype: ``sublayer_dtype`` casts
        the collapsed hidden to it going in, and back to ``x``'s dtype coming out.
        """
        residual = x
        h, post, comb = self.hc_pre(x)
        if sublayer_dtype is None:
            h = sublayer(h)
        else:
            cast = ttnn.typecast(h, sublayer_dtype)
            ttnn.deallocate(h)
            out = sublayer(cast)
            h = ttnn.typecast(out, x.dtype)
            ttnn.deallocate(out)
            ttnn.deallocate(cast)
        return self.hc_post(h, residual, post, comb)


class TtMHCHead(LightweightModule):
    """Collapse the n streams back to 1 at the model output.

    Parameters: fn [n, n*dim], base [n], scale [1]. Pre-only -- there is no H_res here, so no
    Sinkhorn and no fused kernel: this runs once per model, not once per layer.
    """

    def __init__(
        self,
        device,
        cfg,
        fn: torch.Tensor,
        base: torch.Tensor,
        scale: torch.Tensor,
        dtype=ttnn.float32,
        tp_axis: int | None = None,
        num_links: int | None = None,
        topology=ttnn.Topology.Linear,
    ):
        self.device = device
        self.cfg = cfg
        self.n = cfg.n
        self.eps = float(cfg.eps)
        self.norm_eps = float(cfg.norm_eps)
        self.ckc = _compute_kernel_config()
        self.a = float(scale[0])
        # Same TP contract as TtMHCWrap: fn_T is sharded along mesh axis 1 in the order x is split.
        assert tp_axis in (None, 1), f"tp_axis must be None or 1 (fn_T is sharded along mesh axis 1), got {tp_axis}"
        self.tp_axis = tp_axis
        self.num_links = num_links if num_links is not None else (2 if is_blackhole() else 1)
        self.topology = topology
        self.tp_factor = device.shape[tp_axis] if tp_axis is not None else 1
        self.tt_ccl = get_tt_ccl(device) if self.tp_factor > 1 else None
        if self.tp_factor > 1:
            assert cfg.dim % self.tp_factor == 0, (
                f"the mHC head splits hidden {cfg.dim} across the TP axis, which the factor "
                f"{self.tp_factor} does not divide"
            )
            assert fn.shape[1] == self.n * cfg.dim, f"fn is {tuple(fn.shape)}, expected [*, {self.n * cfg.dim}]"
            local = cfg.dim // self.tp_factor
            self.fn_T = ttnn.from_torch(
                fn.t().contiguous().reshape(1, self.n, cfg.dim, fn.shape[0]),
                layout=ttnn.TILE_LAYOUT,
                device=device,
                dtype=dtype,
                mesh_mapper=ttnn.ShardTensor2dMesh(device, mesh_shape=tuple(device.shape), dims=(None, 2)),
            )
            self.fn_T = ttnn.reshape(self.fn_T, [1, 1, self.n * local, fn.shape[0]])
        else:
            self.fn_T = _upload(device, fn.t(), (1, 1, fn.shape[1], fn.shape[0]), dtype)
        self.base = _upload(device, base, (1, 1, 1, cfg.n), dtype)

    def _tp_sum(self, t):
        """Sum ``t`` across the TP axis, leaving the result on every chip."""
        return ttnn.experimental.all_reduce_async(
            t,
            cluster_axis=self.tp_axis,
            mesh_device=self.device,
            barrier_semaphores=self.tt_ccl.barrier_semaphore_handles[self.tp_axis],
            rs_global_semaphores=self.tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=self.tp_axis),
            ag_global_semaphores=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.tp_axis),
            num_links=self.num_links,
            math_op=ttnn.ReduceType.Sum,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.topology,
        )

    def forward(self, x):
        """[1,1,T,n*C] -> [1,1,T,C]."""
        tp_sum = self._tp_sum if self.tp_factor > 1 else None
        mixes = _project(x, self.fn_T, self.norm_eps, self.ckc, tp_sum, self.tp_factor)
        pre = ttnn.add(ttnn.sigmoid(ttnn.add(ttnn.mul(mixes, self.a), self.base)), self.eps)
        return _mix(_streams(x, self.n), _cols(pre, self.n))
