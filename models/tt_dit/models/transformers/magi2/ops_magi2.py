# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 operations that ttnn does not provide as one op, built from existing ttnn ops (stage 1b: correct, not
fast). CPU references: `reference_magi2.py`.

- `mhc_sinkhorn`: MAGI's mHC Sinkhorn-Knopp (exp(h - max), column then row normalisation, eps 1e-12). DeepSeek's
  fused `mhc_split_sinkhorn` starts from a row softmax and normalises row-then-column with eps 1e-6, so it is not
  used. 4x4 per token, kept flat as [T, 16] (padded to one tile wide); each normalisation is a matmul with a 0/1
  matrix that sums a column (or row) and broadcasts it back.
- `ring_attention_with_sink`: attention sinks for non-causal ring attention. `ring_joint_scaled_dot_product_attention`
  applies the sink once, at the final normalization, whatever the mask; its validation allowed it only for causal
  attention, and this branch lifts that check (ring_joint_sdpa_device_operation.cpp). The op's third output is not
  a log-sum-exp (it is a [max; sum] scratch buffer twice the sequence long), so correcting afterwards with
  sigmoid(lse - sink) is not possible.
- `swiglu7`: the GPT-OSS clamped SwiGLU on separate gate / up tensors.
- `MultiHeadMoEDense`: the preview's multi-head MoE (12 heads x 256 experts, top-6, 256 -> 1280 -> 256). Router
  logits as an fp32 multiply-accumulate on the vector unit (ttnn.matmul's ~2^-12 rounding changes the top-6 against
  the model's fp32 router), dense routing weights, then every expert on
  every token in chunks of `experts_per_chunk`: one gate and one up matmul over the chunk's concatenated weights,
  swiglu7, the routing weight broadcast over each expert's 1280 columns, and one down matmul that sums the chunk's
  experts. About 40x the FLOPs of routed dispatch; the routed path (gpt-oss `RoutedPrefillExperts`) is a stage 4
  optimization.
- `RefinerWindowLayout` / `refiner_window_attention`: the refiner's 3D block-window attention on
  `sparse_ring_sdpa`. Each 8x4x4 window (<= 128 tokens) takes two 64-token blocks, the tail (text) its own blocks;
  a static block mask built on host, `block_counts` for ragged windows, KV heads repeated for GQA.
"""

from __future__ import annotations

import math
import os

import torch

import ttnn

from .reference_magi2 import RefinerWindowGeometry

TILE = 32
SPARSE_BLOCK = 64


def _hifi4(device) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )


def _replicated(x: torch.Tensor, device, dtype, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )


# ---------------------------------------------------------------- mHC Sinkhorn


class MHCSinkhorn:
    """h_res = Sinkhorn(alpha * matmul_scale * x + bias) for x [..., T, n*n] fp32 (the res slice of the mHC
    projection, flattened row-major), output [..., T, n*n] fp32."""

    def __init__(self, device, alpha: float, bias: torch.Tensor, matmul_scale: float, n: int = 4, num_iters: int = 20,
                 eps: float = 1e-12):  # fmt: skip
        assert n * n <= TILE
        self.device, self.n, self.num_iters, self.eps = device, n, num_iters, eps
        self.scale = float(alpha) * matmul_scale
        nn_ = n * n
        bias_row = torch.zeros(1, 1, 1, TILE)
        bias_row[..., :nn_] = bias.float().reshape(-1)
        self.bias = _replicated(bias_row, device, ttnn.float32)
        idx = torch.arange(nn_)
        # Pad entries map to themselves, so their (meaningless) values stay finite through the divisions.
        col, row = torch.eye(TILE), torch.eye(TILE)
        col[:nn_, :nn_] = (idx[:, None] % n == idx[None, :] % n).float()  # sum over rows i of column j
        row[:nn_, :nn_] = (idx[:, None] // n == idx[None, :] // n).float()  # sum over columns j of row i
        self.col_sum = _replicated(col.view(1, 1, TILE, TILE), device, ttnn.float32)
        self.row_sum = _replicated(row.view(1, 1, TILE, TILE), device, ttnn.float32)
        self.compute = _hifi4(device)

    def _normalize(self, m: ttnn.Tensor, sums: ttnn.Tensor) -> ttnn.Tensor:
        s = ttnn.matmul(m, sums, dtype=ttnn.float32, compute_kernel_config=self.compute)
        return ttnn.divide(m, ttnn.add(s, self.eps))

    def __call__(self, x: ttnn.Tensor, fused: bool = False) -> ttnn.Tensor:
        """fused: the 2 * num_iters normalisations as one generic_op (mhc_mix.mhc_sinkhorn_steps, the same tile
        sequence) instead of 3 ttnn ops each."""
        nn_ = self.n * self.n
        shape = list(x.shape)
        if shape[-1] != TILE:
            x = ttnn.pad(x, [(0, 0)] * (len(shape) - 1) + [(0, TILE - shape[-1])], 0.0)
        h = ttnn.add(ttnn.multiply(x, self.scale), self.bias)
        m = ttnn.exp(ttnn.subtract(h, ttnn.max(h, dim=-1, keepdim=True)))
        if fused:
            from .mhc_mix import mhc_sinkhorn_steps

            m = mhc_sinkhorn_steps(m, self.col_sum, self.row_sum, self.num_iters, self.eps)
        else:
            for _ in range(self.num_iters):
                m = self._normalize(m, self.col_sum)
                m = self._normalize(m, self.row_sum)
        return ttnn.slice(m, [0] * len(shape), shape[:-1] + [nn_])

    def from_affine(self, h: ttnn.Tensor) -> ttnn.Tensor:
        """`__call__(x, fused=True)` from its logits h = pad(x) * scale + bias ([..., T, 32] fp32, made by
        mhc_stats.mhc_coef(res=True)): the same ops after the affine."""
        nn_ = self.n * self.n
        shape = list(h.shape)
        from .mhc_mix import mhc_sinkhorn_steps

        m = ttnn.exp(ttnn.subtract(h, ttnn.max(h, dim=-1, keepdim=True)))
        m = mhc_sinkhorn_steps(m, self.col_sum, self.row_sum, self.num_iters, self.eps)
        return ttnn.slice(m, [0] * len(shape), shape[:-1] + [nn_])

    def call_bf16(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """bf16(`__call__(x, fused=True)`) with a36 "hsk": pad, affine, then from_affine_bf16 (no subtract, exp,
        slice, typecast ops)."""
        shape = list(x.shape)
        if shape[-1] != TILE:
            x = ttnn.pad(x, [(0, 0)] * (len(shape) - 1) + [(0, TILE - shape[-1])], 0.0)
        return self.from_affine_bf16(ttnn.add(ttnn.multiply(x, self.scale), self.bias))

    def from_affine_bf16(self, h: ttnn.Tensor) -> ttnn.Tensor:
        """bf16(`from_affine(h)`) in two ops (a36 "hsk"): the row max, then subtract, exp, the steps, the column
        slice and the bf16 rounding in the Sinkhorn kernel."""
        from .mhc_mix import mhc_sinkhorn_steps

        mx = ttnn.max(h, dim=-1, keepdim=True)
        return mhc_sinkhorn_steps(h, self.col_sum, self.row_sum, self.num_iters, self.eps, mx=mx, nn=self.n * self.n)


# ---------------------------------------------------------------- attention sink


def sink_tensor(sink: torch.Tensor, scale: float, mesh_device, tp_axis: int | None) -> ttnn.Tensor:
    """Per-head sink logits [H] -> the op's sink [1, H, 1, 1] bf16, heads sharded on `tp_axis`. The kernel multiplies
    the sink by the softmax scale with the QK logits, so it takes sink / scale (as gpt-oss)."""
    dims = [None, None]
    if tp_axis is not None:
        dims[tp_axis] = 1
    return ttnn.from_torch(
        (sink.float() / scale).view(1, -1, 1, 1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
    )


def ring_attention_with_sink(
    q: ttnn.Tensor,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    sink: ttnn.Tensor | None,
    *,
    ccl_manager,
    sp_axis: int,
    logical_n: int,
    scale: float,
    program_config: ttnn.SDPAProgramConfig,
    compute_kernel_config: ttnn.DeviceComputeKernelConfig,
    ccl_core_grid_offset: tuple[int, int],
) -> ttnn.Tensor:
    """Non-causal ring attention over the sequence-parallel axis, no joint tokens, with a per-head sink from
    `sink_tensor` (None: no sink). q / k / v [B, H, N/sp, D]. Needs fp32_dest_acc_en=False (streaming compute)."""
    mesh_device = q.device()
    out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
        q,
        k,
        v,
        None,
        None,
        None,
        persistent_output_buffer_k=ccl_manager.get_ag_ping_pong_buffer(k.shape, 2, sp_axis, dtype=k.dtype),
        persistent_output_buffer_v=ccl_manager.get_ag_ping_pong_buffer(v.shape, 2, sp_axis, dtype=v.dtype),
        joint_strategy="rear",
        logical_n=logical_n,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        dim=2,
        multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
        num_links=ccl_manager.num_links,
        cluster_axis=sp_axis,
        mesh_device=mesh_device,
        topology=ccl_manager.topology,
        subdevice_id=ccl_manager.ccl_sub_device_id,
        ccl_core_grid_offset=ccl_core_grid_offset,
        scale=scale,
        attention_sink=sink,
    )
    return out


# ---------------------------------------------------------------- block-sparse preview attention (a49, LP)


class SparsePreviewAttention:
    """a49 (low precision only): the preview's full attention as Sol-Attn style block-sparse ring attention on
    `sparse_ring_sdpa`, mask made on device per call. 64-token blocks, each device's rows padded to a multiple of 64
    (padding rows marked by `block_counts`). Pooled (mean) q / k / v per block; proxy score of (Q block, K block) =
    pooled q . pooled k * scale; a Q block keeps the K blocks whose proxy is within `tau` of its best (always its own
    block); with `pooled` the other blocks enter the softmax as one pooled entry each (Sol-Attn), else they are
    dropped. The attention sink is not applied (the op has none): lossy, measured against the dense path.
    Settings "tau:6/pooled:1/kc:512/grid:11x10" (MAGI2_LP_SPARSE; any omitted key takes this default)."""

    def __init__(self, spec: str, mesh_device, sp_axis: int, tp_axis: int):
        kv = dict(item.split(":", 1) for item in spec.split("/") if ":" in item)
        self.tau = float(kv.get("tau", "6"))
        self.pooled = kv.get("pooled", "1") == "1"
        self.k_chunk = int(kv.get("kc", "512"))
        self.grid = tuple(int(a) for a in kv.get("grid", "11x10").split("x"))
        self.mesh_device, self.sp_axis, self.tp_axis = mesh_device, sp_axis, tp_axis
        self.sp = tuple(mesh_device.shape)[sp_axis]
        self.reuse = int(kv.get("reuse", "1"))  # a mask made at one call serves this many calls of the same key
        self.kv8 = kv.get("kv", "bf16") == "bf8"  # K / V (and the pooled ones) in bfloat8_b, q bf16
        self.reuse_kv = kv.get("reusekv", "0") == "1"  # with reuse: the pooled K / V are reused with the mask
        self._geo: dict = {}
        self._masks: dict = {}  # key -> [mask, keep, calls since made]
        self.last_density = None

    def _geometry(self, rows: int, n: int, heads: int):
        key = (rows, n, heads)
        if key in self._geo:
            return self._geo[key]
        sp, B = self.sp, SPARSE_BLOCK
        nb = math.ceil(rows / B)
        r64 = nb * B
        nb_pad = TILE * math.ceil(nb / TILE)
        counts = torch.zeros(sp, nb_pad, dtype=torch.int32)
        avg = torch.zeros(sp, 1, nb_pad, r64)  # per device: pooled = avg @ x (mean over each block's real rows)
        for s in range(sp):
            real = (s * rows + torch.arange(rows)) < n
            for b in range(nb):
                c = int(real[b * B : min((b + 1) * B, rows)].sum())
                counts[s, b] = c
                if c:
                    avg[s, 0, b, b * B : b * B + c] = 1.0 / c
        dims = [None, None]
        dims[self.sp_axis] = 0
        dev = self.mesh_device
        geo = {
            "nb": nb, "r64": r64, "nb_pad": nb_pad, "counts_host": counts,
            "counts": _replicated(counts.view(1, 1, 1, sp * nb_pad), dev, ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            "avg": ttnn.from_torch(avg.expand(-1, heads, -1, -1).contiguous(), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   mesh_mapper=ttnn.ShardTensor2dMesh(dev, mesh_shape=tuple(dev.shape), dims=dims)),
            # proxy bias: 0 for real K blocks, -inf-ish for empty / padding blocks (all devices alike)
            "kbias": _replicated(torch.where(counts.view(1, 1, 1, -1) > 0, 0.0, -1.0e9).float(), dev, ttnn.float32),
            # kbias plus +1e9 on the own block (local Q block b of device s <-> global column s * nb_pad + b)
            "bias": ttnn.from_torch(
                (torch.stack([torch.nn.functional.pad(torch.eye(nb_pad), (s * nb_pad, (sp - 1 - s) * nb_pad))
                              for s in range(sp)]).view(sp, 1, nb_pad, sp * nb_pad) * 1.0e9
                 + torch.where(counts.view(1, 1, 1, -1) > 0, 0.0, -1.0e9)).expand(-1, heads, -1, -1).contiguous(),
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(dev, mesh_shape=tuple(dev.shape), dims=dims)),
        }  # fmt: skip
        self._geo[key] = geo
        return geo

    def __call__(self, q, k, v, *, ccl_manager, logical_n: int, scale: float, compute_kernel_config,
                 gather, key=None) -> ttnn.Tensor:  # fmt: skip
        """q / k / v [1, H, rows, D] (one sequence's rows on this device). `gather(x)`: all-gather over SP, dim 2.
        `key` (e.g. layer and sequence): with reuse > 1 the mask of that key is made again every `reuse` calls."""
        heads, rows, d = q.shape[1], q.shape[2], q.shape[3]
        geo = self._geometry(rows, logical_n, heads)
        r64 = geo["r64"]
        if r64 != rows:
            pad = [(0, 0), (0, 0), (0, r64 - rows), (0, 0)]
            q, k, v = (ttnn.pad(t, pad, 0.0) for t in (q, k, v))
        if self.kv8 and k.dtype != ttnn.bfloat8_b:
            k, v = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b)
        hifi = _hifi4(self.mesh_device)
        mm = lambda a, b, dt=ttnn.bfloat16: ttnn.matmul(a, b, dtype=dt, compute_kernel_config=hifi)  # noqa: E731
        cached = self._masks.get((key, rows)) if key is not None and self.reuse > 1 else None
        pv_all = None
        if cached is not None and cached[2] < self.reuse:
            mask, keep = cached[0], cached[1]
            cached[2] += 1
            if self.reuse_kv:  # pooled K / V of the call that made the mask, too
                pk_all, pv_all = cached[3], cached[4]
            else:
                pk_all = gather(mm(geo["avg"], k, k.dtype)) if self.pooled else None
        else:
            pq, pk = mm(geo["avg"], q), mm(geo["avg"], k, k.dtype)  # [1, H, nb_pad, D]; pooled K / V in K's dtype
            pk_all = gather(pk)  # [1, H, sp * nb_pad, D]
            # unscaled scores; bias: -1e9 on empty / padding blocks, +1e9 on the own block (always kept, not the max
            # of real rows: the max is taken before the bias)
            s = ttnn.matmul(pq, pk_all, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=hifi)
            thr = ttnn.subtract(ttnn.max(ttnn.add(s, geo["kbias"]), dim=-1, keepdim=True), self.tau / scale)
            keep = ttnn.ge(ttnn.add(s, geo["bias"]), thr)
            mask = ttnn.to_layout(ttnn.typecast(keep, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
            if self.pooled:
                pv_all = gather(mm(geo["avg"], v, v.dtype))
            if key is not None and self.reuse > 1:
                self._masks[(key, rows)] = [mask, keep, 1, pk_all, pv_all]
        kw = {}
        if self.pooled:
            if pv_all is None:
                pv_all = gather(mm(geo["avg"], v, v.dtype))
            kw = {"pooled_k": pk_all, "pooled_v": pv_all}
        ag_k = ccl_manager.get_ag_ping_pong_buffer(k.shape, 2, self.sp_axis, dtype=k.dtype)
        ag_v = ccl_manager.get_ag_ping_pong_buffer(v.shape, 2, self.sp_axis, dtype=v.dtype)
        grid = self.mesh_device.compute_with_storage_grid_size()
        prog = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(*self.grid),
                                      q_chunk_size=SPARSE_BLOCK, k_chunk_size=self.k_chunk, exp_approx_mode=False)  # fmt: skip
        out = ttnn.transformer.sparse_ring_sdpa(
            q, k, v, mask, persistent_output_buffer_k=ag_k, persistent_output_buffer_v=ag_v,
            logical_n=self.sp * r64, program_config=prog, compute_kernel_config=compute_kernel_config, dim=2,
            multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(self.sp_axis),
            num_links=ccl_manager.num_links, cluster_axis=self.sp_axis, mesh_device=self.mesh_device,
            topology=ccl_manager.topology, subdevice_id=ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(grid.x - 1, 0), use_column_major_ccl=True, block_size=SPARSE_BLOCK,
            block_counts=geo["counts"], scale=scale, **kw)  # fmt: skip
        self._last_keep, self._last_geo = keep, geo
        if r64 != rows:
            out = ttnn.slice(out, [0, 0, 0, 0], [1, heads, rows, d])
        return out

    def density(self) -> float | None:
        """Kept fraction of the last call's mask (host sync; diagnostics)."""
        keep = getattr(self, "_last_keep", None)
        if keep is None:
            return None
        geo = self._last_geo
        t = ttnn.to_torch(ttnn.get_device_tensors(keep)[0]).float()[0]  # [H, nb_pad, sp * nb_pad], device 0
        real = geo["counts_host"].view(-1) > 0
        return float(t[:, : geo["nb"]][..., real].mean())


# ---------------------------------------------------------------- activation


def swiglu7(gate: ttnn.Tensor, up: ttnn.Tensor, alpha: float = 1.702, limit: float = 7.0) -> ttnn.Tensor:
    """clamp(gate, max=limit) * sigmoid(alpha * clamp(gate)) * (clamp(up, +-limit) + 1), in the inputs' dtype."""
    g = ttnn.clamp(gate, min=-3.0e38, max=limit)
    u = ttnn.clamp(up, min=-limit, max=limit)
    return ttnn.multiply(ttnn.multiply(g, ttnn.sigmoid(ttnn.multiply(g, alpha))), ttnn.add(u, 1.0))


# ---------------------------------------------------------------- multi-head MoE



class MultiHeadMoEDense:
    """MAGI-2 CoreMultiHeadMoE forward on one device (or one device's experts: pass `heads`).

    gate [H, E, d] fp32, expert_bias [H, E], w_gate / w_up [H*E, d, I], w_down [H*E, I, d]. Input [1, 1, S, H*d]
    bf16, output [1, 1, S, H*d] bf16. `experts_per_chunk` sets the dense chunk width (a multiple of 32)."""

    def __init__(self, device, gate, expert_bias, w_gate, w_up, w_down, *, top_k: int = 6, route_scale: float = 4.9,
                 experts_per_chunk: int = 32, weight_dtype=ttnn.bfloat16):  # fmt: skip
        self.device = device
        self.num_heads, self.num_experts, self.d = gate.shape
        self.inter = w_gate.shape[-1]
        self.top_k, self.route_scale, self.ec = top_k, route_scale, experts_per_chunk
        assert self.num_experts % self.ec == 0 and self.ec % TILE == 0
        h, e, d, inter, ec = self.num_heads, self.num_experts, self.d, self.inter, self.ec
        self.router_compute = _hifi4(device)
        self.expert_compute = _hifi4(device)  # HiFi2 left the bf16 bar under 5 % margin (RMSE/std 0.95 %)

        # Router logits as an fp32 multiply-accumulate on the vector unit, one head-dim column at a time. ttnn.matmul
        # rounds its fp32 result to ~2^-12 relative even for exact bf16 operands (mean logit error 2.5e-4, measured
        # with a plain bf16 x bf16 product, a bf16 hi + lo split, one-tile-K matmuls and 4-bit mantissa pieces alike),
        # which flipped the top-6 for 0.26 % of (token, head) against the model's fp32 router.
        g_t = gate.float().transpose(1, 2).unsqueeze(0)  # [1, H, d, E]
        self.gate_rows = [_replicated(g_t[:, :, j : j + 1], device, ttnn.float32) for j in range(d)]
        self.bias = _replicated(expert_bias.float().view(1, h, 1, e), device, ttnn.float32)
        self.iota = _replicated(torch.arange(e, dtype=torch.float32).view(1, 1, 1, e), device, ttnn.float32)

        # Chunk c of head h: experts h*E + c*ec ... + ec, concatenated along N (gate, up) and K (down).
        self.w_gate, self.w_up, self.w_down = [], [], []
        for hh in range(h):
            rows_g, rows_u, rows_d = [], [], []
            for c in range(e // ec):
                sl = slice(hh * e + c * ec, hh * e + (c + 1) * ec)
                cat_n = lambda w: w[sl].permute(1, 0, 2).reshape(1, 1, d, ec * inter)
                rows_g.append(_replicated(cat_n(w_gate), device, weight_dtype))
                rows_u.append(_replicated(cat_n(w_up), device, weight_dtype))
                rows_d.append(_replicated(w_down[sl].reshape(1, 1, ec * inter, d), device, weight_dtype))
            self.w_gate.append(rows_g)
            self.w_up.append(rows_u)
            self.w_down.append(rows_d)
        # [ec, ec*I] 0/1: broadcasts each expert's routing weight over its I hidden columns.
        expand = torch.zeros(TILE * math.ceil(ec / TILE), ec * inter)
        for j in range(ec):
            expand[j, j * inter : (j + 1) * inter] = 1.0
        self.expand = _replicated(expand.view(1, 1, *expand.shape), device, ttnn.float32)

    def route(self, x_heads: ttnn.Tensor, debug: dict | None = None) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """x_heads [1, H, S, d] bf16 -> (dense routing weights [1, H, S, E] fp32, top-k indices [1, H, S, K]).
        `debug`, if given, receives the logits, scores and selection scores."""
        h, s = x_heads.shape[1], x_heads.shape[2]
        x32 = ttnn.typecast(x_heads, ttnn.float32)
        logits = None
        for j, g_row in enumerate(self.gate_rows):
            term = ttnn.multiply(ttnn.slice(x32, [0, 0, 0, j], [1, h, s, j + 1]), g_row)
            logits = term if logits is None else ttnn.add(logits, term)
        scores = ttnn.sigmoid(logits)
        selection = ttnn.add(scores, self.bias)
        _, indices = ttnn.topk(selection, k=self.top_k, dim=-1, sorted=True)
        if debug is not None:
            debug.update(logits=logits, scores=scores, selection=selection)
        try:
            idx_f = ttnn.typecast(indices, ttnn.float32)
        except RuntimeError:
            idx_f = ttnn.typecast(ttnn.typecast(indices, ttnn.uint32), ttnn.float32)
        shape = list(idx_f.shape)
        mask = None
        for j in range(self.top_k):
            col = ttnn.slice(idx_f, [0, 0, 0, j], shape[:-1] + [j + 1])
            hit = ttnn.eq(col, self.iota)
            mask = hit if mask is None else ttnn.add(mask, hit)
        probs = ttnn.multiply(scores, mask)
        denom = ttnn.clamp(ttnn.sum(probs, dim=-1, keepdim=True), min=1e-12)  # F.normalize(eps=1e-12) as the reference
        weights = ttnn.multiply(ttnn.divide(probs, denom), self.route_scale)
        return weights, indices

    def experts(self, x_h: ttnn.Tensor, w_h: ttnn.Tensor, head: int) -> ttnn.Tensor:
        """x_h [1, 1, S, d] bf16, w_h [1, 1, S, E] fp32 -> [1, 1, S, d] fp32."""
        s = x_h.shape[2]
        acc = None
        for c in range(self.num_experts // self.ec):
            w_c = ttnn.slice(w_h, [0, 0, 0, c * self.ec], [1, 1, s, (c + 1) * self.ec])
            mm = lambda a, b, dt: ttnn.matmul(a, b, dtype=dt, compute_kernel_config=self.expert_compute)
            g = mm(x_h, self.w_gate[head][c], ttnn.float32)
            u = mm(x_h, self.w_up[head][c], ttnn.float32)
            weight = ttnn.matmul(w_c, self.expand, dtype=ttnn.float32, compute_kernel_config=self.router_compute)
            hidden = ttnn.typecast(ttnn.multiply(swiglu7(g, u), weight), ttnn.bfloat16)
            y = mm(hidden, self.w_down[head][c], ttnn.float32)
            acc = y if acc is None else ttnn.add(acc, y)
        return acc

    def __call__(self, x: ttnn.Tensor, return_indices: bool = False, debug: dict | None = None):
        s = x.shape[2]
        x_heads = ttnn.permute(ttnn.reshape(x, [1, s, self.num_heads, self.d]), (0, 2, 1, 3))
        weights, indices = self.route(x_heads, debug)
        outs = []
        for h in range(self.num_heads):
            x_h = ttnn.slice(x_heads, [0, h, 0, 0], [1, h + 1, s, self.d])
            w_h = ttnn.slice(weights, [0, h, 0, 0], [1, h + 1, s, self.num_experts])
            outs.append(self.experts(x_h, w_h, h))
        out = ttnn.typecast(ttnn.concat(outs, dim=-1), ttnn.bfloat16)
        return (out, indices) if return_indices else out


# ---------------------------------------------------------------- refiner block-window attention


class RefinerWindowLayout:
    """Device row layout and block mask for the refiner's window attention on `sparse_ring_sdpa`.

    Global blocks: each window's tokens (refiner order, real tokens first) in `blocks_per_window` 64-token blocks,
    then the tail in 64-token blocks. Shard s holds blocks s*bps ... s*bps + bps - 1 (bps = blocks per shard), as
    rows s*rows_per_shard + b*64 + i.

    `blocks_per_shard` pads every shard to that many blocks (empty ones at its end). sparse_ring_sdpa needs every
    worker core to hold the same number of Q blocks when only one fits in L1 per pass (the full refiner: 1024-token K
    pieces), so heads x blocks_per_shard must divide evenly over the worker cores."""

    def __init__(self, geometry: RefinerWindowGeometry, sp: int, blocks_per_shard: int | None = None,
                 block: int = SPARSE_BLOCK):  # fmt: skip
        """`block`: tokens per sparse block (the op's block_size and Q chunk; a45: 128 = one block per window)."""
        self.geometry, self.sp, self.block = geometry, sp, block
        g = geometry
        B = block
        bpw = math.ceil(int(g.block_len.max()) / B)
        n_tail_blocks = math.ceil(g.n_tail / B)
        n_blocks = g.n_windows * bpw + n_tail_blocks
        self.bps = math.ceil(n_blocks / sp)
        if blocks_per_shard is not None:
            assert blocks_per_shard >= self.bps, f"{blocks_per_shard} blocks per shard < the {self.bps} needed"
            self.bps = blocks_per_shard
        self.rows_per_shard = self.bps * B
        self.nb_pad = TILE * math.ceil(self.bps / TILE)
        self.padded_len = sp * self.rows_per_shard

        start = torch.zeros(sp * self.bps, dtype=torch.int64)
        count = torch.zeros(sp * self.bps, dtype=torch.int64)
        window_of_block = torch.full((sp * self.bps,), -1, dtype=torch.int64)
        for j in range(bpw):
            blk = torch.arange(g.n_windows) * bpw + j
            start[blk] = g.block_start + j * B
            count[blk] = (g.block_len - j * B).clamp(0, B)
            window_of_block[blk] = torch.arange(g.n_windows)
        tail0 = g.n_windows * bpw
        for j in range(n_tail_blocks):
            start[tail0 + j] = g.n_video + j * B
            count[tail0 + j] = min(B, g.n_tail - j * B)
        self.block_count = count

        # Row r (global, shard-major) -> refiner token index, -1 for pad rows.
        offs = torch.arange(B)
        token = start[:, None] + offs[None, :]
        token[offs[None, :] >= count[:, None]] = -1
        self.token_of_row = token.reshape(-1)

        # Block adjacency in global block ids: windows within the radius, every block <-> the tail.
        adj_w = torch.zeros(g.n_windows, g.n_windows, dtype=torch.bool)
        for w in range(g.n_windows):
            adj_w[w, g.neighbours(w)] = True
        real = count > 0
        is_tail = torch.zeros_like(real)
        is_tail[tail0 : tail0 + n_tail_blocks] = True
        is_video = window_of_block >= 0
        adj = torch.zeros(sp * self.bps, sp * self.bps, dtype=torch.bool)
        wv = window_of_block[is_video]
        adj[torch.nonzero(is_video).squeeze(1)[:, None], torch.nonzero(is_video).squeeze(1)[None, :]] = adj_w[
            wv[:, None], wv[None, :]
        ]
        adj[:, is_tail] = True
        adj[is_tail, :] = True
        adj &= real[:, None] & real[None, :]

        # Columns s*nb_pad + b; rows per shard padded to nb_pad.
        col_of_block = (torch.arange(sp * self.bps) // self.bps) * self.nb_pad + torch.arange(sp * self.bps) % self.bps
        mask = torch.zeros(sp * self.bps, sp * self.nb_pad, dtype=torch.int32)
        mask[:, col_of_block] = adj.to(torch.int32)
        mask = mask.view(sp, self.bps, sp * self.nb_pad)
        self.mask = torch.zeros(sp, 1, self.nb_pad, sp * self.nb_pad, dtype=torch.int32)
        self.mask[:, 0, : self.bps] = mask
        self.counts = torch.zeros(1, 1, 1, sp * self.nb_pad, dtype=torch.int32)
        self.counts[0, 0, 0, col_of_block] = count.to(torch.int32)

    def to_rows(self, x: torch.Tensor) -> torch.Tensor:
        """[H, S, D] in refiner token order -> [sp, H, rows_per_shard, D] device rows (zeros at pad rows)."""
        out = torch.zeros(x.shape[0], self.padded_len, x.shape[-1], dtype=x.dtype)
        real = self.token_of_row >= 0
        out[:, real] = x[:, self.token_of_row[real]]
        return out.view(x.shape[0], self.sp, self.rows_per_shard, -1).permute(1, 0, 2, 3).contiguous()

    def from_rows(self, y: torch.Tensor) -> torch.Tensor:
        """[sp, H, rows_per_shard, D] -> [H, S, D] in refiner token order."""
        flat = y.permute(1, 0, 2, 3).reshape(y.shape[1], self.padded_len, -1)
        out = torch.zeros(flat.shape[0], self.geometry.n_tokens, flat.shape[-1], dtype=flat.dtype)
        real = self.token_of_row >= 0
        out[:, self.token_of_row[real]] = flat[:, real]
        return out

    def upload(self, mesh_device, num_heads: int, sp_axis: int) -> dict:
        mapper_dims = [None, None]
        mapper_dims[sp_axis] = 0
        mask = ttnn.from_torch(
            self.mask.expand(-1, num_heads, -1, -1).contiguous(),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mapper_dims),
        )
        counts = _replicated(self.counts, mesh_device, ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        return {"block_mask": mask, "block_counts": counts, "_block": self.block}


# a45: the fused all-gather's K / V output buffers. The CCL manager's ping-pong pair is keyed by shape, so K and V
# (same shape) take buffer 0 and 1 on every call, and a call's all-gather writes K into the buffer a lagging device
# may still be reading as the previous call's K (the ring only bounds the lag to one call). Own buffers: K and V each
# alternate between two per call. MAGI2_GATHER_OWN=0 for the manager's pair.
GATHER_BUFFERS = {"own": os.environ.get("MAGI2_GATHER_OWN", "1") == "1"}
_GATHER_POOL: dict = {}


def _gather_buffers(ccl_manager, k: ttnn.Tensor, sp_axis: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    shape = list(k.shape)
    shape[2] *= tuple(ccl_manager.mesh_device.shape)[sp_axis]
    key = (id(ccl_manager.mesh_device), tuple(shape), k.dtype)
    hit = _GATHER_POOL.get(key)
    if hit is None:
        ttnn.synchronize_device(ccl_manager.mesh_device)
        bufs = [ttnn.allocate_tensor_on_device(ttnn.Shape(shape), k.dtype, ttnn.TILE_LAYOUT, ccl_manager.mesh_device,
                                               ttnn.DRAM_MEMORY_CONFIG) for _ in range(4)]  # fmt: skip
        hit = _GATHER_POOL[key] = [bufs, 0]
        ttnn.synchronize_device(ccl_manager.mesh_device)
    bufs, i = hit
    hit[1] = 1 - i
    return bufs[2 * i], bufs[2 * i + 1]


def refiner_window_attention(
    q: ttnn.Tensor,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    routing: dict,
    *,
    ccl_manager,
    sp_axis: int,
    logical_n: int,
    program_config: ttnn.SDPAProgramConfig,
    compute_kernel_config: ttnn.DeviceComputeKernelConfig,
    ccl_core_grid_offset: tuple[int, int],
) -> ttnn.Tensor:
    """q [1, Hq, rows, D], k / v [1, Hkv, rows, D] in `RefinerWindowLayout` rows. KV heads are repeated to Hq
    (sparse_ring_sdpa needs equal head counts)."""
    group = q.shape[1] // k.shape[1]
    if group > 1:
        k = ttnn.repeat_interleave(k, group, dim=1)
        v = ttnn.repeat_interleave(v, group, dim=1)
    mesh_device = q.device()
    if GATHER_BUFFERS["own"]:
        buf_k, buf_v = _gather_buffers(ccl_manager, k, sp_axis)
    else:
        buf_k = ccl_manager.get_ag_ping_pong_buffer(k.shape, 2, sp_axis, dtype=k.dtype)
        buf_v = ccl_manager.get_ag_ping_pong_buffer(v.shape, 2, sp_axis, dtype=v.dtype)
    return ttnn.transformer.sparse_ring_sdpa(
        q,
        k,
        v,
        routing["block_mask"],
        persistent_output_buffer_k=buf_k,
        persistent_output_buffer_v=buf_v,
        logical_n=logical_n,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        dim=2,
        multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
        num_links=ccl_manager.num_links,
        cluster_axis=sp_axis,
        mesh_device=mesh_device,
        topology=ccl_manager.topology,
        subdevice_id=ccl_manager.ccl_sub_device_id,
        ccl_core_grid_offset=ccl_core_grid_offset,
        use_column_major_ccl=True,
        block_size=routing.get("_block", SPARSE_BLOCK),
        block_counts=routing["block_counts"],
    )
