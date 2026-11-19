# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Hy4-preview independent Hyper-Connections (iHC, #65891) on the prefill residual.

HF ``hy_v4`` (``HYV4HyperConnection`` / ``HYV4DecoderLayer``) keeps ``n = hc_mult = 4`` residual streams. Around each
sublayer F (attention, then the MoE / dense FFN, each with its own parameters)::

    mixes       = (flat @ fn^T) * rsqrt(mean(flat^2) + rms_norm_eps)        flat = the n streams side by side, fp32
    pre         = sigmoid(mixes[:n] * scale[0] + base[:n]) + hc_eps
    post        = hc_magnitude * sigmoid(mixes[n:] * scale[1] + base[n:]) + hc_eps
    h           = sum_i pre_i * X_i                                          the one stream F (and its pre-norm) sees
    X'_j        = post_j * F(h) + X_j

It is DeepSeek-V4's mHC without the stream-mixing matrix, so there is no Sinkhorn (``tt/mhc/tt_mhc.py`` has that one).
The op sequence is the decode side's ``models/experimental/hy4_preview/tt/ihc.py`` (validated against HF as a module),
restated on the prefill stack's CCL conventions so this package does not import from ``models/experimental``.

Layout. The prefill residual is ``[1, 1, S / sp, H / tp]`` per chip (sequence over SP, hidden over TP). The streams
are packed along the last dim, ``[1, 1, S / sp, n * H / tp]`` with stream ``i`` at columns ``[i * H/tp, (i+1) * H/tp)``:
each chip holds its own hidden slice of every stream of its own tokens. The projection is then a partial inner product
and the RMS a partial sum of squares per chip; both ride one ``[T, 2n + 1]`` tensor (columns ``[0, 2n)`` the partial
mixes, column ``2n`` the partial sum of squares) that is all-gathered over the TP axis (``all_gather_async`` on
TT_CCL's semaphores) and summed, the only cross-chip traffic iHC adds per sublayer. Everything else is chip-local.

Precision. HF computes the parametrization and both mixes in fp32 and casts each result to the streams' dtype (bf16
for the BF16 checkpoint). Here every iHC intermediate is fp32 and the streams travel between sublayers in
``stream_dtype``: fp32 by default (no rounding added between sublayers; the fp32 golden reference holds fp32 streams),
bf16 on request. The sublayers themselves take and return bf16.

Weights. Per site ``fn [2n, n*H]`` fp32, ``base [2n]``, ``scale [2]``: checkpoint names
``model.layers.{L}.hc_{attn,mlp}_layer.hc_pre.{hc_fn, hc_base, hc_scale}``. Cached in the prefill weight cache as
``layer_{L}.ihc_{attn,mlp}.fn_T_tp{tp}ax{axis}`` (hidden-sharded over TP, replicated over SP) and ``...consts``.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Optional

import torch
from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import weight_cache_dump_mode

SUBLAYER_DTYPE = ttnn.bfloat16  # what every prefill sublayer takes and returns
W = 32  # width of the cached constants tile; the mixes use its first 2n columns
SITES = ("attn", "mlp")
# hy4_checkpoint.IHC_LAYER_KEYS order per site: checkpoint sub-module of each site.
_CKPT_SITE = {"attn": "hc_attn_layer", "mlp": "hc_mlp_layer"}
# Rows of the cached constants tile.
_ROW_SCALE, _ROW_BASE, _ROW_GAIN = 0, 1, 2


def ihc_enabled(config) -> bool:
    return bool(getattr(config, "enable_ihc", False))


def _compute_kernel_config(mesh_device):
    # HiFi4 with fp32 accumulation: the projection reduces over n * H = 24576 terms.
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def cache_stem(layer_idx: int, site: str) -> str:
    return f"layer_{layer_idx}.ihc_{site}"


def fn_cache_name(layer_idx: int, site: str, tp: int, tp_axis: int) -> str:
    return f"{cache_stem(layer_idx, site)}.fn_T_tp{tp}ax{tp_axis}"


def consts_cache_name(layer_idx: int, site: str) -> str:
    return f"{cache_stem(layer_idx, site)}.consts"


@functools.lru_cache(maxsize=4)
def _ihc_cache_files(cache_path: str) -> frozenset:
    """Names of the iHC cache files in ``cache_path``, listed once per process (the directory holds every layer's
    expert tensorbins). Files this process writes afterwards are not needed in it: each site is checked before it
    is built."""
    p = Path(cache_path)
    if not p.is_dir():
        return frozenset()
    return frozenset(e.name for e in os.scandir(p) if ".ihc_" in e.name and e.name.endswith(".tensorbin"))


def cache_complete(cache_path, layer_idx: int, site: str, tp: int, tp_axis: int) -> bool:
    """Both cache files of one site exist (whatever dtype / layout suffix ttnn appended)."""
    if not cache_path:
        return False
    files = _ihc_cache_files(str(cache_path))
    return all(
        any(f.startswith(name) for f in files)
        for name in (fn_cache_name(layer_idx, site, tp, tp_axis) + "_", consts_cache_name(layer_idx, site) + "_")
    )


def load_site_weights(checkpoint_dir, layer_idx: int, site: str) -> dict:
    """``{"fn", "base", "scale"}`` fp32 for one site, straight from the checkpoint (HF holds them in fp32)."""
    from models.demos.deepseek_v3_d_p.tt.runners.hy4_checkpoint import Hy4Checkpoint

    ckpt = Hy4Checkpoint(checkpoint_dir)
    prefix = f"model.layers.{layer_idx}.{_CKPT_SITE[site]}.hc_pre."
    return {k: ckpt.get(prefix + f"hc_{k}").float() for k in ("fn", "base", "scale")}


def fn_host_layout(fn: torch.Tensor, n: int, hidden: int, tp: int) -> torch.Tensor:
    """``fn [k, n * H]`` -> ``[1, 1, tp * n * H/tp, k]``: ``fn^T`` with its rows regrouped so that sharding dim 2
    ``tp`` ways gives chip ``c`` the rows of ITS hidden slice of every stream, stream-major -- the order the packed
    residual has on that chip."""
    k = fn.shape[0]
    assert fn.shape[1] == n * hidden, f"fn is {tuple(fn.shape)}, expected [*, {n * hidden}]"
    hc = hidden // tp
    t = fn.float().t().reshape(n, tp, hc, k)  # [stream, chip, hidden slice, k]
    return t.permute(1, 0, 2, 3).reshape(1, 1, tp * n * hc, k).contiguous()


def consts_host(base: torch.Tensor, scale: torch.Tensor, n: int, magnitude: float) -> torch.Tensor:
    """One fp32 tile ``[1, 1, 32, W]`` holding, in columns ``[0, 2n)``, the per-column rows the parametrization
    broadcasts over the tokens: scale (a_pre | a_post), base, gain (1 | magnitude)."""
    assert tuple(base.shape) == (2 * n,) and tuple(scale.shape) == (2,), (tuple(base.shape), tuple(scale.shape))
    c = torch.zeros(1, 1, 32, W, dtype=torch.float32)
    c[0, 0, _ROW_SCALE, :n] = float(scale[0])
    c[0, 0, _ROW_SCALE, n : 2 * n] = float(scale[1])
    c[0, 0, _ROW_BASE, : 2 * n] = base.float()
    c[0, 0, _ROW_GAIN, :n] = 1.0
    c[0, 0, _ROW_GAIN, n : 2 * n] = float(magnitude)
    return c


class TtHy4Ihc(LightweightModule):
    """One iHC site (the attention one or the MoE / FFN one of a decoder layer) on the prefill residual."""

    def __init__(
        self,
        mesh_device,
        config,
        *,
        layer_idx: int,
        site: str,
        tp_axis: int,
        num_links: int,
        topology,
        weights: Optional[dict] = None,
        weight_cache_path: Optional[Path] = None,
        stream_dtype=ttnn.float32,
    ):
        super().__init__()
        assert site in SITES, site
        self.mesh_device = mesh_device
        self.site = site
        self.layer_idx = layer_idx
        self.n = int(config.hc_mult)
        self.hidden = int(config.hidden_size)
        self.eps = float(config.hc_eps)
        self.norm_eps = float(config.rms_norm_eps)
        self.tp_axis = tp_axis
        self.tp = int(mesh_device.shape[tp_axis])
        self.num_links = num_links
        self.topology = topology
        self.stream_dtype = stream_dtype
        assert 2 * self.n <= W and self.hidden % self.tp == 0
        self.hc = self.hidden // self.tp
        self.ckc = _compute_kernel_config(mesh_device)
        self.tt_ccl = get_tt_ccl(mesh_device)

        n, tp = self.n, self.tp
        cached = cache_complete(weight_cache_path, layer_idx, site, tp, tp_axis)
        if weights is None and not cached:
            raise ValueError(
                f"Hy4 iHC layer {layer_idx} ({site}): no weights given and no cache at {weight_cache_path} "
                f"({fn_cache_name(layer_idx, site, tp, tp_axis)}); build it from the checkpoint first"
            )
        if weights is not None:
            fn_host = fn_host_layout(weights["fn"], n, self.hidden, tp)
            consts = consts_host(weights["base"], weights["scale"], n, float(config.hc_magnitude))
        else:  # ttnn.as_tensor loads the cache file and ignores the placeholder
            fn_host = torch.empty(1, 1, tp * n * self.hc, 2 * n)
            consts = torch.empty(1, 1, 32, W)

        def name(stem):
            return str(Path(weight_cache_path) / stem) if weight_cache_path else None

        self.fn_T = ttnn.as_tensor(
            fn_host,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=mesh_device.shape, dims=mesh_shard_dims(2, tp_axis)
            ),
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            dtype=ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_file_name=name(fn_cache_name(layer_idx, site, tp, tp_axis)),
            cache_dump_mode=weight_cache_dump_mode(),
        )
        tt_consts = ttnn.as_tensor(
            consts,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            dtype=ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_file_name=name(consts_cache_name(layer_idx, site)),
            cache_dump_mode=weight_cache_dump_mode(),
        )
        row = lambda r: ttnn.slice(tt_consts, [0, 0, r, 0], [1, 1, r + 1, 2 * n])  # noqa: E731
        self.scale_row, self.base_row, self.gain_row = row(_ROW_SCALE), row(_ROW_BASE), row(_ROW_GAIN)
        ttnn.deallocate(tt_consts)

    # ------------------------------------------------------------------------------------------------------------
    def _streams(self, x):
        t, hc = x.shape[-2], self.hc
        return [ttnn.slice(x, [0, 0, 0, i * hc], [1, 1, t, (i + 1) * hc]) for i in range(self.n)]

    def _col(self, g, j):
        return ttnn.slice(g, [0, 0, 0, j], [1, 1, g.shape[-2], j + 1])

    def _reduce_tp(self, part):
        """Sum the per-chip ``[T, 2n + 1]`` partials over the TP axis; the result is on every chip of the TP group.

        An ``all_gather_async`` onto dim 1 on TT_CCL's persistent semaphores, then a local fp32 sum in chip order (the
        same on every chip, so the mixes are identical across the group). Not ``ttnn.all_reduce`` / ``ttnn.all_gather``:
        their composite path allocates global semaphores per program in L1_SMALL, which the MLA's own collectives
        already fill on a mesh opened with the adapter's 1536 B."""
        if self.tp == 1:
            return part
        gathered = ttnn.experimental.all_gather_async(
            part,
            dim=1,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.tp_axis),
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
            num_links=self.num_links or 1,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.topology or ttnn.Topology.Linear,
            cluster_axis=self.tp_axis,
        )  # [1, tp, T, 2n + 1]
        ttnn.deallocate(part)
        t, k = gathered.shape[-2], gathered.shape[-1]
        total = ttnn.slice(gathered, [0, 0, 0, 0], [1, 1, t, k])
        for c in range(1, self.tp):
            piece = ttnn.slice(gathered, [0, c, 0, 0], [1, c + 1, t, k])
            nxt = ttnn.add(total, piece)
            ttnn.deallocate(total)
            ttnn.deallocate(piece)
            total = nxt
        ttnn.deallocate(gathered)
        return total

    def parametrize(self, x32):
        """``x32 [1, 1, T, n * H/tp]`` fp32 -> ``g [1, 1, T, 2n]`` fp32: columns ``[0, n)`` pre, ``[n, 2n)`` post."""
        t, n = x32.shape[-2], self.n
        part = ttnn.matmul(x32, self.fn_T, compute_kernel_config=self.ckc)  # [T, 2n] partial mixes
        sq = ttnn.multiply(x32, x32)
        ss = ttnn.sum(sq, dim=-1, keepdim=True)  # [T, 1] partial sum of squares
        ttnn.deallocate(sq)
        both = ttnn.concat([part, ss], dim=-1)  # one collective carries both
        ttnn.deallocate(part)
        ttnn.deallocate(ss)
        total = self._reduce_tp(both)
        mixes_un = ttnn.slice(total, [0, 0, 0, 0], [1, 1, t, 2 * n])
        ss_g = ttnn.slice(total, [0, 0, 0, 2 * n], [1, 1, t, 2 * n + 1])
        ttnn.deallocate(total)
        ms = ttnn.multiply(ss_g, 1.0 / (n * self.hidden))  # mean over the GLOBAL width n * H
        ttnn.deallocate(ss_g)
        inv_rms = ttnn.rsqrt(ttnn.add(ms, self.norm_eps))
        ttnn.deallocate(ms)
        mixes = ttnn.multiply(mixes_un, inv_rms)
        ttnn.deallocate(mixes_un)
        ttnn.deallocate(inv_rms)
        logits = ttnn.add(ttnn.multiply(mixes, self.scale_row), self.base_row)
        ttnn.deallocate(mixes)
        sig = ttnn.sigmoid(logits)
        ttnn.deallocate(logits)
        g = ttnn.add(ttnn.multiply(sig, self.gain_row), self.eps)
        ttnn.deallocate(sig)
        return g

    def hc_pre(self, x):
        """Streams ``[1, 1, T, n * H/tp]`` -> ``(h, state)``: ``h [1, 1, T, H/tp]`` bf16 is the one stream the sublayer
        (and its pre-norm) sees; ``state`` goes to the matching ``hc_post``. ``x`` is NOT freed:
        it is the residual."""
        x32 = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
        g = self.parametrize(x32)
        streams = self._streams(x32)
        y = None
        for i, s in enumerate(streams):
            c = self._col(g, i)
            term = ttnn.multiply(s, c)
            ttnn.deallocate(c)
            ttnn.deallocate(s)
            if y is None:
                y = term
            else:
                nxt = ttnn.add(y, term)
                ttnn.deallocate(y)
                ttnn.deallocate(term)
                y = nxt
        h = ttnn.typecast(
            y, SUBLAYER_DTYPE
        )  # the sublayers (norm, attention, MoE / FFN) run bf16 whatever the streams are
        ttnn.deallocate(y)
        return h, (x32, g)

    def release(self, x, state) -> None:
        """Drop an ``hc_pre`` state that no ``hc_post`` will consume (a kv-only attention site). ``x`` is the tensor
        ``hc_pre`` was given; it is left to the caller."""
        x32, g = state
        ttnn.deallocate(g)
        if x32 is not x:  # this site's fp32 copy of bf16 streams
            ttnn.deallocate(x32)

    def hc_post(self, out, x, state):
        """``out``: the sublayer's output ``[1, 1, T, H/tp]``; ``x``: the residual streams the site was entered with.
        Returns the new streams ``X'_j = post_j * out + X_j`` in the streams' dtype and frees ``x`` and the state.
        ``out`` is left to the caller."""
        x32, g = state
        n = self.n
        out32 = out if out.dtype == ttnn.float32 else ttnn.typecast(out, ttnn.float32)
        parts = []
        for j in range(n):
            c = self._col(g, n + j)
            parts.append(ttnn.multiply(out32, c))
            ttnn.deallocate(c)
        if out32 is not out:
            ttnn.deallocate(out32)
        ttnn.deallocate(g)
        delta = ttnn.concat(parts, dim=-1)
        for p in parts:
            ttnn.deallocate(p)
        new32 = ttnn.add(x32, delta)
        ttnn.deallocate(delta)
        if x32 is not x:
            ttnn.deallocate(x32)
        ttnn.deallocate(x)
        if self.stream_dtype == ttnn.float32:
            return new32
        new = ttnn.typecast(new32, self.stream_dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(new32)
        return new


def ihc_expand(h, n: int):
    """Embedding ``[1, 1, T, H/tp]`` -> ``n`` identical residual streams ``[1, 1, T, n * H/tp]``."""
    return ttnn.concat([h] * n, dim=-1)


def streams_to_host(x, mesh_device, n: int, sp_axis: int, tp_axis: int) -> torch.Tensor:
    """Read packed streams back as ``[T, n, H]`` (bring-up / tests): the sequence concatenated over SP, each chip's
    ``[n, H/tp]`` slices re-joined over TP."""
    dims = [0, 0]
    dims[sp_axis], dims[tp_axis] = 2, 3
    host = ttnn.to_torch(
        x, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(dims), mesh_shape=tuple(mesh_device.shape))
    ).float()
    tp = int(mesh_device.shape[tp_axis])
    t, width = host.shape[-2], host.shape[-1]
    hc = width // (tp * n)
    return host.reshape(t, tp, n, hc).permute(0, 2, 1, 3).reshape(t, n, tp * hc)
