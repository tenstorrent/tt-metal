# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's routed-expert weights on the host (reference/ds41_ref.py:_experts; inference MoE + Expert), for the
MoE block (tt/moe_block_v2_adapter.py), which lays them out in its flat plan's bank layout and caches them.

CL.1 (OWNER 2026-12-01): the flat routed-expert op path (TtExperts, MOE_IMPL=flat: flat op + weighted combine) is
removed; what the block takes from it stays here unchanged: the stored [N, K] matrices dequantized (host_weights, the
former TtExperts._host_weights), EXPERTS_IMPL's formats and roundings, the weight-cache directory and prefix, the
pinned upload window.

Weights (setting EXPERTS_IMPL, DS41-10 / DS41-35), every routed expert's w1 / w3 / w2 from the stored [N, K] matrices
(reference/weights.py:fp4_dequant, e2m1 x 2^e, exact in bf16):
  bfp4            bfloat4_b: lossy, 3 magnitude bits under each 16-value group's exponent (round to nearest even,
                  saturating; `_bfp4_round` = ttnn's host packing). The fraction of values changed and the worst
                  per-matrix relative change are logged per layer at load (`bfp4_stats`). 0.5625 B per value.
  bfp8            bfloat8_b: exact for every e2m1 x e8m0 value in the [N, K] orientation (one exponent per 16 values
                  along K, inside one e8m0 block; asserted at load, `_bfp8_exact`); W^T would not be (DS41-35).
  bfp4_mse        (P.27; the default) bfloat4_b, each 16-value group's shared exponent chosen on the host by least
                  squared error between the group's largest binary exponent and one below it (the large values then
                  saturate at 7; ties: the largest), `_bfp4_mse_round`; ttnn then packs the rounded values losslessly
                  (asserted at load: `_bfp4_round` of them is the identity). Logged like bfp4 (`bfp4_stats`).
`expert_weight_round(impl)` is each value's CPU emulation of the weights (devfmt diagnosis, FIX.21 attribution).
No per-chunk weight work.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import ttnn
from models.demos.deepseek_v41_flash_d_p.reference.weights import fp4_dequant

from .settings import settings

TILE = 32
NAMES = ("w1", "w3", "w2")
BFP8_GROUP = 16  # bfloat8_b: one shared exponent per 16 values of a tile face row (along the last dim)
BFP8_MANT = 7  # magnitude bits under the shared exponent (the leading one included)
BFP4_MANT = 3  # bfloat4_b: the same 16-value groups, 3 magnitude bits
# EXPERTS_IMPL value -> (the flat op's wdtype, each matrix's format: bf8 exact, bf4 ttnn's RNE packing, bf4_mse the
# host's least-squares exponent then a lossless bf4 packing)
IMPLS = {
    "bfp8": ("bf8", {"w1": "bf8", "w3": "bf8", "w2": "bf8"}),
    "bfp4": ("bf4", {"w1": "bf4", "w3": "bf4", "w2": "bf4"}),
    "bfp4_mse": ("bf4", {"w1": "bf4_mse", "w3": "bf4_mse", "w2": "bf4_mse"}),
    "bfp8_down4": ("bf8d4", {"w1": "bf8", "w3": "bf8", "w2": "bf4_mse"}),
}
BLOCK_DTYPES = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "bf4_mse": ttnn.bfloat4_b}  # matrix format -> ttnn dtype


def impl_dtypes(impl: str) -> tuple:
    """EXPERTS_IMPL -> (gate/up ttnn dtype, down ttnn dtype) of the laid-out weights (the MoE block's MoEDtypes)."""
    f = IMPLS[impl][1]
    return BLOCK_DTYPES[f["w1"]], BLOCK_DTYPES[f["w2"]]


def _ceil(a: int, b: int) -> int:
    return -(-a // b) * b


def _bfp8_exact(t: torch.Tensor) -> bool:
    """True when bfloat8_b holds every value of t (bf16 / fp32, last dim a multiple of 16) exactly: within each group
    of 16 values along the last dim, every value is an integer multiple of 2^(E - 6), E = the group's largest binary
    exponent (7 magnitude bits under the shared exponent; zeros are exact)."""
    g = t.float().reshape(-1, BFP8_GROUP)
    amax = torch.maximum(g.amax(dim=-1, keepdim=True), g.amin(dim=-1, keepdim=True).neg_())  # max |v| per group
    _, e = torch.frexp(amax)  # amax = m 2^e, m in [0.5, 1): leading bit 2^(e - 1)
    q = torch.ldexp(g, BFP8_MANT - e)  # the 7-bit grid: leading bit -> 2^6
    return bool((q == q.round()).all()) and bool((q.abs() < 2**BFP8_MANT).all())


def _bfp4_round(t: torch.Tensor) -> torch.Tensor:
    """t (last dim a multiple of 16) as bfloat4_b holds it, fp32 (ttnn's host packing, blockfloat_common.cpp
    convert_u32_to_bfp, round to nearest even): per 16 values along the last dim, E = the group's largest binary
    exponent; each value -> round(v / 2^(E - 2)) clamped to +-7, times 2^(E - 2). Checked against ttnn's own packing
    by tt/perf_experts.py:test_bfp4_round_matches_ttnn."""
    g = t.float().reshape(-1, BFP8_GROUP)
    # max |v| of each group = max(max v, -min v) (no |g| copy of the whole tensor)
    amax = torch.maximum(g.amax(dim=-1, keepdim=True), g.amin(dim=-1, keepdim=True).neg_())
    _, e = torch.frexp(amax)  # amax = m 2^e, m in [0.5, 1): unit 2^(e - 3)
    s = torch.ldexp(torch.ones_like(e, dtype=torch.float64), BFP4_MANT - e)  # powers of two, exact in fp64
    up, down = s.float(), (1.0 / s).float()
    assert bool(torch.isfinite(up).all() and torch.isfinite(down).all() and (up > 0).all() and (down > 0).all())
    lim = 2**BFP4_MANT - 1
    return (g * up).round_().clamp_(-lim, lim).mul_(down).reshape(t.shape)


def _bfp4_mse_round(t: torch.Tensor, rows: int = 1 << 22) -> torch.Tensor:
    """t (last dim a multiple of 16) as bfloat4_b with a least-squares shared exponent, fp32 (EXPERTS_IMPL bfp4_mse,
    owner 2026-11-02): per 16 values along the last dim, E = the group's largest binary exponent; candidates the units
    2^(E - 2) (ttnn's own choice, `_bfp4_round`) and 2^(E - 3) (one exponent below: the group's large values saturate
    at +-7 units, the small ones keep a bit more); each value round to nearest even, clamped to +-7; the candidate with
    the smaller sum of squared errors wins, ties the larger exponent. Either way the group's largest result has binary
    exponent = the chosen one (a saturated 7 x 2^(E - 3) or a value >= 4 x 2^(E - 2)), so ttnn's packing of the result
    (exponent from the group's largest value) holds it exactly (tests/test_experts_bfp4_mse.py)."""
    g = t.float().reshape(-1, BFP8_GROUP)
    out = torch.empty_like(g)
    lim = 2**BFP4_MANT - 1
    for a in range(0, g.shape[0], rows):
        x = g[a : a + rows]
        amax = torch.maximum(x.amax(dim=-1, keepdim=True), x.amin(dim=-1, keepdim=True).neg_())
        _, e = torch.frexp(amax)
        s = torch.ldexp(torch.ones_like(e, dtype=torch.float64), BFP4_MANT - e)  # 1 / unit, exact in fp64
        up, down = s.float(), (1.0 / s).float()
        q0 = (x * up).round_().clamp_(-lim, lim).mul_(down)
        q1 = (x * (2 * up)).round_().clamp_(-lim, lim).mul_(down * 0.5)
        e0 = (q0 - x).square_().sum(dim=-1, keepdim=True)
        e1 = (q1 - x).square_().sum(dim=-1, keepdim=True)
        out[a : a + rows] = torch.where(e1 < e0, q1, q0)
    return out.reshape(t.shape)


def _bf4_mse_lossless(r: torch.Tensor) -> bool:
    """r = _bfp4_mse_round(w): ttnn's bfloat4_b packing (= _bfp4_round) returns it unchanged."""
    return torch.equal(_bfp4_round(r), r)


ROUND = {"bf8": None, "bf4": _bfp4_round, "bf4_mse": _bfp4_mse_round}  # matrix format -> its weight rounding


def expert_weight_round(impl: str | None = None) -> dict:
    """The CPU emulation of EXPERTS_IMPL's weights (devfmt diagnosis, reference format attribution): {"w1" / "w3" /
    "w2": fn(stored [N, K] values) -> fp32 as the device holds them}; bfp8 is exact (the identity)."""
    f = IMPLS[impl or settings.get("EXPERTS_IMPL")][1]
    ident = lambda w: w.float()  # noqa: E731
    return {nm: ROUND[f[nm]] or ident for nm in NAMES}


def _bfp4_change(w: torch.Tensor, rnd=None) -> tuple[int, torch.Tensor]:
    """w [..., N, K]: (values bfloat4_b changes, per-matrix relative change ||q(w) - w|| / ||w|| over the last two
    dims, fp32); rnd: the rounding (default `_bfp4_round`, ttnn's own)."""
    wf = w.float()
    d = (rnd or _bfp4_round)(w).sub_(wf)
    rel = torch.linalg.vector_norm(d, dim=(-2, -1)) / torch.linalg.vector_norm(wf, dim=(-2, -1)).clamp_min(1e-30)
    return int(torch.count_nonzero(d)), rel


def _bf16_exact(t: torch.Tensor) -> bool:
    """True when bf16 holds every value of the fp32 tensor t exactly (the low 16 bits of each value are zero) and every
    value is finite: = torch.equal(t.to(bf16).float(), t) for finite t, one pass with no copy."""
    assert t.dtype == torch.float32 and t.is_contiguous()
    low = t.view(torch.int16)[..., 0::2]  # (little endian: the low half of each fp32 word)
    lo, hi = torch.aminmax(t)  # (NaN propagates; isfinite over the whole tensor took 0.28 s per stack)
    return int(torch.count_nonzero(low)) == 0 and bool(torch.isfinite(lo)) and bool(torch.isfinite(hi))


READ_WORKERS = 8  # threads copying one slot's stored experts out of the checkpoint maps (_host_weights)
_READ_POOL = None


def _read_pool() -> ThreadPoolExecutor:
    global _READ_POOL
    if _READ_POOL is None:
        _READ_POOL = ThreadPoolExecutor(READ_WORKERS, thread_name_prefix="ds41-expert-read")
    return _READ_POOL


def pinned_upload(mesh, limit_bytes=None):
    """The routed experts' pinned upload window (flat_routed_expert bank_major.pinned_upload): ``limit_bytes`` raises
    tt-metal's pinned-memory limit for the upload (first window only, unless TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES is
    set); None only holds the window (a model's layer loop: each layer's window then neither releases the staging the
    next layer reuses nor restores the limit). The outermost exit unpins and frees the staging and restores the limit.
    """
    from ttnn.bringup.flat_routed_expert_ttnn.bank_major import pinned_upload as _window

    return _window(mesh, limit_bytes)


def expert_cache_dir(spec) -> Path:
    """The routed experts' weight cache of a run (EXPERTS_WEIGHT_CACHE): the spec's tt_cache (art, the mesh, -scaled,
    the cache version) / experts-<checkpoint revision>."""
    rev = str(spec.get("hf.revision") or "norev")[:12]
    return Path(spec.tt_cache()) / f"experts-{rev}"


def expert_cache_prefix(cache_dir, ck, layer: int, impl: str, mesh, n_experts: int) -> str | None:
    """The FlatRoutedExpert cache_prefix of one layer's routed experts, or None (no cache_dir, EXPERTS_WEIGHT_CACHE=off):
    <cache_dir>/<rows>x<cols>/L<layer>.<impl>.<fingerprint>, the fingerprint a hash of the layer's stored expert
    tensors as the checkpoint index places them (file, dtype, shape, offset, bytes: the real and the scaled checkpoint
    differ). The fork's file names add the block dtype and the hash of the layout plan."""
    if cache_dir is None or settings.get("EXPERTS_WEIGHT_CACHE") != "on":
        return None
    rows, cols = tuple(mesh.shape)
    h = hashlib.sha1()
    for e in range(int(n_experts)):
        for nm in NAMES:
            for part in ("weight", "scale"):
                name = f"layers.{layer}.ffn.experts.{e}.{nm}.{part}"
                dt, shape, off, nb = ck.info(name)
                h.update(repr((name, os.path.basename(ck.weight_map[name]), str(dt), shape, off, nb)).encode())
    return str(Path(cache_dir) / f"{rows}x{cols}" / f"L{layer:02d}.{impl}.{h.hexdigest()[:12]}")


def host_weights(self, ck, gtab):
    """The weights FlatRoutedExpert lays out: [device r cols + c][le] = (W1, W3, W2) as stored, bf16 (exact), each
    slot's 32-chip stack dequantized in one go (fp4_dequant over the stacked packed bytes: the same per-element
    arithmetic), checked once per stacked tensor: bf16-exact (the fp32 values' low 16 bits zero) and, bfp8, held
    exactly by bfloat8_b (_bfp8_exact); bfp4: `bfp4_stats` from the fp32 stacks (no copies)."""
    import time

    t0 = time.time()
    rows, cols, layer, H, I = self.dgs, self.ngroups, self.layer, self.H, self.I
    n = rows * cols
    flat_w = [[None] * self.epc for _ in range(n)]
    changed = total = 0
    worst = (0.0, None)
    pool = _read_pool()
    for le in range(self.epc):
        ids = [int(gtab[c, r, le]) for c in range(cols) for r in range(rows)]  # chip order (c, r)
        parts = list(pool.map(lambda e: ck.expert(layer, e), ids))
        w = {}
        for nm in NAMES:
            packed = torch.stack([p[nm][0] for p in parts])  # [n, N, K/2] uint8
            scale = torch.stack([p[nm][1] for p in parts])  # [n, N, K/32] e8m0
            N_ = packed.shape[1]
            w[nm] = fp4_dequant(packed.reshape(n * N_, -1), scale.reshape(n * N_, -1)).view(n, N_, -1)
            assert _bf16_exact(w[nm]), f"layer {layer} slot {le} {nm}: e2m1 x 2^e not bf16-exact"
        del parts
        assert w["w1"].shape[1:] == (I, H) and w["w2"].shape[1:] == (H, I), (w["w1"].shape, w["w2"].shape)
        for nm in NAMES:
            f = self.formats[nm]
            if f == "bf8":
                assert _bfp8_exact(w[nm]), f"layer {layer} slot {le} {nm}: bfloat8_b would round a value (DS41-35)"
                continue
            if f == "bf4_mse":  # (rounded here; ttnn's bfloat4_b packing then holds it exactly)
                q = _bfp4_mse_round(w[nm])
                assert _bf4_mse_lossless(q), f"layer {layer} slot {le} {nm}: bfloat4_b would re-round bfp4_mse"
                d = q - w[nm]
                n_ch = int(torch.count_nonzero(d))
                rel = torch.linalg.vector_norm(d, dim=(-2, -1)) / torch.linalg.vector_norm(
                    w[nm], dim=(-2, -1)
                ).clamp_min(1e-30)
                del d
                w[nm] = q
            else:
                n_ch, rel = _bfp4_change(w[nm])
            changed, total = changed + n_ch, total + w[nm].numel()
            v, i = rel.max(dim=0)
            if float(v) > worst[0]:
                c, r = divmod(int(i), rows)
                worst = (float(v), (int(gtab[c, r, le]), nm))
        w13 = torch.empty(n, 2 * I, H, dtype=torch.bfloat16)
        w13[:, :I] = w.pop("w1")
        w13[:, I:] = w.pop("w3")
        w2 = w.pop("w2").to(torch.bfloat16)
        for k in range(n):
            c, r = divmod(k, rows)
            flat_w[r * cols + c][le] = (w13[k, :I], w13[k, I:], w2[k])
    if total:  # (every bfloat4_b matrix: bfp4 / bfp4_mse all three, bfp8_down4 w2)
        self.bfp4_stats = {
            "layer": layer,
            "impl": self.impl,
            "matrices": ",".join(nm for nm in NAMES if self.formats[nm] != "bf8"),
            "changed": changed,
            "total": total,
            "changed_frac": changed / total,
            "worst_rel": worst[0],
            "worst_matrix": list(worst[1]),
        }
    self._host_s = time.time() - t0
    return flat_w
