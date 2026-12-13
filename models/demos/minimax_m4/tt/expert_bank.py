# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Node-local, parallel-built bank of one MoE layer's 384 routed experts (synthetic m4ref weights).

Why: SyntheticM4Weights.ffn_expert draws each expert single-threaded (~2.3 s/expert, ~15 min per layer), and
M3's MLP calls substate() three times over the expert mapping, each one materializing every expert. A single
layer-vs-ref run therefore regenerated the experts ~4x and hit the 1 h pytest timeout.

The bank holds every expert in HF [out, in] layout (w1 = gate.T [W,H], w3 = up.T [W,H], w2 = down.T [H,W]) in
one raw bf16 file, built once with a process pool and memory-mapped afterwards. Values are bit-identical to
SyntheticM4Weights.ffn_expert (same draws; only transposed), which verify() checks.

M4_SYNTHETIC_DISTINCT_EXPERTS=N (default 0 = all 384): routed expert e reuses expert e % N's draws, the same rule as
decode's SyntheticM4FFN(distinct_experts=N). The bank then holds N experts (~1.75 GB per MoE layer at N=8) and the
full-model runs build in minutes. P/D byte-exactness needs the same N on both sides.
"""

from __future__ import annotations

import os
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import torch
from m4ref import M4Config, SyntheticM4Weights

DEFAULT_ROOT = os.getenv("M4_EXPERT_BANK_ROOT", "/tmp/handrews-m4-prefill/expert_bank")


def distinct_experts() -> int | None:
    """M4_SYNTHETIC_DISTINCT_EXPERTS: N > 0 maps routed expert e to e % N (decode's rule); 0 / unset: all experts."""
    n = int(os.getenv("M4_SYNTHETIC_DISTINCT_EXPERTS", "0"))
    if n < 0:
        raise ValueError("M4_SYNTHETIC_DISTINCT_EXPERTS must be >= 0")
    return n or None


def bank_path(root, seed: int, layer: int, quant: str | None = None, distinct: int | None = None) -> Path:
    d = f"_d{distinct}" if distinct else ""
    return Path(root) / (f"seed{seed}_L{layer}{d}.bf16" if quant is None else f"seed{seed}_L{layer}{d}_q{quant}.bf16")


def _quantize(t: torch.Tensor, quant: str | None) -> torch.Tensor:
    """Host round trip through a block-float tile format, in the logical [K, N] orientation TtRoutedExpert stores
    on device (gate/up [H, W], down [W, H]), so shared exponents fall on the same 16-element groups."""
    if quant is None:
        return t
    import ttnn

    dtype = {"bf4": ttnn.bfloat4_b, "bf8": ttnn.bfloat8_b}[quant]
    return ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT)).bfloat16()


def _n_banked(cfg: M4Config, distinct: int | None) -> int:
    return min(distinct, cfg.n_experts) if distinct else cfg.n_experts


def _numel(cfg: M4Config, distinct: int | None = None) -> int:
    return _n_banked(cfg, distinct) * 3 * cfg.moe_inter * cfg.hidden


def _fill(args):
    path, seed, layer, experts, quant, distinct = args
    if quant is None:
        torch.set_num_threads(1)  # process workers; leave the shared intra-op pool alone under threads
    cfg = M4Config.load()
    w = SyntheticM4Weights(cfg, seed=seed)
    per = cfg.moe_inter * cfg.hidden
    flat = torch.from_file(str(path), shared=True, size=_numel(cfg, distinct), dtype=torch.bfloat16)
    for e in experts:
        gate, up, down = (_quantize(t, quant) for t in w.ffn_expert(layer, "routed_", e))
        base = e * 3 * per
        for i, t in enumerate((gate.T, up.T, down.T)):
            flat[base + i * per : base + (i + 1) * per].view(t.shape).copy_(t)
    return len(experts)


def build(
    cfg: M4Config, seed: int, layer: int, root=DEFAULT_ROOT, workers: int | None = None, quant=None, distinct=None
) -> Path:
    path = bank_path(root, seed, layer, quant, distinct)
    n = _n_banked(cfg, distinct)
    done = path.with_suffix(".done")
    if done.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    nbytes = _numel(cfg, distinct) * 2
    free = shutil.disk_usage(path.parent).free
    if free < nbytes * 1.2:  # ~84 GB per layer: refuse rather than fill a node's /tmp
        raise OSError(
            f"expert bank {path} needs {nbytes / 2**30:.0f} GiB, only {free / 2**30:.0f} GiB free; "
            f"use another root or M4_EXPERT_BANK=0 (generate experts on demand)"
        )
    with open(path, "wb") as f:
        f.truncate(nbytes)
    workers = min(n, workers or max(1, min(48, (os.cpu_count() or 8) - 8)))
    chunks = [list(range(i, n, workers)) for i in range(workers)]
    # Quantized banks round-trip through ttnn, and importing ttnn takes the UMD chip locks: one process may own
    # them, so quantize with threads in this process (torch and ttnn's host conversion release the GIL).
    Pool = ThreadPoolExecutor if quant is not None else ProcessPoolExecutor
    if quant is not None:
        # Open the UMD cluster from this (main) thread: if a pool thread opened it, that thread would own the
        # CHIP_IN_USE robust mutexes and the main thread's unlock at exit aborts with EPERM.
        _quantize(torch.zeros(32, 32, dtype=torch.bfloat16), quant)
    with Pool(workers) as pool:
        done_n = sum(pool.map(_fill, [(path, seed, layer, c, quant, distinct) for c in chunks]))
    assert done_n == n
    done.touch()
    return path


class ExpertBank:
    """Memory-mapped view: hf(e) -> {"w1","w3","w2"} HF-layout views; logical(e) -> (gate [H,W], up, down [W,H])."""

    def __init__(
        self, cfg: M4Config, seed: int, layer: int, root=DEFAULT_ROOT, build_if_missing=True, quant=None, distinct=None
    ):
        self.cfg, self.layer = cfg, layer
        path = bank_path(root, seed, layer, quant, distinct)
        if not path.with_suffix(".done").exists():
            if not build_if_missing:
                raise FileNotFoundError(path)
            build(cfg, seed, layer, root, quant=quant, distinct=distinct)
        W, H = cfg.moe_inter, cfg.hidden
        self.n = _n_banked(cfg, distinct)
        self.t = torch.from_file(str(path), shared=False, size=_numel(cfg, distinct), dtype=torch.bfloat16).view(
            self.n, 3, W * H
        )
        self._shapes = ((W, H), (W, H), (H, W))

    def hf(self, e: int) -> dict:
        e %= self.n  # distinct experts: e reuses e % N (identity when all experts are banked)
        return {k: self.t[e, i].view(s) for i, (k, s) in enumerate(zip(("w1", "w3", "w2"), self._shapes))}

    def logical(self, e: int):
        d = self.hf(e)
        return d["w1"].T, d["w3"].T, d["w2"].T


class BankedSyntheticM4Weights(SyntheticM4Weights):
    """SyntheticM4Weights whose routed experts for `layers` come from an ExpertBank (bit-identical values).

    quant="bf4"/"bf8" instead serves the experts after a host block-float round trip: a reference that carries the
    device's weight quantization, to separate quantization error from kernel error."""

    def __init__(self, cfg: M4Config, seed: int = 51, layers=(), root=DEFAULT_ROOT, quant=None, distinct="env"):
        super().__init__(cfg, seed)
        self.distinct = distinct_experts() if distinct == "env" else distinct
        self.banks = {
            l: ExpertBank(cfg, seed, l, root, quant=quant, distinct=self.distinct) for l in layers if cfg.is_moe(l)
        }

    def ffn_expert(self, layer: int, prefix: str, expert: int = 0):
        if prefix == "routed_" and layer in self.banks:
            return self.banks[layer].logical(expert)
        if prefix == "routed_" and self.distinct:
            expert %= self.distinct
        return super().ffn_expert(layer, prefix, expert)


def verify(cfg: M4Config, seed: int, layer: int, experts=(0, 1, 191, 383), root=DEFAULT_ROOT, distinct=None) -> None:
    bank = ExpertBank(cfg, seed, layer, root, build_if_missing=False, distinct=distinct)
    ref = SyntheticM4Weights(cfg, seed=seed)
    for e in experts:
        for a, b in zip(bank.logical(e), ref.ffn_expert(layer, "routed_", e % distinct if distinct else e)):
            assert torch.equal(a, b), f"bank mismatch L{layer} expert {e}"


if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[4])
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quant", choices=["bf4", "bf8"], default=None)
    ap.add_argument("--distinct", type=int, default=None, help="default: M4_SYNTHETIC_DISTINCT_EXPERTS (0 = all)")
    a = ap.parse_args()
    dist = distinct_experts() if a.distinct is None else (a.distinct or None)
    cfg = M4Config.load()
    for l in a.layers:
        t0 = time.time()
        p = build(cfg, a.seed, l, a.root, a.workers, quant=a.quant, distinct=dist)
        t1 = time.time()
        if a.quant is None:
            verify(cfg, a.seed, l, root=a.root, distinct=dist)
            print(f"L{l}: {p} built in {t1 - t0:.0f}s, verified bit-exact in {time.time() - t1:.0f}s", flush=True)
        else:
            print(f"L{l}: {p} ({a.quant} round trip) built in {t1 - t0:.0f}s", flush=True)
