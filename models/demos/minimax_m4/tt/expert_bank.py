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
import socket
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import torch
from loguru import logger

from models.demos.minimax_m4.reference.m4ref import M4Config, SyntheticM4Weights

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
    path, seed, layer, experts, quant, distinct, cfg = args
    if quant is None:
        torch.set_num_threads(1)  # process workers; leave the shared intra-op pool alone under threads
    w = SyntheticM4Weights(cfg, seed=seed)  # the caller's config (a shrunk one in host tests), not the default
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
        done_n = sum(pool.map(_fill, [(path, seed, layer, c, quant, distinct, cfg) for c in chunks]))
    assert done_n == n
    done.touch()
    return path


class ExpertBank:
    """Memory-mapped view: hf(e) -> {"w1","w3","w2"} HF-layout views; logical(e) -> (gate [H,W], up, down [W,H])."""

    def __init__(
        self,
        cfg: M4Config,
        seed: int,
        layer: int,
        root=DEFAULT_ROOT,
        build_if_missing=True,
        quant=None,
        distinct=None,
        wait=False,
    ):
        self.cfg, self.layer = cfg, layer
        path = bank_path(root, seed, layer, quant, distinct)
        if wait:  # streaming bank: an external builder writes it; wait for .done, never build or fall back here
            wait_for_bank(path, layer)
        elif not path.with_suffix(".done").exists():
            if not build_if_missing:
                raise FileNotFoundError(path)
            build(cfg, seed, layer, root, quant=quant, distinct=distinct)
        W, H = cfg.moe_inter, cfg.hidden
        self.n = _n_banked(cfg, distinct)
        self.t = torch.from_file(str(path), shared=False, size=_numel(cfg, distinct), dtype=torch.bfloat16).view(
            self.n, 3, W * H
        )
        self._shapes = ((W, H), (W, H), (H, W))

    def close(self):
        self.t = None  # drop the mapping so the streaming builder's delete frees the disk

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

    def __init__(
        self, cfg: M4Config, seed: int = 51, layers=(), root=DEFAULT_ROOT, quant=None, distinct="env", stream=False
    ):
        super().__init__(cfg, seed)
        self.distinct = distinct_experts() if distinct == "env" else distinct
        self.seed, self.root, self.quant, self.stream = seed, root, quant, stream
        moe = [l for l in layers if cfg.is_moe(l)]
        # stream=True: banks are opened lazily (waiting on an external builder's .done) and released by layer_done()
        self.stream_layers = set(moe) if stream else set()
        self.banks = (
            {} if stream else {l: ExpertBank(cfg, seed, l, root, quant=quant, distinct=self.distinct) for l in moe}
        )

    def layer_done(self, layer: int):
        """Streaming bank: this rank has built layer `layer` (its tilized wcache is on disk). Release the mapping and
        record a .used.<host>.r<rank> marker; the builder deletes the bank file once the wcache layer is complete and
        every expected rank has recorded one."""
        if layer not in self.stream_layers:
            return
        bank = self.banks.pop(layer, None)
        if bank is not None:
            bank.close()
        p = bank_path(self.root, self.seed, layer, self.quant, self.distinct)
        used_marker(p, rank_tag()).write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        logger.info(f"[expert bank] stream: rank {rank_tag()} done with L{layer} (bank released, used marker written)")

    def ffn_expert(self, layer: int, prefix: str, expert: int = 0):
        if prefix == "routed_" and layer in self.stream_layers:
            if layer not in self.banks:
                self.banks[layer] = ExpertBank(
                    self.cfg, self.seed, layer, self.root, quant=self.quant, distinct=self.distinct, wait=True
                )
            return self.banks[layer].logical(expert)
        if prefix == "routed_" and layer in self.banks:
            return self.banks[layer].logical(expert)
        if prefix == "routed_" and self.distinct:
            expert %= self.distinct
        return super().ffn_expert(layer, prefix, expert)


# ---------------------------------------------------------------------------------------------------------------
# Streaming bank (N=0 full-model start): the all-experts bank is ~84.5 GB per MoE layer and does not fit on /scratch
# next to the tilized weight caches, but each layer is only needed until its rank has written that layer's wcache.
# An external per-host builder (stream(), `--stream`) builds layers in consumption order inside a disk window and
# deletes a layer only when (a) the layer's wcache is complete (WCACHE_MARKER, written by the runtime after the layer
# is built) AND (b) every rank using it has written its .used marker. Ranks wait on .done (never build, never fall
# back to on-demand draws); the wait is logged loudly. A builder crash writes STREAM_FAILED, which waiting ranks raise.
# ---------------------------------------------------------------------------------------------------------------
WCACHE_MARKER = ".complete"
STREAM_FAILED = "STREAM_FAILED"


def rank_tag() -> str:
    r = os.environ.get("OMPI_COMM_WORLD_RANK") or os.environ.get("PMIX_RANK") or f"pid{os.getpid()}"
    return f"{socket.gethostname()}.r{r}"


def used_marker(path: Path, tag: str) -> Path:
    return path.with_name(f"{path.name}.used.{tag}")


def wcache_layer_complete(layer_dir) -> bool:
    return layer_dir is not None and (Path(layer_dir) / WCACHE_MARKER).exists()


def mark_wcache_layer_complete(layer_dir) -> None:
    d = Path(layer_dir)
    if not d.is_dir() or (d / WCACHE_MARKER).exists():
        return
    tmp = d / f"{WCACHE_MARKER}.{os.getpid()}.tmp"
    tmp.write_text(f"{rank_tag()} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    tmp.rename(d / WCACHE_MARKER)


def wait_for_bank(path: Path, layer: int, poll: float = 5.0, log_every: float = 60.0) -> None:
    done = path.with_suffix(".done")
    failed = path.parent / STREAM_FAILED
    t0 = last = time.time()
    waited = False
    while not done.exists():
        if failed.exists():
            raise RuntimeError(
                f"[expert bank] STREAMING BUILDER FAILED ({failed}: {failed.read_text().strip()}); "
                f"rank {rank_tag()} cannot get L{layer}"
            )
        if not waited or time.time() - last >= log_every:
            logger.warning(
                f"[expert bank] RANK WAITING on streaming builder for L{layer}: {done} missing after "
                f"{time.time() - t0:.0f}s (no on-demand fallback; waiting)"
            )
            last, waited = time.time(), True
        time.sleep(poll)
    if waited:
        logger.warning(f"[expert bank] L{layer} bank ready after waiting {time.time() - t0:.0f}s on the builder")


def stream(
    cfg: M4Config,
    seed: int,
    layers,
    root,
    wcache_dir,
    users: int = 1,
    headroom_gb: float = 200.0,
    wcache_gb: float = 23.0,
    poll: float = 15.0,
    workers=None,
    stop_file=None,
    log=print,
    cache_only=False,
) -> None:
    """Per-host streaming builder. `layers` in consumption order (round-robin over this host's ranks)."""
    G = 2**30
    root, wcache_dir = Path(root), Path(wcache_dir)
    root.mkdir(parents=True, exist_ok=True)
    nbytes = _numel(cfg, None) * 2
    layers = [l for l in layers if cfg.is_moe(l)]
    stamp = lambda: time.strftime("%H:%M:%SZ", time.gmtime())  # noqa: E731
    stop = (lambda: Path(stop_file).exists()) if stop_file else (lambda: False)
    cached = lambda l: wcache_layer_complete(wcache_dir / f"layer{l}")  # noqa: E731
    live = [l for l in layers if bank_path(root, seed, l).with_suffix(".done").exists()]  # adopt pre-built banks
    deleted = []

    def reap():
        for l in list(live):
            p = bank_path(root, seed, l)
            used = sorted(q.name.split(".used.", 1)[1] for q in p.parent.glob(p.name + ".used.*"))
            if cached(l) and len(used) >= users:
                p.with_suffix(".done").unlink(missing_ok=True)
                p.unlink(missing_ok=True)
                for q in p.parent.glob(p.name + ".used.*"):
                    q.unlink(missing_ok=True)
                live.remove(l)
                deleted.append(l)
                log(
                    f"{stamp()} DELETED bank L{l} (wcache complete, used by {used}); "
                    f"free {shutil.disk_usage(root).free / G:.0f} GiB, window {live}"
                )

    log(
        f"{stamp()} stream builder: layers {layers}, users/layer {users}, headroom {headroom_gb} GB, "
        f"wcache {wcache_gb} GB/layer reserved, adopted {live}, wcache {wcache_dir}"
    )
    try:
        for l in layers:
            p = bank_path(root, seed, l)
            if p.with_suffix(".done").exists():
                continue
            if cached(l) and cache_only:  # only with M4_WCACHE_CACHE_ONLY=1 ranks (verified bit-identical first)
                log(f"{stamp()} skip L{l}: wcache already complete (rank runs cache-only)")
                continue
            if p.exists():
                p.unlink()  # partial file from an interrupted build
            t_wait, last = time.time(), 0.0
            while True:
                reap()
                free = shutil.disk_usage(root).free
                growth = wcache_gb * G * sum(1 for x in layers if not cached(x))
                need = nbytes + headroom_gb * G + growth
                if free >= need:
                    break
                if stop():
                    log(f"{stamp()} stop file seen while waiting for disk; exiting")
                    return
                if time.time() - last >= 60:
                    log(
                        f"{stamp()} BUILDER WAITING for disk before L{l}: free {free / G:.0f} GiB < need "
                        f"{need / G:.0f} GiB (bank {nbytes / G:.0f} + headroom {headroom_gb:.0f} + wcache growth "
                        f"{growth / G:.0f}); window {live}, waited {time.time() - t_wait:.0f}s"
                    )
                    last = time.time()
                time.sleep(poll)
            t0 = time.time()
            build(cfg, seed, l, root, workers)
            t1 = time.time()
            verify(cfg, seed, l, root=root)
            live.append(l)
            log(
                f"{stamp()} BUILT L{l} in {t1 - t0:.0f}s, verified in {time.time() - t1:.0f}s; window {live}, "
                f"free {shutil.disk_usage(root).free / G:.0f} GiB"
            )
        log(f"{stamp()} all banks built; reaping until the window drains")
        last = 0.0
        while live and not stop():
            reap()
            if live and time.time() - last >= 300:
                log(f"{stamp()} window {live} waiting on wcache markers / rank used markers")
                last = time.time()
            time.sleep(poll)
        log(f"{stamp()} stream builder DONE: deleted {deleted}, remaining {live}")
    except BaseException as e:
        (root / STREAM_FAILED).write_text(f"{stamp()} {type(e).__name__}: {e}\n")
        log(f"{stamp()} STREAM BUILDER FAILED: {type(e).__name__}: {e}")
        raise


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
    ap.add_argument("--stream", action="store_true", help="streaming builder (N=0): --layers in consumption order")
    ap.add_argument(
        "--wcache-dir",
        default=None,
        help="stream: <PREFILL_TTNN_CACHE>/minimax_m4_<src>_<layout>_<sp>x<tp> (adapter weight_cache_key)",
    )
    ap.add_argument("--users", type=int, default=1, help="stream: ranks that must mark a layer used before delete")
    ap.add_argument("--headroom-gb", type=float, default=200.0)
    ap.add_argument("--wcache-gb", type=float, default=23.0, help="stream: disk reserved per not-yet-cached layer")
    ap.add_argument("--stop-file", default=None)
    ap.add_argument(
        "--cache-only",
        action="store_true",
        help="stream: skip layers whose wcache is complete "
        "(ranks run M4_WCACHE_CACHE_ONLY=1); default rebuilds them so restarts read the bank",
    )
    a = ap.parse_args()
    if a.stream:
        assert a.wcache_dir and a.quant is None and not (a.distinct or distinct_experts()), "stream: N=0 bf16 only"
        stream(
            M4Config.load(),
            a.seed,
            a.layers,
            a.root,
            a.wcache_dir,
            users=a.users,
            headroom_gb=a.headroom_gb,
            wcache_gb=a.wcache_gb,
            workers=a.workers,
            stop_file=a.stop_file,
            log=lambda m: print(m, flush=True),
            cache_only=a.cache_only,
        )
        raise SystemExit(0)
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
