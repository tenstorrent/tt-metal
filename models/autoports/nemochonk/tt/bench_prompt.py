# SPDX-License-Identifier: Apache-2.0
"""Cold prefill timing with the adapter, real page tables and all decode traces live."""

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

import ttnn

from ..floors import prefill
from ..serving.accuracy import admit, initialize, load
from .cache_size import CacheSize
from .dispatch import ring_option, worker_l1_size
from .prefill import Prefill

COMPONENTS = {
    "M": ("GDP input", "GDP output"),
    "*": ("DSA query/output", "DSA key/value", "indexer", "indexer scores", "attention"),
    "-": ("dense FFN",),
    "E": ("router", "latent input", "latent output", "routed FFN", "shared FFN"),
    "I": (),
    "O": ("LM head",),
}


class PairedPrefill(Prefill):
    """In-process control with identical expert programs, allocations and weights."""

    paired_mode = None

    def __init__(self, model, cache, sizes=None):
        super().__init__(model, cache, sizes)
        n = self.sizes[-1]
        for role, value in sorted(self.exchange._scratch.items()):
            print("workspace", role, hex(value.buffer_address()), flush=True)
        primary = self.bindings[n].programs
        self.gdp_mode = self.paired_mode
        other = self.bind(model, cache, n).programs
        self.gdp_mode = Prefill.gdp_mode
        self.alternate = tuple(
            b if kind == "M" else a for a, b, kind in zip(primary, other, "I" + model.pattern, strict=True)
        )
        assert all(
            a is b for a, b, kind in zip(primary, self.alternate, "I" + model.pattern, strict=True) if kind != "M"
        )

    def warmup(self):
        super().warmup()
        for op in self.alternate:
            op()
        self.rt.sync()


def parts(model, tokens, table, length, progress, suffix=(), repeats=3, *, alternate=False):
    """Execute one more prompt, with synchronization between individual sublayer traces.

    Synchronizations are charged only in the breakdown. A separate uninterrupted
    pass supplies wall times. Capture everything first, then start from row 0.
    """
    g = model.generator
    m = g.model
    p = m.prompt
    rows = min(n for n in p.sizes if n >= min(length, p.sizes[-1]))
    rt = g.runtime
    traces = []
    times = defaultdict(float)
    try:
        ops = p.alternate if alternate else p.bindings[rows].programs
        for op in (*ops, p.head):
            traces.append(rt.capture(op))
        rt.sync()
        rt.put(p.table, g._table(table, 1, 1))
        extend_here = length
        if suffix:
            from .suffix import run as extend

            assert max(suffix) <= rows
            if length + max(suffix) > min(len(tokens), g.max_seq_len):
                # At maximum context, time the last legal full bucket.
                extend_here = length - rows
        for start in range(0, length, rows):
            if suffix and start == extend_here:
                extend(model, table, tokens, start, suffix, repeats)
            end = min(length, start + rows)
            p.inputs(tokens[start:end], start, 0)
            rt.sync()
            for idx, (kind, trace) in enumerate(zip("I" + m.pattern + "O", traces, strict=True)):
                if kind == "O" and end != length:
                    continue
                begin = time.perf_counter()
                rt.replay(trace)
                rt.sync()
                elapsed = time.perf_counter() - begin
                times[kind] += elapsed
                if isinstance(p, PairedPrefill) and kind == "E":
                    # Each E reads two residuals and writes a distinct third.
                    # It does not advance KV or recurrent state.
                    begin = time.perf_counter()
                    for _ in range(repeats):
                        rt.replay(trace)
                    rt.sync()
                    print(
                        "isolated E",
                        p.paired_mode if alternate else p.gdp_mode,
                        idx - 1,
                        round(1e6 * elapsed, 2),
                        round(1e6 * (time.perf_counter() - begin) / repeats, 2),
                        flush=True,
                    )
            if end % progress == 0:
                print("profiled", end, times, flush=True)
        h, _ = rt.read(p.logits, tokens=False, asynchronous=False)
        logits = rt.to_host(h, tokens=False, count=1).float().flatten().clone()
        if suffix and extend_here == length:
            extend(model, table, tokens, length, suffix, repeats)
        return dict(times), logits
    finally:
        for trace in traces:
            rt.release(trace)


def run(model, args, data):
    g = model.generator
    table = (1 + torch.randperm(g.pages - 1, generator=torch.Generator().manual_seed(173), dtype=torch.int32))[None]
    changed = []
    for length in args.lengths:
        ref = None
        trials = []
        for trial in range(args.trials):
            g.runtime.sync()
            begin = time.perf_counter()
            for start in range(0, length, args.chunk):
                end = min(length, start + args.chunk)
                if end == length:
                    y = admit(model, data, table, start, end).float().flatten()
                else:
                    admit(model, data, table, start, end, False)
                    if end % args.progress == 0:
                        g.runtime.sync()
                        print("prefix", end, time.perf_counter() - begin, flush=True)
            g.runtime.sync()
            trials.append(time.perf_counter() - begin)
            assert torch.isfinite(y).all()
            if ref is None:
                ref = y.clone()
            else:
                assert torch.equal(ref, y), (length, (ref - y).abs().max().item())
            model.release_request(0)
            print("prompt", length, "trial", trial, "s", trials[-1], "top", y.argmax().item(), flush=True)
        elapsed = statistics.median(trials)
        floor = prefill(length, index_shards=4 if g.width * 32 >= 32768 and min(Prefill.buckets) >= 128 else 1)
        work = {k: sum(floor[n] for n in names) for k, names in COMPONENTS.items()}
        assert abs(sum(floor.values()) - sum(work.values())) < 1e-8
        row = dict(
            length=length,
            seconds=elapsed,
            tps=length / elapsed,
            fpu=sum(work.values()) / elapsed,
            floors_s=work,
            trials=trials,
        )
        if args.parts:
            assert args.chunk >= max(Prefill.buckets) and args.chunk % max(Prefill.buckets) == 0
            assert length in Prefill.buckets or length % max(Prefill.buckets) == 0
            suffix = args.suffix if length in args.suffix_at else ()
            row["synchronized_s"], profiled = parts(model, data, table, length, args.progress, suffix, args.trials)
            assert torch.equal(profiled, ref), (length, (profiled - ref).abs().max().item())
        if args.paired_mode is not None:
            row["alternate_s"], other = parts(
                model, data, table, length, args.progress, repeats=args.trials, alternate=True
            )
            assert torch.equal(other, ref), (length, (other - ref).abs().max().item())
            print("paired GDP modes identical logits", args.mode, args.paired_mode, flush=True)
        print("result", json.dumps(row), flush=True)
        Path(f"prompt_{length}.json").write_text(json.dumps(row, indent=2) + "\n")
        torch.save(ref, f"last_{length}.pt")
        if args.exact:
            expected = torch.load(args.exact / f"last_{length}.pt", map_location="cpu", weights_only=True)
            delta = (ref - expected).abs()
            print("logits", length, "differences", int(delta.count_nonzero()), "max", float(delta.max()), flush=True)
            if not torch.equal(expected, ref):
                changed.append(length)
    assert not changed, f"Last logits differ for lengths {changed}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--exact", type=Path, help="Check last logits against a prior job")
    p.add_argument("--cache", type=Path)
    p.add_argument("--capacity", type=int, default=16)
    p.add_argument("--lengths", type=int, nargs="+", default=[128, 4096, 32768])
    p.add_argument("--context", type=int)
    p.add_argument("--kv-tokens", type=int)
    p.add_argument("--sizes", type=int, nargs="+", default=Prefill.buckets)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--mode", type=int, default=Prefill.gdp_mode)
    p.add_argument("--paired-mode", type=int, help="In-process GDP control and isolated MoE replays")
    p.add_argument("--trace-bytes", type=int, default=128000000)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--progress", type=int, default=4096)
    p.add_argument("--parts", action="store_true")
    p.add_argument("--suffix", type=int, nargs="+", default=[])
    p.add_argument("--suffix-at", type=int, nargs="+", default=[4096, 32768, 1048576])
    ring_option(p)
    a = p.parse_args()
    if a.suffix and (
        not a.parts or not set(a.suffix).issubset(a.sizes) or not set(a.suffix_at).intersection(a.lengths)
    ):
        p.error("Choose --parts and physical suffix sizes at one or more measured lengths")
    Prefill.buckets = tuple(sorted(a.sizes))
    Prefill.gdp_mode = a.mode
    if a.paired_mode is not None:
        from . import model as model_module

        assert a.parts and a.lengths == [max(a.sizes)] and not a.suffix and a.mode != a.paired_mode
        PairedPrefill.paired_mode = a.paired_mode
        model_module.Prefill = PairedPrefill
    a.context = a.context or max(a.lengths)
    tokens = load(a.folder, "tokens")["input_ids"]
    assert 4 < min(a.lengths) <= max(a.lengths) <= len(tokens) and max(a.lengths) <= a.context
    pool = CacheSize(a.kv_tokens or a.context, a.capacity).slots // 32 - 1
    assert 0 < a.trials and 0 < a.chunk and a.context <= 1048576
    torch.set_num_threads(5)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=a.trace_bytes,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(a.ring_kib),
    )
    try:
        model = initialize(mesh, a.capacity, a.context, a.cache, pool=pool)
        try:
            run(model, a, tokens)
        finally:
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
