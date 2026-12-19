# SPDX-License-Identifier: Apache-2.0
"""Cold prefill timing with the adapter, real page tables and all decode traces live."""

import argparse
import json
import os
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
from .page_order import check_order, cold_table
from .prefill import Prefill

COMPONENTS = {
    "M": ("GDP input", "GDP output", "GDP recurrence"),
    "*": ("DSA query/output", "DSA key/value", "indexer", "indexer scores", "attention"),
    "-": ("dense FFN",),
    "E": ("router", "latent input", "latent output", "routed FFN", "shared FFN"),
    "I": (),
    "O": ("LM head",),
}


class PairedPrefill(Prefill):
    """Change one stage while sharing all other programs, allocations and weights."""

    paired_mode = None
    paired_transport = None
    paired_adjacent = None
    paired_expert = None
    vc_readback = False

    def bind(self, model, cache, rows):
        if self.vc_readback and rows == self.sizes[-1] and not hasattr(self.exchange, "vc_readback"):
            self.exchange.vc_readback = self.rt.zeros(1, 48 * 8)
        return super().bind(model, cache, rows)

    def log_channels(self, mode, layer, previous, phase):
        # Bank-major lanes 0..2, 24 up workers then 24 down workers.
        dst = self.exchange.vc_readback
        ticks = torch.stack([ttnn.to_torch(t).view(torch.int32).reshape(48, 8) for t in ttnn.get_device_tensors(dst)])
        assert (ticks[:, :, 0] == 0x51500000 + torch.arange(48)).all()
        fields = ("entry", "before", "active", "restored")
        vcs = (ticks[:, :, 1:5] >> 13) & 3
        expected = ticks[:, :, 5]
        if (expected != 4).any():
            assert torch.equal(vcs[:, :, 2], expected)
            assert torch.equal(ticks[:, :, 2], ticks[:, :, 4])
        result = {}
        for name, values in zip(fields, vcs.unbind(2), strict=True):
            ranks = ["".join(map(str, rank)) for rank in values.tolist()]
            result[name] = ranks[0] if len(set(ranks)) == 1 else ranks
        print("expert channels", mode, layer, previous, phase, json.dumps(result), flush=True)
        # Reject missing writes on the next pass, including isolated repeats.
        self.rt.put(dst, torch.zeros(1, 48 * 8, dtype=torch.int32))
        self.rt.sync()

    def __init__(self, model, cache, sizes=None):
        super().__init__(model, cache, sizes)
        n = self.sizes[-1]
        for role, value in sorted(self.exchange._scratch.items()):
            print("workspace", role, hex(value.buffer_address()), flush=True)
        primary = self.bindings[n].programs
        if self.paired_adjacent:
            from unittest.mock import patch

            from .dsa.prefill.stage import DSA

            assert (
                n == 4096
                and self.standard_dsa
                and self.four_scatter
                and self.retain_down
                and self.tiled_up
                and self.join_first
            )
            assert not (self.extended_scan or self.exchange.precise or DSA.adjacent_schedule)
            with patch.object(DSA, "adjacent_schedule", self.paired_adjacent):
                other = self.bind(model, cache, n).programs
            self.alternate = tuple(
                b if kind == "*" else a for a, b, kind in zip(primary, other, "I" + model.pattern, strict=True)
            )
            changed = [(a, b) for a, b in zip(primary, self.alternate, strict=True) if a is not b]
            assert len(changed) == 8 and all(a.overlaps == b.overlaps == 10 for a, b in changed)
            return
        if self.paired_expert:
            from .compare_prompt import paired_experts
            from .moe.prompt.front import Prompt

            self.alternate = paired_experts(Prompt, model, self, self.paired_expert)
            return
        if self.paired_transport:
            assert self.rolling_gdp and n == 4096
            if self.paired_transport == "wave64":
                assert self.tp_4096 == "direct8lead8"
            elif self.paired_transport.startswith("wave64_lag_compact_x24_"):
                assert self.tp_4096 == "wave64_lag_compact_x24" and self.paired_transport in self.wave64_trials
            elif self.paired_transport in self.wave64_trials:
                assert self.tp_4096 == "wave64"
            else:
                assert self.tp_4096 == "control"
            self.tp_4096 = self.paired_transport
        else:
            self.gdp_mode = self.paired_mode
        other = self.bind(model, cache, n).programs
        self.gdp_mode = Prefill.gdp_mode
        self.tp_4096 = Prefill.tp_4096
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


def parts(
    model, tokens, table, length, progress, suffix=(), repeats=3, *, alternate=False, experts=False, record_dsa=()
):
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
    trials = []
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
                if kind == "*" and end in record_dsa:
                    from .dsa.prefill.capture import save_native

                    save_native(g, table, end, idx - 1)
                if experts and kind == "E":
                    from .compare_prompt import check

                    trials.append(check(p, m, idx - 1, trace, repeats))
                if isinstance(p, PairedPrefill) and p.paired_transport and kind == "M":
                    print(
                        "GDP timing",
                        idx - 1,
                        p.paired_transport if alternate else "control",
                        round(1e6 * elapsed, 3),
                        flush=True,
                    )
                if isinstance(p, PairedPrefill) and p.paired_adjacent and kind == "*":
                    print(
                        "DSA timing",
                        idx - 1,
                        p.paired_adjacent if alternate else "control",
                        round(1e6 * elapsed, 3),
                        flush=True,
                    )
                if isinstance(p, PairedPrefill) and not p.paired_adjacent and kind == "E":
                    mode = p.paired_mode if alternate else p.gdp_mode
                    if p.paired_expert:
                        mode = p.paired_expert if alternate else os.environ["NEMO_EXPERT_READ"]
                    if p.vc_readback:
                        p.log_channels(mode, idx - 1, m.pattern[idx - 2], "first")
                    # Each E reads two residuals and writes a distinct third.
                    # It does not advance KV or recurrent state.
                    begin = time.perf_counter()
                    for _ in range(repeats):
                        rt.replay(trace)
                    rt.sync()
                    print(
                        "isolated E",
                        mode,
                        idx - 1,
                        round(1e6 * elapsed, 2),
                        round(1e6 * (time.perf_counter() - begin) / repeats, 2),
                        flush=True,
                    )
                    if p.vc_readback:
                        p.log_channels(mode, idx - 1, m.pattern[idx - 2], "repeat")
            if end % progress == 0:
                print("profiled", end, times, flush=True)
        h, _ = rt.read(p.logits, tokens=False, asynchronous=False)
        logits = rt.to_host(h, tokens=False, count=1).float().flatten().clone()
        if suffix and extend_here == length:
            extend(model, table, tokens, length, suffix, repeats)
        if experts:
            assert len(trials) == 28
            totals = {k: sum(row[k] for row in trials) for k in trials[0]}
            print("expert totals", json.dumps(totals), flush=True)
            Path("experts.json").write_text(json.dumps(dict(seconds=totals, layers=trials), indent=2) + "\n")
        return dict(times), logits
    finally:
        for trace in traces:
            rt.release(trace)


def recurrent_snapshot(model):
    """Read all convolution history and FP32 recurrent state at the live slot."""
    snapshot = {}
    for idx, kind in enumerate(model.generator.model.pattern):
        if kind != "M":
            continue
        for buf, width in zip(model.cache[idx], (2112, 8192), strict=True):
            local = ttnn.get_device_tensors(buf)
            assert len(local) == 4
            for rank, t in enumerate(local):
                values = ttnn.to_torch(t).reshape(-1, 6, width)[0]
                assert torch.isfinite(values).all(), (idx, rank, width)
                snapshot[idx, rank, width] = values.contiguous().view(torch.uint8).clone()
    assert len(snapshot) == 32 * 4 * 2
    return snapshot


def run(model, args, data):
    g = model.generator
    table = cold_table(g.pages, linear=args.linear_pages)
    print("Scheduler pages", "linear" if args.linear_pages else "shuffled", "mapping", g.page_order, flush=True)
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
            recurrence_s=floor["GDP recurrence"],
            trials=trials,
        )
        row.update(linear_pages=args.linear_pages, page_order=g.page_order)
        if args.parts:
            assert args.chunk >= max(Prefill.buckets) and args.chunk % max(Prefill.buckets) == 0
            assert length in Prefill.buckets or length % max(Prefill.buckets) == 0
            suffix = args.suffix if length in args.suffix_at else ()
            row["synchronized_s"], profiled = parts(
                model,
                data,
                table,
                length,
                args.progress,
                suffix,
                args.trials,
                experts=args.compare_experts or args.compare_short or args.compare_medium,
                record_dsa=args.record_dsa,
            )
            assert torch.equal(profiled, ref), (length, (profiled - ref).abs().max().item())
        if args.paired_mode is not None or args.paired_transport or args.paired_expert or args.paired_adjacent:
            expected = recurrent_snapshot(model)
            row["alternate_s"], other = parts(
                model, data, table, length, args.progress, repeats=args.trials, alternate=True
            )
            assert torch.equal(other, ref), (length, (other - ref).abs().max().item())
            candidate = recurrent_snapshot(model)
            for key, values in expected.items():
                assert torch.equal(candidate[key], values), ("recurrent state differs", key)
            print("paired GDP exact history and state bytes", sum(x.numel() for x in expected.values()), flush=True)
            if args.paired_adjacent:
                print("paired DSA identical logits", args.paired_adjacent, flush=True)
            elif args.paired_expert:
                print("paired expert identical logits", os.environ["NEMO_EXPERT_READ"], args.paired_expert, flush=True)
            else:
                print(
                    "paired GDP modes identical logits",
                    args.mode,
                    args.paired_transport or args.paired_mode,
                    flush=True,
                )
            if args.paired_transport or args.paired_expert or args.paired_adjacent:
                # Cold zero-origin inputs replace all recurrent state. Repeat in
                # reverse order and reject any nonrepeatable state or output.
                for alternate in (True, False):
                    timings, logits = parts(model, data, table, length, args.progress, repeats=1, alternate=alternate)
                    assert torch.equal(logits, ref)
                    again = recurrent_snapshot(model)
                    for key, values in expected.items():
                        assert torch.equal(again[key], values), ("nonrepeatable GDP state", key)
                    print("paired GDP replay", alternate, dict(timings), flush=True)
                if args.cold_pairs:
                    from .compare_prompt import uninterrupted

                    def request():
                        return admit(model, data, table, 0, length).float().flatten()

                    def verify(actual, check_state):
                        assert torch.equal(actual, ref)
                        if check_state:
                            state = recurrent_snapshot(model)
                            assert state.keys() == expected.keys()
                            for key, values in expected.items():
                                assert torch.equal(state[key], values), ("state differs after full prompt", key)
                        model.release_request(0)

                    pairs = uninterrupted(g.model.prompt, length, request, verify, args.cold_pairs)
                    row["cold_pairs_s"] = pairs
                    savings = [a - b for a, b in pairs]
                    print(
                        "paired cold savings ms",
                        1000 * statistics.mean(savings),
                        1000 * statistics.median(savings),
                        "wins",
                        sum(x > 0 for x in savings),
                        "of",
                        len(pairs),
                        flush=True,
                    )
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
    p.add_argument(
        "--layer-check", action="store_true", help="Check each bound layer against isolated reference inputs"
    )
    p.add_argument("--exact", type=Path, help="Check last logits against a prior job")
    p.add_argument("--cache", type=Path)
    p.add_argument("--capacity", type=int, default=16)
    p.add_argument("--lengths", type=int, nargs="+", default=[128, 4096, 32768])
    p.add_argument("--context", type=int)
    p.add_argument("--linear-pages", action="store_true", help="Use ascending scheduler pages before NEMO_PAGE_ORDER")
    p.add_argument("--kv-tokens", type=int)
    p.add_argument("--sizes", type=int, nargs="+", default=Prefill.buckets)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--mode", type=int, default=Prefill.gdp_mode)
    p.add_argument(
        "--vc-readback", action="store_true", help="Inspect incoming and active expert read channels in paired runs"
    )
    p.add_argument(
        "--short-depth",
        type=int,
        choices=(4, 8, 12, 32, 33, 34),
        help="Check paired T128 GDP projections before capture",
    )
    from .gdp.mixer import ProjectionPair

    p.add_argument("--short-pipeline", choices=ProjectionPair.short_pipelines, default="control")
    p.add_argument("--compare-fourth", action="store_true", help="Pair the T128 projection with fourth-stream experts")
    from .read_channels import available

    p.add_argument(
        "--paired-expert", choices=tuple(available()), help="Swap only the T4096 routed schedule for paired cold traces"
    )
    from .dsa.prefill.stage import DSA

    p.add_argument(
        "--short-dsa",
        nargs="+",
        choices=("pipe-kv", "row-exp", "dense-pages", "hold-kv", "quick-local"),
        help="Enable individual standard T4096 attention changes in a full worker measurement",
    )
    p.add_argument("--paired-adjacent", choices=DSA.adjacent_choices, help="Compare T4096 adjacent DSA projections")
    p.add_argument("--paired-mode", type=int, help="In-process GDP control and isolated MoE replays")
    p.add_argument(
        "--paired-transport",
        choices=("direct8lead8", "lead8", "direct8", *Prefill.wave64_trials),
        help="Compare T4096 GDP transport against rolling projections",
    )
    p.add_argument("--cold-pairs", type=int, default=0, help="Compare uninterrupted cold traces in both orders")
    p.add_argument("--trace-bytes", type=int, default=128000000)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--progress", type=int, default=4096)
    p.add_argument("--parts", action="store_true")
    p.add_argument(
        "--record-dsa",
        type=int,
        nargs="+",
        default=[],
        help="Save the final 512 rows at these chunk ends in a BF16 million-token profile",
    )
    p.add_argument(
        "--compare-pipeline", action="store_true", help="Compare T4096 expert packing, tilization and lane reuse"
    )
    p.add_argument(
        "--compare-hidden",
        nargs="?",
        choices=(
            "base",
            "transfer",
            "tagged",
            "prefix",
            "join",
            "drain",
            "odd",
            "replica",
            "peers",
            "stream",
            "fanout",
            "sum",
            "product",
            "gather",
            "tiler",
            "residual",
            "half",
            "triple",
            "partial",
            "rank",
            "planes",
            "window",
            "team",
            "low",
            "ready",
            "paths",
            "columns",
            "cast",
        ),
        const="base",
        help="Compare T4096 shared W1-W2 handoff and PACK or expansion transfers",
    )
    p.add_argument(
        "--compare-short",
        nargs="?",
        const="all",
        choices=(
            "all",
            "channels",
            "panels",
            "active",
            "delivery",
            "scores",
            "hold",
            "flow",
            "pulse",
            "planes",
            "carry",
            "packets",
        ),
        help="Compare T128 planner, W1 lag, PACK and response channels",
    )
    p.add_argument("--compare-medium", action="store_true", help="Compare T1024 or T2048 split expert programs")
    p.add_argument("--compare-channels", action="store_true", help="Include targeted response channels on T4096")
    p.add_argument("--compare-experts", action="store_true", help="Compare exact T4096 split expert programs in place")
    p.add_argument("--suffix", type=int, nargs="+", default=[])
    p.add_argument("--suffix-at", type=int, nargs="+", default=[4096, 32768, 1048576])
    ring_option(p)
    a = p.parse_args()
    if a.short_dsa and os.getenv("NEMO_WINDOW_KV"):
        p.error("Select only one of --window-kv and --short-dsa")
    if a.short_dsa:
        if not (
            a.capacity == 16
            and max(a.sizes) == a.chunk == 4096
            and 32768 <= (a.context or max(a.lengths)) < 262144
            and Prefill.standard_dsa
            and os.getenv("NEMO_EXTENDED_SCAN") != "1"
            and os.getenv("NEMO_EARLY_EXPERTS") == "1"
            and os.getenv("NEMO_PROMPT_PRECISION", "standard") == "standard"
            and any(n >= 4096 for n in a.lengths)
        ):
            p.error("--short-dsa requires a standard 16-user T4096 worker with --early-experts")
        if "quick-local" in a.short_dsa and "pipe-kv" not in a.short_dsa:
            p.error("quick-local requires pipe-kv")
        for option in a.short_dsa:
            name = option.replace("-", "_")
            assert hasattr(DSA, name), option
            setattr(DSA, name, True)
        print("short DSA", a.short_dsa, flush=True)
    if a.short_pipeline != "control" and (a.short_depth != 8 or a.compare_fourth):
        p.error("--short-pipeline requires --short-depth 8 without --compare-fourth")
    if a.compare_fourth and (a.short_depth is None or os.getenv("NEMO_SHORT_FOURTH") == "1"):
        p.error("--compare-fourth requires --short-depth with three expert streams in the control")
    if a.short_depth is not None and not (
        a.lengths == [128]
        and 128 in a.sizes
        and not a.suffix
        and a.trials >= 3
        and a.paired_mode is None
        and os.getenv("NEMO_SHADOW_V") == "1"
        and os.getenv("NEMO_DUAL") == "1"
    ):
        p.error("--short-depth requires mixed GDP, split experts and T128 with at least three trials")
    if a.record_dsa and not (
        a.parts
        and not a.compare_experts
        and a.paired_mode is None
        and len(a.lengths) == 1
        and a.capacity == 1
        and a.context == 1048576
        and a.chunk == max(a.sizes) == 4096
        and os.getenv("NEMO_BF16_MILLION") == "1"
        and all(4096 <= end <= a.lengths[0] and end % 4096 == 0 for end in a.record_dsa)
        and len(set(a.record_dsa)) == len(a.record_dsa)
    ):
        p.error(
            "--record-dsa requires full 4096-row chunk boundaries on a single BF16 million-context profile with --parts"
        )
    if a.compare_hidden and (
        a.compare_pipeline or a.compare_channels or not a.compare_experts or os.getenv("NEMO_LOCAL_PLANS") != "1"
    ):
        p.error("--compare-hidden needs --compare-experts and --local-plans without other comparisons")
    if a.compare_pipeline and (a.compare_channels or not a.compare_experts or os.getenv("NEMO_LOCAL_PLANS") != "1"):
        p.error("--compare-pipeline needs --compare-experts and --local-plans without --compare-channels")
    if a.compare_channels and not (a.compare_experts and os.getenv("NEMO_LOCAL_PLANS") == "1"):
        p.error("--compare-channels needs --compare-experts and --local-plans")
    if a.compare_medium and not (
        a.parts
        and not (a.compare_experts or a.compare_short or a.suffix or a.record_dsa or a.short_depth)
        and a.paired_mode is None
        and not (a.paired_transport or a.paired_expert)
        and a.lengths in ([1024], [2048])
        and a.lengths[0] in a.sizes
        and max(a.sizes) == 4096
        and a.trials >= 2
        and os.getenv("NEMO_DUAL") == os.getenv("NEMO_LOCAL_PLANS") == "1"
        and not os.getenv("NEMO_EXPERT_READ")
        and not os.getenv(f"NEMO_EXPERT_READ_{a.lengths[0]}")
    ):
        p.error("--compare-medium needs --parts at T1024 or T2048, --dual, --local-plans and two or more trials")
    if a.compare_short and not (
        a.parts
        and not (a.compare_experts or a.suffix or a.record_dsa or a.short_depth)
        and a.paired_mode is None
        and a.lengths == [128]
        and 128 in a.sizes
        and max(a.sizes) == 4096
        and a.trials >= 2
    ):
        p.error("--compare-short requires unpaired --parts --lengths 128 with 128/4096 buckets and at least two trials")
    if a.compare_experts and not (
        a.parts
        and not a.suffix
        and a.paired_mode is None
        and a.lengths == [4096]
        and max(a.sizes) == 4096
        and a.trials >= 2
    ):
        p.error(
            "--compare-experts requires --parts --lengths 4096, a 4096-row bucket and at least two trials, without suffix or paired GDP"
        )
    if a.suffix and (
        not a.parts or not set(a.suffix).issubset(a.sizes) or not set(a.suffix_at).intersection(a.lengths)
    ):
        p.error("Choose --parts and physical suffix sizes at one or more measured lengths")
    Prefill.buckets = tuple(sorted(a.sizes))
    Prefill.gdp_mode = a.mode
    if a.vc_readback and (a.paired_mode is None or max(a.sizes) < 512):
        p.error("--vc-readback requires --paired-mode and at least 512 rows")
    if a.paired_mode is not None:
        from . import model as model_module

        assert a.parts and a.lengths == [max(a.sizes)] and not a.suffix and a.mode != a.paired_mode
        PairedPrefill.paired_mode = a.paired_mode
        PairedPrefill.vc_readback = a.vc_readback
        model_module.Prefill = PairedPrefill
    if a.paired_adjacent and (
        a.paired_transport
        or a.paired_expert
        or not a.cold_pairs
        or not 32768 <= (a.context or max(a.lengths)) < 262144
        or os.getenv("NEMO_EXTENDED_SCAN") == "1"
        or os.getenv("NEMO_PROMPT_PRECISION", "standard") != "standard"
        or any(os.getenv("NEMO_" + name) != "1" for name in ("FOUR_SCATTER", "RETAIN_DOWN", "TILED_UP", "JOIN_FIRST"))
    ):
        p.error(
            "--paired-adjacent requires --cold-pairs with standard DSA, --four-scatter --retain-down --tiled-up --join-first"
        )
    if a.cold_pairs and (
        not (a.paired_transport or a.paired_expert or a.paired_adjacent) or a.cold_pairs < 2 or a.cold_pairs % 2
    ):
        p.error("--cold-pairs needs a transport, expert or DSA pair and a positive even count")
    if a.paired_expert and (
        a.paired_transport
        or not a.cold_pairs
        or not os.getenv("NEMO_EXPERT_READ")
        or os.getenv("NEMO_LOCAL_PLANS") != "1"
    ):
        p.error("--paired-expert needs one --expert-read control, --local-plans and --cold-pairs")
    if a.paired_transport or a.paired_expert or a.paired_adjacent:
        from . import model as model_module

        if not (
            a.parts
            and a.lengths == [4096]
            and max(a.sizes) == 4096
            and not a.suffix
            and os.getenv("NEMO_ROLLING_GDP") == "1"
            and a.paired_mode is None
            and not a.layer_check
            and not (a.compare_experts or a.record_dsa or a.short_depth or a.compare_short)
        ):
            p.error("Paired trace comparison requires unpaired --parts at T4096 with rolling GDP")
        PairedPrefill.paired_expert = a.paired_expert
        PairedPrefill.paired_adjacent = a.paired_adjacent
        PairedPrefill.paired_transport = a.paired_transport
        model_module.Prefill = PairedPrefill
    a.context = a.context or max(a.lengths)
    check_order(os.getenv("NEMO_PAGE_ORDER"), a.capacity, a.context)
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
        if a.record_dsa:
            from .dsa import prefill as sparse

            # Separate stream of the normalized key rows before paged writes.
            # This diagnostic tensor must predate trace capture.
            sparse.record_keys = ttnn.empty(
                (512, 128),
                device=mesh,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        def prepare(adapter):
            model = adapter.generator.model
            if a.suffix:
                from .prefix.state import StateStore

                model.prompt.suffix_store = StateStore(mesh, adapter.cache, 1)
            if a.short_depth is not None:
                from .short_projection import compare

                compare(
                    adapter,
                    tokens[:128],
                    a.short_depth,
                    a.trials,
                    recurrent_snapshot,
                    fourth=a.compare_fourth,
                    pipeline=a.short_pipeline,
                )
            if a.compare_experts or a.compare_short or a.compare_medium:
                from .compare_prompt import prepare_experts

                prepare_experts(
                    model.prompt,
                    model,
                    channels=a.compare_channels,
                    pipeline=a.compare_pipeline,
                    short=a.compare_short,
                    medium=a.lengths[0] if a.compare_medium else 0,
                    hidden=a.compare_hidden,
                )
            adapter.generator.runtime.sync()

        model = initialize(
            mesh,
            a.capacity,
            a.context,
            a.cache,
            pool=pool,
            before_capture=(
                prepare
                if a.suffix or a.compare_experts or a.compare_short or a.compare_medium or a.short_depth
                else None
            ),
        )
        try:
            if a.layer_check:
                from .check_layers import check

                check(model, a.folder, tokens, a.lengths)
            else:
                run(model, a, tokens)
        finally:
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
