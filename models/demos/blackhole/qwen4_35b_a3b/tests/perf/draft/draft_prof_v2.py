# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E profiling window (one chip, one tp rank): WHERE do the 4.41 ms of the traced G-E2 round go (180 programs = 24.5 us each; the model said 12)?

Modes (``--mode``), all on ONE rank of the real draft shard (random embed / lm_head tables: values do not change a program's time), B = 4, K = 7, the G-E2 round (``draft_ge2.py``'s)
  ablate     NO profiler.  (1) SUBSET TRACES: the whole round, D5, D6 with 1 / 2 / 3 / 5 layers, the selector, each captured as its own trace and replayed back to back (ms per replay): D6 per layer =
             (L5 - L1) / 4, D6 fixed = L1 - per layer; (2) MICRO TRACES: every op class of the round at its real shape, ``--reps`` back-to-back copies in one trace -> us per PROGRAM in a trace (device time
             + dispatch gap), with the round's count of that class: ``predicted = sum(count x us)`` against the measured round says whether the per-program times explain the 4.41 ms; (3) the custom ops
             (dyn_conv, draft_ring, head_shuffle) at 8 / 16 / 32 / 64 / all cores (per-core unique runtime args are dispatched core by core: fewer cores may be FASTER for tiny ops).
  prof       TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1.  ONE EAGER round, a ``ReadDeviceProfiler`` after every segment (D5, the stretches of D6 between
             two all-reduce yields, the selector): per PROGRAM kernel_ns / fw_ns / start / end / cores + its name (graph capture; custom ops by kernel file).  Eager dispatch gaps are the host's: only the
             kernel durations count.  The sum of kernel_ns is the floor of the traced round; traced - sum = dispatch / op-to-op gaps.
  traceprof  as prof, then ONE traced replay with TT_METAL_TRACE_PROFILER=1 (profiler support with traces is work in progress: one replay only): per-program start / end inside the trace = the REAL gaps.
             Reported only if the program count equals the eager one; failure is reported, not fatal.
  report     ``--report FILE`` (the jsonl of prof / traceprof, or the json of ablate): the tables, host only.

    bin/chips.sh run ke_prof -- env TT_VISIBLE_DEVICES=<c> TT_MESH_GRAPH_DESC_PATH=<p150> python <this file> --mode ablate --label L        (ke_prof_window.sh does all of it)
    python <this file> --tiny --mode ablate --no-trace --reps 2        # plumbing on the simulator (times meaningless); --tiny --mode prof --names-only: graph-capture names only
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
G0 = "/home/ttuser/ssinghal/qwen4_program/g0"

# programs of each class per round (tp 4, B = 4, K = 7, 5 layers; draft_op_count on ttsim + the program list of DFLASH2_PLAN K-E): name -> count
COUNTS = {
    "mm_fc": 1, "mm_kv_d5": 2, "mm_rot_k_d5": 1, "mm_wqv": 5, "mm_wk": 5, "mm_wo": 5, "mm_wg_wu": 10, "mm_wd": 5, "mm_kp_fp32": 10, "mm_rot_q": 5, "mm_rot_k": 5, "mm_head": 1, "mm_sel": 1,
    "topk": 1, "rms_32x2048": 11, "rms_q": 5, "rms_d5_hid": 1, "mult_32x2048": 0, "mult_rope": 11, "addcmul_rope": 11, "add_res": 11, "silu_mul": 5, "embedding": 1,
    "dyn_conv": 20, "ring_blk": 5, "ring_d5": 1, "shuf_split": 5, "shuf_merge": 5, "sdpa": 5,
}  # fmt: skip


def report(path):
    rows = [json.loads(l) for l in open(path)] if path.endswith(".jsonl") else None
    if rows is None:
        d = json.load(open(path))
        print(json.dumps({k: v for k, v in d.items() if k != "micro"}, indent=1))
        m = d["micro"]
        print(f"\n{'class':<16}{'cnt':>4}{'us/prog':>10}{'us/round':>10}")
        tot = 0.0
        for k, v in sorted(m.items(), key=lambda kv: -(kv[1].get("us") or 0) * COUNTS.get(kv[0].split("@")[0], 0)):
            c = COUNTS.get(k.split("@")[0], 0)
            u = v.get("us")
            if u is None:
                print(f"{k:<16}{c:>4}  error: {v.get('error')}")
                continue
            tot += c * u if "@" not in k else 0
            print(f"{k:<16}{c:>4}{u:>10.2f}{c * u:>10.1f}")
        print(
            f"predicted round (sum count x us, default-core classes) = {tot / 1e3:.3f} ms vs traced {d['subset_ms'].get('full')} ms"
        )
        return
    prog = [r for r in rows if r.get("kernel_ns") is not None]
    by, seg = {}, {}
    for r in prog:
        b = by.setdefault(r["name"], [0, 0.0, 0.0])
        b[0] += 1
        b[1] += r["kernel_ns"] / 1e3
        b[2] = max(b[2], r["kernel_ns"] / 1e3)
        s = seg.setdefault(r["seg"], [0, 0.0])
        s[0] += 1
        s[1] += r["kernel_ns"] / 1e3
    print(
        f"programs {len(prog)}  sum kernel {sum(r['kernel_ns'] for r in prog) / 1e3:.1f} us  (fw sum {sum(r.get('fw_ns') or 0 for r in prog) / 1e3:.1f} us)"
    )
    print(f"\n{'segment':<14}{'progs':>6}{'kernel us':>11}")
    for k, v in seg.items():
        print(f"{k:<14}{v[0]:>6}{v[1]:>11.1f}")
    print(f"\n{'program':<44}{'n':>4}{'total us':>10}{'mean':>8}{'max':>8}")
    for k, v in sorted(by.items(), key=lambda kv: -kv[1][1]):
        print(f"{k[:43]:<44}{v[0]:>4}{v[1]:>10.1f}{v[1] / v[0]:>8.2f}{v[2]:>8.1f}")
    tr = [r for r in rows if r.get("replay_start_ns") is not None]
    if tr:
        tr.sort(key=lambda r: r["replay_start_ns"])
        gaps = [(tr[i + 1]["replay_start_ns"] - tr[i]["replay_end_ns"]) / 1e3 for i in range(len(tr) - 1)]
        span = (tr[-1]["replay_end_ns"] - tr[0]["replay_start_ns"]) / 1e3
        print(
            f"\nTRACE replay: {len(tr)} programs, span {span:.1f} us, sum kernel {sum(r['replay_end_ns'] - r['replay_start_ns'] for r in tr) / 1e3:.1f} us, gaps: mean {statistics.mean(gaps):.2f} median {statistics.median(gaps):.2f} max {max(gaps):.1f} us, sum {sum(gaps):.1f}"
        )
        worst = sorted(range(len(gaps)), key=lambda i: -gaps[i])[:10]
        for i in worst:
            print(f"  gap {gaps[i]:7.1f} us after {tr[i].get('name', '?')[:40]} (seg {tr[i].get('seg')})")


if "--report" in sys.argv:
    report(sys.argv[sys.argv.index("--report") + 1])
    sys.exit(0)

os.chdir(REPO)
sys.path.insert(0, str(REPO))
ap = argparse.ArgumentParser()
ap.add_argument("--label", default="prof")
ap.add_argument("--mode", default="ablate", choices=["ablate", "prof", "traceprof"])
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--tp", type=int, default=4)
ap.add_argument("--lanes", type=int, default=4)
ap.add_argument("--k", type=int, default=0, help="0 = R - 1 (7 / 3 / 1 at B 4 / 8 / 16)")
ap.add_argument("--replays", type=int, default=50)
ap.add_argument("--reps", type=int, default=20, help="back-to-back copies of one op in a micro trace")
ap.add_argument("--no-trace", action="store_true", help="run every trace body eagerly (simulator plumbing)")
ap.add_argument(
    "--names-only", action="store_true", help="prof: graph-capture names only, no profiler read (simulator)"
)
ap.add_argument("--only", default="", help="comma list of micro names (default all)")
ap.add_argument(
    "--cores", default="8,16,32,64", help="core-count variants of the custom ops (plus the default whole-grid run)"
)
ap.add_argument("--conv-cores", type=int, default=0)
ap.add_argument("--ring-cores", type=int, default=0)
ap.add_argument("--shuf-cores", type=int, default=0)
ap.add_argument(
    "--mm-tiles",
    type=int,
    default=0,
    help="FusedOpts.mm_tiles: explicit 1D-mcast weight matmul configs, ~T weight tiles in flight per block (0 = stock)",
)
ap.add_argument(
    "--norm-cores", type=int, default=0, help="FusedOpts.norm_cores: sharded rms_norm over N cores (0 = stock, 1 core)"
)
ap.add_argument(
    "--attn-mm",
    action="store_true",
    help="FusedOpts.attn_mm: QK^T + mask add + softmax + PV instead of the stock flash SDPA",
)
ap.add_argument("--attn-bf16", action="store_true", help="with --attn-mm: bf16 scores / probabilities (default fp32)")
ap.add_argument(
    "--head-bf8",
    action="store_true",
    help="FusedOpts.head_bf8: the selector's lm_head shard in bfloat8_b (the target's production head)",
)
ap.add_argument("--tiny", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()
B, TP = args.lanes, args.tp
R = 8 if B <= 4 else 32 // B  # D-759: block rows per lane (B * R = 32)
K = args.k or R - 1
assert B * R <= 32 and 1 <= K <= R - 1, (B, R, K)
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import build_tables  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_ring import DraftRingWrite  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.dyn_conv import DynConv  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.head_shuffle import HeadShuffle  # noqa: E402

if args.tiny:
    from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM

    cfg = CFG_TP4
    raw = load_raw(synth_draft(tempfile.mkdtemp(), cfg, seed=1, base_config=str(PROGRAM / "g0/draft/config.json")))
else:
    cfg = DraftConfig.from_json(f"{G0}/draft")
    raw = load_raw(f"{G0}/draft")
per = cfg.vocab // TP
g = torch.Generator().manual_seed(5)
emb = (torch.randn(cfg.vocab, cfg.hidden, generator=g) * 0.5).to(torch.bfloat16)
head = (torch.randn(per, cfg.hidden, generator=g) * 0.5).to(torch.bfloat16)
dev = open_dev(0 if (args.no_trace or args.mode == "prof") else 1024)
emb_t = ttnn.from_torch(
    emb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
opts = FusedOpts(
    conv_cores=args.conv_cores or None,
    ring_cores=args.ring_cores or None,
    shuf_cores=args.shuf_cores or None,
    mm_tiles=args.mm_tiles,
    norm_cores=args.norm_cores,
    attn_mm=args.attn_mm,
    attn_fp32=not args.attn_bf16,
    head_bf8=args.head_bf8,
)
rk = DraftFused(
    dev, shard_weights(raw, cfg, TP, args.rank), cfg, lanes=B, lane_rows=R, embed=emb_t, lm_head_shard=head, opts=opts
)
say("rank uploaded; cores", dict(conv=opts.conv_cores, ring=opts.ring_cores, shuf=opts.shuf_cores))

base = 2 * cfg.window
p = [base + 37 * u for u in range(B)]
adv = [max(1, min(R, a)) for a in ([8, 5, 3, 8] * 4)[:B]]
T = build_tables(cfg, B, p, [p[u] + adv[u] for u in range(B)], rk.s.q_heads, rows=R)
anchors = torch.randint(0, per, (B,), generator=g)
blk = torch.full((B, R), cfg.mask_id, dtype=torch.long)
blk[:, 0] = anchors
rk.stage_round(T, blk.reshape(-1), anchors)
taps = rk.up(torch.randn(1, 1, B * R, cfg.ntaps * cfg.hidden, generator=g) * 0.7)


def sync():
    ttnn.synchronize_device(dev)


def d5():
    rk.append(taps, None)


def d6():
    gen = rk.block_steps(None, None)
    part = next(gen)
    while True:
        try:
            part = gen.send(part)
        except StopIteration as e:
            return e.value


def sel(hid):
    return rk.propose_device(hid, None, K, read=False)


def one_round():
    d5()
    return sel(d6())


# ------------------------------------------------------------------------------------------------------------------------------- trace helpers
def trace_us(fn, inner, replays):
    """us per call of ``fn`` (one call = ``inner`` programs' worth is the caller's business): median of 5 windows of back-to-back replays of ONE trace holding ``inner`` calls."""
    fn()
    sync()
    if args.no_trace:
        t = time.perf_counter()
        for _ in range(inner):
            fn()
        sync()
        return (time.perf_counter() - t) / inner * 1e6
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    keep = [fn() for _ in range(inner)]
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    sync()
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    w = []
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        sync()
        w.append((time.perf_counter() - t) / (replays * inner) * 1e6)
    ttnn.release_trace(dev, tid)
    del keep
    return statistics.median(w)


# ------------------------------------------------------------------------------------------------------------------------------- ablate
def ablate():
    out = dict(
        label=args.label,
        rank=args.rank,
        cores=dict(conv=opts.conv_cores, ring=opts.ring_cores, shuf=opts.shuf_cores),
        subset_ms={},
        micro={},
    )
    path = args.out or f"{G0}/ke_prof_{args.label}_ablate.json"

    def save():
        json.dump(out, open(path, "w"))

    one_round()
    sync()
    hid0 = d6()
    sync()
    subsets = [("full", one_round), ("d5", d5)]
    for L in [x for x in (1, 2, 3, 5) if x <= cfg.layers]:
        subsets.append((f"d6_L{L}", (lambda L=L: (setattr(rk, "run_layers", L), d6())[1])))
    subsets.append(("sel", lambda: sel(hid0)))
    for name, fn in subsets:
        try:
            out["subset_ms"][name] = round(trace_us(fn, 1, args.replays) / 1e3, 4)
        except Exception as e:  # noqa: BLE001
            out["subset_ms"][name] = None
            out.setdefault("errors", {})[name] = (
                str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__
            )
        rk.run_layers = cfg.layers
        say("subset", name, out["subset_ms"][name], "ms")
        save()
    s = out["subset_ms"]
    if s.get("d6_L1") and s.get("d6_L5"):
        out["d6_per_layer_ms"] = round((s["d6_L5"] - s["d6_L1"]) / 4, 4)
        out["d6_fixed_ms"] = round(s["d6_L1"] - out["d6_per_layer_ms"], 4)
    if s.get("full") and s.get("d5") and s.get("sel") and s.get("d6_L5"):
        out["full_minus_parts_ms"] = round(s["full"] - s["d5"] - s["d6_L5"] - s["sel"], 4)
    # ---- micro traces: one op class at the real shapes
    h, hd, qd = cfg.hidden, cfg.hd, rk.qd
    R_ = lambda *sh: rk.up(torch.randn(*sh, generator=g) * 0.5)  # noqa: E731
    x32, xq, xk, xo, xm = (
        R_(1, 1, 32, h),
        R_(B, 1, 32, hd),
        R_(1, 1, 32, hd),
        R_(1, 1, 32, qd),
        R_(1, 1, 32, rk.s.inter_per),
    )
    cosq, sinq = R_(B, 1, 32, hd), R_(B, 1, 32, hd)
    Dfp = rk.up(torch.randn(1, 1, 32, 4 * cfg.ngroups, generator=g), ttnn.float32)
    L0, F0 = rk.L[0], rk.F[0]
    ctxh = R_(1, 1, 32, h)
    rows = R_(1, 1, 32, h)
    ids_t = rk.P["ids"]
    logits = rk.mm(rows, rk.head)
    # variants (count 0 = not in the round; they answer "is a weight matmul compute / dtype bound?"): bf8 head (the target's production head), LoFi + bf16-dest weight matmuls
    head8 = rk._t(ttnn.to_torch(rk.head).float(), ttnn.bfloat8_b)
    ckc_lofi = ttnn.init_device_compute_kernel_config(
        dev.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=True,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    mm_lofi = lambda a, b: ttnn.matmul(
        a, b, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=ckc_lofi
    )  # noqa: E731

    def mmT(
        t, a, b, out=ttnn.bfloat16
    ):  # the weight matmul under an explicit 1D-mcast config with ~t tiles in flight (DraftTT._mm_cfg)
        def f():
            old_t = rk.mm_tiles
            rk.mm_tiles = t
            try:
                return rk.mm(a, b, out)
            finally:
                rk.mm_tiles = old_t

        return f

    def normN(n, gamma):  # [32, 2048] rms_norm sharded over n cores (+ the two memory-config moves)
        def f():
            old_n = rk.o.norm_cores
            rk.o.norm_cores = n
            if hasattr(rk, "_norm_mc"):
                del rk._norm_mc
            try:
                return rk.rms(x32, gamma)
            finally:
                rk.o.norm_cores = old_n
                if hasattr(rk, "_norm_mc"):
                    del rk._norm_mc

        return f

    ckc_hifi2 = ttnn.init_device_compute_kernel_config(
        dev.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    ring_rows_ = [R_(1, 1, 32, hd) for _ in range(2)]
    rings = [rk.ringK[0], rk.ringV[0]]
    mask_t = rk.P["mask"]
    k_sc = rk.up(torch.randn(B, 1, cfg.ring_slots, hd, generator=g) * 0.5)

    def attn_mm_variant(fp32):
        def f():
            old_f = rk.o.attn_fp32
            rk.o.attn_fp32 = fp32
            try:
                return rk.sdpa_mm(q4, k_sc, k_sc, mask_t)
            finally:
                rk.o.attn_fp32 = old_f

        return f

    def sdpa_kc(kc):
        def f():
            grid = dev.compute_with_storage_grid_size()
            pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y), q_chunk_size=32, k_chunk_size=kc, exp_approx_mode=False
            )
            return ttnn.transformer.scaled_dot_product_attention(
                q4,
                k_sc,
                k_sc,
                attn_mask=mask_t,
                is_causal=False,
                scale=hd**-0.5,
                program_config=pc,
                compute_kernel_config=rk.ckc_sdpa,
            )

        return f

    q4 = R_(B, 1, 32, hd)
    k5 = R_(cfg.layers, 1, 32, hd)
    qv_in = R_(1, 1, 32, qd + 2 * hd)  # inputs of a trace body are made BEFORE the capture (no host write inside)
    micro = {
        "mm_fc": lambda: rk.mm(taps, rk.fc),
        "mm_kv_d5": lambda: rk.mm(ctxh, rk.D5["wk"]),
        "mm_rot_k_d5": lambda: rk.mm(k5, rk.rot_k),
        "mm_wqv": lambda: rk.mm(x32, F0["wqv"]),
        "mm_wk": lambda: rk.mm(x32, L0["wk"]),
        "mm_wo": lambda: rk.mm(xo, L0["wo"]),
        "mm_wg_wu": lambda: rk.mm(x32, L0["wg"]),
        "mm_wd": lambda: rk.mm(xm, L0["wd"]),
        "mm_kp_fp32": lambda: rk.mm(x32, F0["a_kp"], ttnn.float32),
        "mm_rot_q": lambda: rk.mm(xq, rk.rot_k),
        "mm_rot_k": lambda: rk.mm(xk, rk.rot_k),
        "mm_head": lambda: rk.mm(rows, rk.head),
        "mm_head_bf8": lambda: rk.mm(rows, head8),
        # ---- the cuts (count 0: variants; the round's own flags are --mm-tiles / --norm-cores / --attn-mm / --head-bf8)
        "mm_head_bf8_T32": mmT(32, rows, head8),
        "mm_head_T32": mmT(32, rows, rk.head),
        "mm_fc_T16": mmT(16, taps, rk.fc),
        "mm_fc_T32": mmT(32, taps, rk.fc),
        "mm_fc_T64": mmT(64, taps, rk.fc),
        "mm_wqv_T16": mmT(16, x32, F0["wqv"]),
        "mm_wqv_T32": mmT(32, x32, F0["wqv"]),
        "mm_wqv_T64": mmT(64, x32, F0["wqv"]),
        "mm_wk_T32": mmT(32, x32, L0["wk"]),
        "mm_wk_T64": mmT(64, x32, L0["wk"]),
        "mm_wo_T32": mmT(32, xo, L0["wo"]),
        "mm_wg_T16": mmT(16, x32, L0["wg"]),
        "mm_wg_T32": mmT(32, x32, L0["wg"]),
        "mm_wg_T64": mmT(64, x32, L0["wg"]),
        "mm_wd_T16": mmT(16, xm, L0["wd"]),
        "mm_wd_T32": mmT(32, xm, L0["wd"]),
        "mm_wd_T64": mmT(64, xm, L0["wd"]),
        "mm_kp_fp32_T16": mmT(16, x32, F0["a_kp"], ttnn.float32),
        "mm_kp_fp32_T32": mmT(32, x32, F0["a_kp"], ttnn.float32),
        "mm_kp_fp32_T64": mmT(64, x32, F0["a_kp"], ttnn.float32),
        "mm_wd_T32_hifi2": lambda: ttnn.matmul(
            xm,
            L0["wd"],
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=ckc_hifi2,
            program_config=rk._mm_cfg_for(xm, L0["wd"], 32),
        ),
        "rms_sharded8": normN(8, L0["in_ln"]),
        "rms_sharded16": normN(16, L0["in_ln"]),
        "rms_sharded32": normN(32, L0["in_ln"]),
        "rms_hifi2": lambda: ttnn.rms_norm(
            x32,
            epsilon=cfg.eps,
            weight=L0["in_ln"],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=ckc_hifi2,
        ),
        "rms_lofi": lambda: ttnn.rms_norm(
            x32,
            epsilon=cfg.eps,
            weight=L0["in_ln"],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=ckc_lofi,
        ),
        "attn_mm_fp32": attn_mm_variant(True),
        "attn_mm_bf16": attn_mm_variant(False),
        "sdpa_kc160": sdpa_kc(160),
        "sdpa_kc32": sdpa_kc(32),
        "mm_head_lofi": lambda: mm_lofi(rows, rk.head),
        "mm_wd_lofi": lambda: mm_lofi(xm, L0["wd"]),
        "mm_wg_wu_lofi": lambda: mm_lofi(x32, L0["wg"]),
        "mm_sel": lambda: rk.select_rows(rows, K),
        "topk": lambda: ttnn.topk(logits, k=cfg.topk, dim=-1, largest=True, sorted=True),
        "rms_32x2048": lambda: rk.rms(x32, L0["in_ln"]),
        "rms_q": lambda: ttnn.rms_norm(
            q4,
            epsilon=cfg.eps,
            weight=L0["q_norm"],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=rk.ckc,
        ),
        "rms_d5_hid": lambda: rk.rms(ctxh, rk.g_hidden_norm),
        "mult_rope": lambda: ttnn.multiply(xq, cosq, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        "addcmul_rope": lambda: ttnn.addcmul(xq, xq, sinq, value=1.0, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        "add_res": lambda: ttnn.add(x32, x32, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        "silu_mul": lambda: ttnn.multiply(
            xm, xm, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=ttnn.DRAM_MEMORY_CONFIG
        ),
        "embedding": lambda: ttnn.embedding(ids_t, rk.embed, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16),
        "sdpa": lambda: ttnn.transformer.scaled_dot_product_attention(
            q4,
            rk.ringK[0],
            rk.ringV[0],
            attn_mask=rk.P["mask"],
            is_causal=False,
            scale=hd**-0.5,
            program_config=rk.sdpa_pc,
            compute_kernel_config=rk.ckc_sdpa,
        ),
        "shuf_split": lambda: rk.shuf.split(qv_in, 0),
        "shuf_merge": lambda: rk.shuf.merge(q4),
        "ring_blk": lambda: DraftRingWrite(
            dev, B, cfg.ring_slots, hd, rings[0], rings[1], rk.pos_blk, row_layout=0, cores=opts.ring_cores
        ).write(xk, xk),
        "ring_d5": lambda: DraftRingWrite(
            dev, B, cfg.ring_slots, hd, rk.ringK, rk.ringV, rk.pos_ctx, row_layout=1, cores=opts.ring_cores
        ).write(k5, k5),
        "dyn_conv": lambda: F0["a_conv"].apply(x32, Dfp, 0),
    }
    only = [x for x in args.only.split(",") if x]
    for name, fn in micro.items():
        if only and name not in only:
            continue
        try:
            out["micro"][name] = dict(us=round(trace_us(fn, args.reps, args.replays), 3))
        except Exception as e:  # noqa: BLE001
            out["micro"][name] = dict(us=None, error=(str(e).strip().splitlines() or [type(e).__name__])[0][:200])
        say("micro", name, out["micro"][name])
        save()
    # ---- the custom ops at fewer cores
    for c in [int(x) for x in args.cores.split(",") if x]:
        var = {
            f"dyn_conv@c{c}": lambda c=c: DynConv(dev, h, cfg.conv_gs, F0["a_conv"].base, cores=c).apply(x32, Dfp, 0),
            f"ring_blk@c{c}": lambda c=c: DraftRingWrite(
                dev, B, cfg.ring_slots, hd, rings[0], rings[1], rk.pos_blk, row_layout=0, cores=c
            ).write(xk, xk),
            f"ring_d5@c{c}": lambda c=c: DraftRingWrite(
                dev, B, cfg.ring_slots, hd, rk.ringK, rk.ringV, rk.pos_ctx, row_layout=1, cores=c
            ).write(k5, k5),
            f"shuf_split@c{c}": lambda c=c: HeadShuffle(dev, B, rk.s.q_heads, hd, cores=c).split(qv_in, 0),
            f"shuf_merge@c{c}": lambda c=c: HeadShuffle(dev, B, rk.s.q_heads, hd, cores=c).merge(q4),
        }
        for name, fn in var.items():
            if only and name.split("@")[0] not in only:
                continue
            try:
                out["micro"][name] = dict(us=round(trace_us(fn, args.reps, args.replays), 3))
            except Exception as e:  # noqa: BLE001
                out["micro"][name] = dict(us=None, error=(str(e).strip().splitlines() or [type(e).__name__])[0][:200])
            say("micro", name, out["micro"][name])
            save()
    save()
    return out


# ------------------------------------------------------------------------------------------------------------------------------- prof / traceprof
GENERIC = []
_orig_run = fp.run_program


def _run_program(io, desc, **kw):
    try:
        GENERIC.append(os.path.basename(desc.kernels[0].kernel_source))
    except Exception:  # noqa: BLE001
        GENERIC.append("generic_op")
    return _orig_run(io, desc, **kw)


fp.run_program = _run_program


def prim_names(cap):
    names = [n["params"].get("name", "") for n in (cap or []) if n.get("node_type") == "function_start"]
    return [x for x in names if x.startswith("ttnn::prim::") or "DeviceOperation" in x]


def read_programs():
    sync()
    if args.names_only:
        return []
    ttnn.ReadDeviceProfiler(dev)
    data = ttnn.get_latest_programs_perf_data() or {}
    out = []
    for _d, progs in data.items():
        for pr in progs:
            res = pr.program_analyses_results
            kk, fw = res.get("DEVICE KERNEL DURATION [ns]"), res.get("DEVICE FW DURATION [ns]")
            if kk is None:
                continue
            uid = pr.program_execution_uid
            out.append(
                dict(
                    uid=(int(uid.trace_id_counter), int(uid.runtime_id)),
                    kernel_ns=kk.duration,
                    start_ns=kk.start_timestamp,
                    end_ns=kk.end_timestamp,
                    fw_ns=fw.duration if fw else None,
                    cores=int(pr.core_count),
                )
            )
    out.sort(key=lambda d: d["uid"])
    return out


def clean(raw):
    s = raw.replace("ttnn::prim::", "").replace("ttnn::operations::", "")
    return s.split("<")[0][:60]


def prof():
    from models.demos.blackhole.qwen4_35b_a3b.tests.perf.census import census_tables as CT

    path = args.out or f"{G0}/ke_prof_{args.label}_{args.mode}.jsonl"
    fo = open(path, "w")
    for _ in range(2):  # warm: compile, program cache
        one_round()
    sync()
    if not args.names_only:
        ttnn.ReadDeviceProfiler(dev)
        ttnn.get_latest_programs_perf_data()
    all_rows = []

    def segment(label, fn):
        GENERIC.clear()
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        try:
            r = fn()
        finally:
            cap = ttnn.graph.end_graph_capture()
        names = CT.name_programs(prim_names(cap), list(GENERIC))
        progs = read_programs()
        if args.names_only:
            progs = [dict(kernel_ns=0, fw_ns=0, start_ns=0, end_ns=0, cores=0) for _ in names]
        rows, ok = CT.make_rows(B, "R", dict(label=label), progs, names)
        for i, r_ in enumerate(rows):
            r_["name"] = r_["name"] if r_["name"] != "?" else "?"
            all_rows.append(r_)
            fo.write(json.dumps(r_, default=str) + "\n")
        say(f"  {label}: {len(names)} names / {len(progs)} programs {'ok' if ok else 'MISMATCH'}")
        return r

    segment("d5", d5)
    gen = rk.block_steps(None, None)

    def step(part):
        try:
            return ("y", next(gen) if part is None else gen.send(part))
        except (
            StopIteration
        ) as e:  # the last stretch (conv_post, final add, rms) ends the generator: its programs are captured all the same
            return ("done", e.value)

    part, i, hid = None, 0, None
    while True:
        kind, val = segment(f"d6.s{i:02d}", lambda part=part: step(part))
        if kind == "done":
            hid = val
            break
        part, i = val, i + 1
    segment("sel", lambda: sel(hid))
    tot = sum((r_.get("kernel_ns") or 0) for r_ in all_rows) / 1e3
    say(f"eager round: {len(all_rows)} programs, sum kernel {tot:.1f} us")
    if args.mode == "traceprof" and not args.names_only:
        try:
            keep = None
            sync()
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            keep = one_round()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            sync()
            ttnn.ReadDeviceProfiler(dev)
            ttnn.get_latest_programs_perf_data()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            tp = read_programs()
            if len(tp) != len(all_rows):
                say(
                    f"TRACE PROFILE: {len(tp)} programs in the replay vs {len(all_rows)} eager: names unreliable, reporting the timeline only"
                )
            for j, pr in enumerate(tp):
                nm = all_rows[j] if j < len(all_rows) else {}
                fo.write(
                    json.dumps(
                        dict(
                            name=nm.get("name", "?"),
                            seg=nm.get("seg", "?"),
                            replay_start_ns=pr["start_ns"],
                            replay_end_ns=pr["end_ns"],
                            kernel_ns=None,
                        ),
                        default=str,
                    )
                    + "\n"
                )
            ttnn.release_trace(dev, tid)
            del keep
        except Exception as e:  # noqa: BLE001
            say("TRACE PROFILE FAILED:", (str(e).strip().splitlines() or [type(e).__name__])[0][:300])
    fo.close()
    return path


try:
    res = ablate() if args.mode == "ablate" else prof()
finally:
    close_dev(dev)
print(
    f"SUMMARY ke_prof {args.label} {args.mode} rank={args.rank} -> {res if isinstance(res, str) else (args.out or f'{G0}/ke_prof_{args.label}_ablate.json')} {time.time() - t0:.0f}s"
)
