# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Greedy decode demo of ``Qwen4Model`` (B=32, one token per step for every user).

    chips.sh run <task> -- python demo/decode_demo.py --layers 4 --new-tokens 40            # 1 chip, identity all-reduce (timing only)
    chips.sh run <task> -- python demo/decode_demo.py --ring --new-tokens 128               # 1x4 mesh (all four chips), ttnn CCL hooks, per-device slice weights
    chips.sh run <task> -- python demo/decode_demo.py --mtp --live 4 --new-tokens 64 --trace-mb 1024   # MTP k=1 per-user advance (V2, B <= 16), one chip's slice
    chips.sh run <task> -- python demo/decode_demo.py --mtp --ring --live 4 --new-tokens 64 --trace-mb 1024   # the same on the real 1x4 ring (WP4: real acceptance)

Prompts are fed token by token through decode steps ("prefill by decode") so every lane is at the same position, unless ``--prefill sp4`` (or ``QWEN4_PREFILL=sp4``,
``--ring`` only): the 1x4 sequence-parallel prefill (``ttnn/prefill/entry.py``) fills the state, then the lanes decode from the common prefix (plain) or per user from their own n (--mtp). ``--prompts-file`` is a json list of token-id lists (the Qwen4 tokenizer needs ``xgrammar``; text prompts only when it loads).
Without it, 32 random prompts of ``--prompt-len`` ids are used. With the identity hook one chip's partial stands in for the all-reduced
one, so the generated ids are NOT meaningful: the run measures the per-chip work. The ring mode (or the lockstep harness of
tests/perf/model/run_model.py for correctness) gives the real TP4 data flow.

Defaults = the best known config, every one overridable by flag or env: ``ModelOptions.best()`` (device_feed + early_positions + ple_mode=mmap;
``QWEN4_DEVICE_FEED`` / ``QWEN4_EARLY_POSITIONS`` / ``QWEN4_PLE_MODE``), pipelined generate (``--sync`` or ``QWEN4_PIPELINED=0`` for the plain step),
torch threads 1 (``--torch-threads`` / ``QWEN4_TORCH_THREADS``), HC weights bfp8 (``QWEN4_HC_WDTYPE=bf16`` for bf16), and the model_build / base
flags (``QWEN4_MOE_FRONT``, ``QWEN4_EXPERTS_R1``, ``QWEN4_QSA_FAST``, ``QWEN4_GDN_P3``; all default ON).

Reports: wall tok/s/user over the steady (trace replay) steps, a replay-only figure (back-to-back replays, no host feeds), and the
first-call phase (eager + capture of up to 17 trace variants) separately.
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"  # converter output (<root>/<unit>/<tensor>/{manifest.json, chipK.tensorbin})


def ttft_sweep(a, model, driver, io):
    """``--ttft-sweep n1,n2,..``: per prompt length the seconds of SP4 vs the decode feed (V2: H5b forced rounds + eager) for the model's B users, one json line per n (entry.ttft_sweep)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry

    def rec(**k):
        print(json.dumps(k), flush=True)
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(k) + "\n")

    entry.ttft_sweep(
        model,
        driver,
        io,
        [int(x) for x in a.ttft_sweep.split(",")],
        window=a.ttft_window,
        diag=a.ttft_diag,
        dup=a.ttft_dup,
        stages=a.ttft_stages,
        rec=rec,
    )


def reset_gate(a, model, driver, io):
    """``--reset-gate N``: chip gate R (ttnn/prefill/reset_gate.py); rc 11 when the verdict fails (a clean verdict failure, not a crash)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import reset_gate as rg

    def rec(**k):
        print(json.dumps(k), flush=True)
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(k) + "\n")

    v = rg.run(model, driver, io, a.reset_gate, rec=rec)
    model.close()
    raise SystemExit(0 if v["pass"] else 11)


def sp4_det(a, model, driver, io):
    """``--sp4-det N1,N2``: SP4 run-to-run determinism (ttnn/prefill/sp4_det.py); rc 11 when the SP4 batch is not deterministic or not stable across the decode traces."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_det as sd

    def rec(**k):
        print(json.dumps(k), flush=True)
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(k) + "\n")

    v = sd.run(model, driver, io, [int(x) for x in a.sp4_det.split(",")], order=a.sp4_det_order, rec=rec)
    model.close()
    raise SystemExit(0 if v["sp4_deterministic"] and v["stable_across_decode"] else 11)


def load_prompts(a):
    if a.prompts_file:
        prompts = json.load(open(a.prompts_file))
        if prompts and isinstance(prompts[0], str):  # text prompts need the tokenizer
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(SNAPSHOT, trust_remote_code=True)
            prompts = [tok.encode(p) for p in prompts]
        return prompts[: a.users]
    g = torch.Generator().manual_seed(a.seed)
    return torch.randint(0, CFG.vocab_size, (a.users, a.prompt_len), generator=g).tolist()


def replay_only(model, last_pos):
    """The replay-only figure at the latest position whose trace variants are all captured."""
    for pos in range(last_pos, -1, -1):
        try:
            return pos, model.replay_only_us(pos)
        except KeyError:
            continue
    return None, None


def run_mtp(a, mesh, prompts):
    """``--mtp``: greedy decode with the MTP k=1 verify rounds (ttnn/mtp_rows.py, existing kernels, naive GDN twice + snapshot) on this chip's slice.
    Slice mode (identity all-reduce) makes the loop's own acceptance meaningless: the replay-only figure is the number, tokens/round comes from ``--alpha``
    (device acceptance of the real model, run_mtp_draft_device.py) and the real 1x4 ring is WP4."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import MtpModel

    opts = M.ModelOptions(
        **({} if a.live is None else dict(live=a.live)),
        context=a.context,
        split_trace=not a.fused_trace,
        use_trace=not a.no_trace,
        share_qsa_inputs=not a.no_share_qsa_inputs,
        ple_mode=os.environ.get("QWEN4_PLE_MODE", "mmap"),
    )  # device_feed / early_positions off: the round feeds its ids (x | d) from the host
    B = opts.live
    if B > 16:
        raise SystemExit(f"--mtp needs B <= 16 (2 rows per user in the 32-row tile), got {B}")
    prompts = [p[: a.prompt_len] for p in prompts[:B]]
    model = MtpModel(
        mesh, CFG, a.root, chip=a.chip, layer_ids=list(range(a.layers)), options=opts, hooks=M.SliceGatherHooks(a.chip),
        log=lambda s: print("  " + s, flush=True),
    )  # fmt: skip
    print(
        f"built {a.layers} layers + MTP in {model.build_s:.1f}s; B={B} users x 2 rows, {a.new_tokens} new tokens, trace={opts.use_trace}",
        flush=True,
    )
    walls = []
    res = model.generate_mtp(prompts, a.new_tokens, on_round=lambda r, ro: walls.append((ro.wall_s, ro.traced)))
    adv = [r["advance"] for r in res.rounds]
    n = len(res.tokens)
    acc_user = [sum(r["acc"][u] for r in res.rounds) / len(res.rounds) for u in range(n)]
    steady = sorted(w for w, tr in walls if tr)
    out = dict(chip=a.chip, layers=a.layers, live=B, rows=2 * B, trace=opts.use_trace, rounds=len(adv), advance2=adv.count(2),
               tokens_per_round_loop_v1=round(sum(adv) / len(adv), 3), loop_draft_acceptance_per_user=[round(x, 3) for x in acc_user],
               prefill_s=round(res.prefill_s, 2), rounds_s=round(res.rounds_s, 2))  # fmt: skip
    if (
        steady
    ):  # traced rounds only (the first call of each variant is eager + capture); host feeds + token reads included, rollback not
        med = steady[len(steady) // 2]
        out["round_wall_median_ms"] = round(med * 1e3, 3)
        out["tok_s_user_wall_steady_loop_v1"] = round(out["tokens_per_round_loop_v1"] / med, 2)
    if opts.use_trace:
        pos, rep = replay_only(model, res.rounds[-1]["pos"] + 1)
        if rep:
            rb = model.rollback_us() if model._rb is not None else None
            ms = rep["median_us"] / 1e3
            out.update(replay_only_pos=pos, round_replay_only_us=rep, rollback_us=None if rb is None else round(rb, 1))
            for tag, alpha in (("A1", a.alpha), ("A2", a.alpha_loop)):
                tpr = 1 + alpha
                out[f"tok_s_user_{tag}_alpha{alpha}_ar{a.ar_ms}"] = round(tpr / (ms + a.ar_ms) * 1e3, 2)
            out["tok_s_user_v1_uniform_advance"] = round((1 + a.alpha**B) / (ms + a.ar_ms) * 1e3, 2)
            print(
                f"round replay-only (pos {pos}, {rep['stages']} traces, 2x{B} rows): {rep['median_us']} us (min {rep['min_us']}); rollback {out['rollback_us']} us",
                flush=True,
            )
    print(
        f"V1 loop: {len(adv)} rounds, advance-2 {adv.count(2)}, tokens/round {out['tokens_per_round_loop_v1']} (slice-mode acceptance is meaningless)",
        flush=True,
    )
    print(json.dumps(out))
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(out) + "\n")
    model.close()


RING_CHIPS = (0, 1, 2, 3)


def open_ring(a):
    """The real 1x4 ring: FABRIC_1D_RING, l1_small (CCL semaphores), every layer / part (/ MTP draft) built with the slice weights of device d = converter chip d."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, len(RING_CHIPS)), trace_region_size=a.trace_mb << 20, l1_small_size=a.l1_small or 4096
    )
    ms = msl.MeshSlices(mesh, RING_CHIPS)
    hooks = M.RingHooks(cluster_axis=1, topology=ttnn.Topology.Ring, reduce_memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return mesh, ms, hooks


def run_mtp_v2(a, mesh, prompts, ms=None, hooks=None, sp4=False):
    """``--mtp``: greedy decode with the MTP k=1 rounds of PER-USER advance (ttnn/mtp_v2.py, WP2b / WP4), B <= 16 users.  One chip's slice (``ms`` None, identity
    all-reduce: the loop's own acceptance is meaningless there, the replay-only figure is the number) or the real 1x4 ring (``ms`` + ``RingHooks``: the loop acceptance is
    REAL, every round asserts the devices agree on the verdict / draft rows)."""
    import statistics
    import time

    import numpy as np

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model

    opts = M.ModelOptions(
        **({} if a.live is None else dict(live=a.live)),
        context=a.context,
        split_trace=not a.fused_trace,
        use_trace=not a.no_trace,
        share_qsa_inputs=not a.no_share_qsa_inputs,
        ple_mode=os.environ.get("QWEN4_PLE_MODE", "mmap"),
        mtp_lanes=True,
        **(dict(ring_devices=len(RING_CHIPS), mesh_chips=RING_CHIPS) if ms is not None else {}),
    )  # device_feed / early_positions off: the round feeds its ids (x | d) from the host
    B = opts.live
    if B > 16:
        raise SystemExit(f"--mtp needs B <= 16 (2 rows per user in the 32-row tile), got {B}")
    prompts = [p[: a.prompt_len] for p in prompts[:B]]
    if not sp4 and len({len(p) for p in prompts}) != 1:
        raise SystemExit("--mtp needs prompts of one length (use --prompt-len), or --prefill sp4 (per-user hand-off)")
    kw = dict(chip=a.chip, layer_ids=list(range(a.layers)), options=opts, log=lambda s: print("  " + s, flush=True))
    if ms is not None:
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl

        if sp4:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry

            fkw, holder = entry.sp4_build_kw(ms, RING_CHIPS, draft=True)
        else:
            fkw = msl.ring_factories(ms, draft=True)
        kw.update(chip=RING_CHIPS[0], hooks=hooks, **fkw)
        ms.install()
    else:
        kw["hooks"] = M.SliceGatherHooks(a.chip)
    try:
        model = MtpV2Model(mesh, CFG, a.root, **kw)
    finally:
        if ms is not None:
            ms.uninstall()
    print(f"built {a.layers} layers + MTP in {model.build_s:.1f}s; B={B} users x 2 rows, {a.new_tokens} new tokens, trace={opts.use_trace}, ring={ms is not None}", flush=True)  # fmt: skip
    stamps = []
    pf = None
    if sp4:
        driver, io = entry.attach(
            model, mesh, ms, RING_CHIPS, holder, ttnn.Topology.Ring, chunk=a.prefill_chunk, max_ctx=a.context
        )  # the SlotTable context = the model's (the default 8192 refused every prompt above it: 'padded end exceeds the slot')
        if a.ttft_sweep:
            ttft_sweep(a, model, driver, io)
            model.close()
            return
        if a.reset_gate:
            reset_gate(a, model, driver, io)
        if a.sp4_det:
            sp4_det(a, model, driver, io)
        pf = entry.prefill_batch(
            model,
            prompts,
            driver=driver,
            io=io,
            mode_=entry.mode(a.prefill),
            rec=lambda **k: print("  prefill", json.dumps(k), flush=True),
        )
    res = model.generate_mtp(
        prompts, a.new_tokens, on_round=lambda r, ro: stamps.append(time.perf_counter()), prefilled=pf
    )
    acc = np.array([r["acc"] for r in res.rounds])
    tpr = float(1 + acc.mean())
    out = dict(ring=ms is not None, layers=a.layers, live=B, rows=2 * B, trace=opts.use_trace, rounds=len(res.rounds),
               tokens_per_round_per_user=round(tpr, 3), loop_acceptance=round(float(acc.mean()), 4),
               alpha_per_user=[round(float(x), 3) for x in acc.mean(0)], prefill_s=round(res.prefill_s, 2), rounds_s=round(res.rounds_s, 2),
               prefill=pf.mode if pf is not None else "decode", ttft_s=round(res.prefill_s, 3))  # fmt: skip
    steady = [b - x for x, b in zip(stamps, stamps[1:])][4:]
    if opts.use_trace and steady:
        med = statistics.median(steady)
        q = statistics.quantiles(steady, n=4, method="inclusive") if len(steady) > 1 else [med] * 3
        out.update(round_wall_median_ms=round(med * 1e3, 3), tok_s_user_wall=round(tpr / med, 2), steady_rounds=len(steady),
                   round_wall_q1_ms=round(q[0] * 1e3, 3), round_wall_q3_ms=round(q[2] * 1e3, 3), round_walls_ms=[round(x * 1e3, 3) for x in steady])  # fmt: skip
    if opts.use_trace and model._cm is not None:
        rnd, com, rnd_min, com_min = model.round_us(with_min=True)
        ms_tot = (rnd + com) / 1e3
        out.update(round_us=round(rnd, 1), commit_us=round(com, 1), total_ms=round(ms_tot, 3), total_ms_min=round((rnd_min + com_min) / 1e3, 3),
                   tok_s_user_replay_only_at_loop_acceptance=round(tpr / ms_tot * 1e3, 2))  # fmt: skip
        for tag, alpha in (("A1", a.alpha), ("A2", a.alpha_loop)):
            out[f"tok_s_user_{tag}_alpha{alpha}" + ("" if ms is not None else f"_ar{a.ar_ms}")] = round((1 + alpha) / (ms_tot + (0 if ms is not None else a.ar_ms)) * 1e3, 2)  # fmt: skip
    print(json.dumps(out))
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(out) + "\n")
    if a.tokens_out:
        json.dump(res.tokens, open(a.tokens_out, "w"))
    model.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--layers",
        type=int,
        default=CFG.num_hidden_layers,
        help="first N decoder layers (the converter root must hold them)",
    )
    ap.add_argument(
        "--users",
        type=int,
        default=32,
        help="number of prompts (1..32; the batch is always 32 lanes, the rest feed token 0)",
    )
    ap.add_argument("--prompt-len", type=int, default=8)
    ap.add_argument(
        "--new-tokens", type=int, default=96, help="steady state starts after 36 steps (17 trace variants captured)"
    )
    ap.add_argument("--prompts-file", default=None)
    ap.add_argument(
        "--prefill",
        choices=("decode", "sp4", "auto"),
        default=None,
        help="decode (prefill by decode, default) | sp4 (1x4 sequence-parallel prefill, --ring only) | auto (sp4 iff min(len) >= 12 x B); env QWEN4_PREFILL",
    )
    ap.add_argument(
        "--ttft-sweep",
        default=None,
        help="n1,n2,..: measure SP4 vs the decode feed per prompt length instead of generating (needs --prefill sp4 --ring)",
    )
    ap.add_argument(
        "--ttft-window",
        type=int,
        default=0,
        help="--ttft-sweep (plain): ABBA (feed, sp4, sp4, feed) with an equal pipelined decode window of this many steps after each state, per n: the steady decode cost after the SP4 hand-off vs the decode feed",
    )
    ap.add_argument(
        "--ttft-dup",
        type=int,
        default=0,
        help="--ttft-sweep: every n also runs with only this many distinct prompts (lane u gets prompt u %% K: all lanes live, little lane diversity), after a random-prompt control of the same n in the same process",
    )
    ap.add_argument(
        "--ttft-stages",
        action="store_true",
        help="--ttft-window: per state also the device-only replay time of each stage trace (A | P | B) at the window's last position",
    )
    ap.add_argument(
        "--reset-gate",
        type=int,
        default=0,
        metavar="N",
        help="chip gate R for QWEN4_RESET=device (prompt length N, plain model, --prefill sp4 --ring): host vs device vs device-copy reset on the same buffers: timings, state digests, buffer addresses, tokens; rc 11 on a failed verdict",
    )
    ap.add_argument(
        "--sp4-det",
        default=None,
        metavar="N1,N2",
        help="SP4 run-to-run determinism per prompt length (plain model, --prefill sp4 --ring): 2 x (reset + SP4) before any trace capture and again after the captures + a decode window, first tokens + a digest of every state tensor; rc 11 when not deterministic / not stable",
    )
    ap.add_argument(
        "--sp4-det-order",
        choices=("feed_first", "sp4_first"),
        default="feed_first",
        help="--sp4-det: feed_first = decode feed (trace captures) before the first SP4 batch (the gate / sweep order: SP4's lazy persistent tensors are allocated after the captures); sp4_first = the product order",
    )
    ap.add_argument(
        "--ttft-diag",
        action="store_true",
        help="--ttft-window: per state also 16 non-pipelined steps (wall + host ms per step), the trace identity of every position run and the device-only replay figure",
    )
    ap.add_argument(
        "--prefill-chunk", type=int, default=4096, help="--prefill sp4: tokens per prefill chunk (multiple of 128)"
    )
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-trace", action="store_true", help="eager steps only")
    ap.add_argument("--fused-trace", action="store_true", help="36 whole-step traces instead of the A|P|B split (17)")
    ap.add_argument("--trace-mb", type=int, default=256, help="trace region size per device")
    ap.add_argument(
        "--no-share-qsa-inputs",
        action="store_true",
        help="every QSA layer writes its own step inputs (A/B for the host cost)",
    )
    ap.add_argument(
        "--chip",
        type=int,
        default=0,
        help="converter chip slice (0..3) one chip runs without a ring: the experts differ per slice",
    )
    ap.add_argument(
        "--l1-small",
        type=int,
        default=0,
        help="l1_small_size of the 1x1 mesh (the b5-ringlite ring runs use 4096: same L1 heap)",
    )
    ap.add_argument(
        "--ring", action="store_true", help="1x4 mesh (chips 0-3) + ttnn CCL hooks, per-device slice weights"
    )
    ap.add_argument(
        "--live",
        type=int,
        default=None,
        help="B live users 1..32 (rows 0..B-1, the rest dead rows feeding token 0; default env QWEN4_B, else 32)",
    )
    ap.add_argument(
        "--sync",
        action="store_true",
        help="plain step() decode instead of generate(pipelined=True) (env QWEN4_PIPELINED=0)",
    )
    ap.add_argument(
        "--torch-threads",
        type=int,
        default=int(os.environ.get("QWEN4_TORCH_THREADS", "1")),
        help="torch.set_num_threads (0 = leave): intra-op threads of the small host tensors thrash on a loaded box",
    )
    ap.add_argument(
        "--mtp",
        action="store_true",
        help="MTP k=1 verify rounds with per-user advance (V2; B <= 16, 2 rows per user; slice mode or --ring)",
    )
    ap.add_argument(
        "--mtp-v1", action="store_true", help="--mtp: the WP2 uniform-advance rounds (slice mode only, see run_mtp)"
    )
    ap.add_argument(
        "--alpha",
        type=float,
        default=0.7245,
        help="--mtp: first-draft acceptance, teacher forced (device, 9 accuracy batches)",
    )
    ap.add_argument(
        "--alpha-loop",
        type=float,
        default=0.791,
        help="--mtp: acceptance in the decode-loop case (fed token = the main pick)",
    )
    ap.add_argument(
        "--ar-ms",
        type=float,
        default=0.76,
        help="--mtp: analytic all-reduce + gather per step added to the slice figure (ring-lite 0.57..0.95)",
    )
    ap.add_argument("--json", default=None, help="append the summary as one json line to this file")
    ap.add_argument(
        "--tokens-out",
        default=None,
        help="write the generated ids (json, one list per user) to this file: the flags-on vs flags-off equality check",
    )
    a = ap.parse_args()
    import faulthandler
    import signal

    faulthandler.register(
        signal.SIGTERM, all_threads=True, chain=True
    )  # a window's `timeout` (SIGTERM) leaves the stacks of a hang in the log
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    pipelined = not a.sync and os.environ.get("QWEN4_PIPELINED", "1") == "1"
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry

    sp4 = entry.mode(a.prefill) in (
        "sp4",
        "auto",
    )  # auto = SP4 iff min(len) >= 12 x B (entry.floor); the batch decides inside prefill_batch
    if sp4 and not a.ring:
        raise SystemExit("--prefill sp4|auto needs --ring (the 1x4 mesh)")
    if (a.ttft_sweep or a.reset_gate or a.sp4_det) and entry.mode(a.prefill) != "sp4":
        raise SystemExit("--ttft-sweep / --reset-gate / --sp4-det need --prefill sp4")

    prompts = load_prompts(a)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as _mb

    gdn_p3.configure()  # before the layer module imports gdn_step (same as the default layer factory)
    M.apply_lever_defaults(
        a.live, v2=bool(a.mtp and not a.mtp_v1), ring=a.ring
    )  # D-148 / D-151 (HC_ABSORB + HC_R_L1 for B <= 16): the bit-identical levers (SNAPOUT, COMMIT, DEPTH_IN_ITEMS, OUTLINE=2, TAPS_PACKED, TAILFUSE, GATE_ROWS, DEAD_FOLD) are on unless env NAME=0; K-split + the K2a stream are on at B = 4 in the V2 ring round (D-274, ``QWEN4_QSA_KSPLIT=0`` / ``QWEN4_MOE_STREAM=0`` opt out), off elsewhere
    print("layer impl:", _mb.layer_impl().__file__, flush=True)
    layer_ids = list(range(a.layers))
    ms = None
    if a.ring:
        mesh, ms, hooks = open_ring(a)
    else:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20, l1_small_size=a.l1_small)
        hooks = None  # identity (the chip's own partial stands in for the reduced one), SliceGatherHooks when the token is fed on the device
    try:
        if a.mtp:
            if a.mtp_v1:
                if a.ring:
                    raise SystemExit("--mtp-v1 is slice mode only")
                run_mtp(a, mesh, prompts)
            else:
                run_mtp_v2(a, mesh, prompts, ms, hooks, sp4)
            return
        opts = M.ModelOptions.best(
            **({} if a.live is None else dict(live=a.live)),
            context=a.context,
            split_trace=not a.fused_trace,
            use_trace=not a.no_trace,
            share_qsa_inputs=not a.no_share_qsa_inputs,
            **(dict(ring_devices=len(RING_CHIPS), mesh_chips=RING_CHIPS) if a.ring else {}),
        )
        prompts = prompts[: opts.live]  # B live users
        if hooks is None:
            hooks = M.SliceGatherHooks(a.chip) if opts.device_feed else M.Hooks()
        pipelined = pipelined and opts.device_feed and opts.use_trace and not a.fused_trace
        ring_kw = {}
        if a.ring:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl

            ring_kw, holder = entry.sp4_build_kw(ms, RING_CHIPS) if sp4 else (dict(msl.ring_factories(ms)), None)
            ms.install()
        try:
            model = M.Qwen4Model(
                mesh,
                CFG,
                a.root,
                chip=RING_CHIPS[0] if a.ring else a.chip,
                layer_ids=layer_ids,
                options=opts,
                hooks=hooks,
                log=lambda s: print("  " + s, flush=True),
                **ring_kw,
            )
        finally:
            if ms is not None:
                ms.uninstall()
        print(f"built {a.layers} layers in {model.build_s:.1f}s; {len(prompts)} prompts (lengths {sorted(set(map(len, prompts)))}), "
              f"{a.new_tokens} new tokens each, {model.variant_count()} trace variants", flush=True)  # fmt: skip
        pf = None
        if sp4:
            driver, io = entry.attach(
                model, mesh, ms, RING_CHIPS, holder, ttnn.Topology.Ring, chunk=a.prefill_chunk, max_ctx=a.context
            )  # the SlotTable context = the model's (the default 8192 refused every prompt above it: 'padded end exceeds the slot')
            if a.ttft_sweep:
                ttft_sweep(a, model, driver, io)
                model.close()
                return
            if a.reset_gate:
                reset_gate(a, model, driver, io)
            if a.sp4_det:
                sp4_det(a, model, driver, io)
            pf = entry.prefill_batch(
                model,
                prompts,
                driver=driver,
                io=io,
                mode_=entry.mode(a.prefill),
                rec=lambda **k: print("  prefill", json.dumps(k), flush=True),
            )
        res = model.generate(prompts, a.new_tokens, pipelined=pipelined, prefilled=pf)
        t = res.timings()
        pos, rep = replay_only(model, len(res.steps) - 1) if not a.no_trace else (None, None)
        for u in range(min(4, len(prompts))):
            print(
                f"user {u}: prompt {prompts[u][:6]}{'...' if len(prompts[u]) > 6 else ''} -> {res.tokens[u][:12]}{'...' if len(res.tokens[u]) > 12 else ''}"
            )
        print(
            f"steps {t['steps']}: first-call phase (eager/capture) {t['eager_or_capture_steps']} steps, {t['eager_total_s']} s"
        )
        summary = dict(chip=a.chip, layers=a.layers, users=len(prompts), ring=a.ring, trace=not a.no_trace, pipelined=pipelined,
                       device_feed=opts.device_feed, early_positions=opts.early_positions, ple_mode=opts.ple_mode, **t)  # fmt: skip
        longest = max(
            len(p) for p in prompts
        )  # time to the first generated token of the slowest lane: the prefill (SP4) + the steps up to position longest - 1
        summary.update(ttft_s=round((pf.prefill_s if pf is not None else 0.0) + sum(r.wall_s for r in res.steps if r.pos < longest), 3), prompt_len=[min(map(len, prompts)), longest])  # fmt: skip
        if pf is not None:
            summary.update(
                prefill=pf.mode, prefill_p=pf.p, prefill_s=round(pf.prefill_s, 3), prefill_fell_back=pf.fell_back
            )
        if "steady_median_ms" in t:
            print(f"steady state ({t['steady_steps']} replayed steps): median {t['steady_median_ms']} ms, min {t['steady_min_ms']} ms "
                  f"-> {t['tok_s_user_wall']} tok/s/user (wall, incl. host feeds + token readback), {t['tok_s_user_wall'] * 32:.0f} tok/s total")  # fmt: skip
        elif a.no_trace:
            walls = [s.wall_s for s in res.steps[3:]]
            if walls:
                med = statistics.median(walls)
                summary.update(eager_median_ms=round(med * 1e3, 2), tok_s_user_wall=round(1 / med, 2))
                print(f"eager: median {med * 1e3:.2f} ms/step -> {1 / med:.2f} tok/s/user")
        if rep:
            summary.update(
                replay_only_pos=pos, replay_only_us=rep, tok_s_user_replay_only=round(1e6 / rep["median_us"], 2)
            )
            print(f"replay-only (pos {pos}, {rep['stages']} traces back to back, median of {rep['windows']}x{rep['reps']}): {rep['median_us']} us "
                  f"(min {rep['min_us']}) -> {summary['tok_s_user_replay_only']} tok/s/user")  # fmt: skip
        print(json.dumps(summary))
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(summary) + "\n")
        if a.tokens_out:
            json.dump(res.tokens, open(a.tokens_out, "w"))
        model.close()
    finally:
        if a.ring:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl

            msl.MeshSlices.reset_programs()
        ttnn.close_mesh_device(mesh)
        if a.ring:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
