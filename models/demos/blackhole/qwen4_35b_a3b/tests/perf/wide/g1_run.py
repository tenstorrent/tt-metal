# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H G1 runner (D-720): the B = 4 W-row verify round on the real 1x4 ring, in process, WITHOUT a drafter (NOT RUN by the builder; ``g1_window.sh`` is the window).

One process = one build of ``MtpWideModel`` (``QWEN4_WIDE=<W>``, ``QWEN4_WIDE_WIDTHS`` = the widths to time, ``QWEN4_QSA_INDEX_K2=1``, ``QWEN4_DFL_TAPS=1``).  Per width, widest first:

* correctness   ``generate_wide`` with ZERO drafts (every round advances ~1) and with ORACLE drafts corrupted at a deterministic (round, user) pattern that exercises every advance 1 .. w (the forced drafts); the emitted
                ids of both must be bit-equal to the production W = 2 path (``decode_demo.py --mtp --ring --tokens-out <ref>``, same prompts), whatever the drafts are.
* timing        the zero-draft loop: wall per round = stamp to stamp (launch + read + verdict + commit launch), median / quartiles of the steady rounds; the launch -> read wall of the round; the host phases;
                the replay-only device time of the stage traces + commit trace (``model.round_us``) and per stage (``model.stage_us``).
After the widths: the width slope c (least squares over the loop wall, the replay-only round and the commit) and the verdict lines (``verdict_lines``):

    W = 8 loop wall <= 27.1 ms PASS | <= 28.9 CONDITIONAL | > 31.7 STOP (else OVER);  W = 6 <= 23.6;  W = 5 <= 21.9;  tokens bit-equal at every width (both runs).

The per-term split of c (DFLASH2_PLAN section 9: MoE 0.57 + GDN 0.10 + QSA 0.07 + commit 0.03 + host 0.04 + flat 0.03 ms per extra row, all [E]) comes from this run's slope, its commit slope and its host slope plus two
ABLATION processes (``--ablate gdn`` / ``--ablate ple``: ``QWEN4_WIDE_ABLATE`` + ``QWEN4_WIDE_TIMING_ONLY=1``, tokens are garbage, timing only): c_GDN = c - c(gdn ablated), c_PLE likewise, MoE by difference
(QSA from K-D's own window, ``--qsa-c``); ``terms()``.

    PYTHONPATH=<tree> python g1_run.py --ref-tokens ref.json --out cells.jsonl [--ablate gdn|ple] [--widths 8,6,5,4]

Pure helpers first (host tested: tests/test_g1_run_no_device.py); the device part is ``run``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

# ---- gates ---------------------------------------------------------------------------------------------------------------------------------------------------
GATES_MS = {
    8: (27.1, 28.9, 31.7),
    6: (23.6, None, None),
    5: (21.9, None, None),
}  # width -> (pass, conditional, stop); None: no such band
BUDGET_C_MS = dict(
    moe=0.57, gdn=0.10, qsa=0.07, commit=0.03, host=0.04, flat=0.03
)  # DFLASH2_PLAN section 9 (estimates)
SKIP_ROUNDS = 4  # first rounds capture traces / warm the programs


# ---- pure helpers --------------------------------------------------------------------------------------------------------------------------------------------
def target_accept(rnd: int, u: int, k: int) -> int:
    """Number of drafts the oracle keeps right at (round, user): cycles through 0 .. k so every advance 1 .. k + 1 occurs, users out of phase."""
    return (rnd * 3 + u * 2 + rnd // (k + 1)) % (k + 1)


def oracle_hook(ref: list, B: int, k: int, vocab: int):
    """``draft_hook(round, emitted, d) -> d [B, k]``: the next k reference ids after each user's last emitted id, wrong from the ``target_accept``-th draft on.  The accepted count is then EXACTLY that (the wrong
    draft is never the reference id), so the advances sweep 1 .. k + 1; the emitted ids stay the reference ids whatever the pattern is.
    """

    def hook(rnd, emitted, d):
        out = np.zeros((B, k), dtype=np.int64)
        for u in range(B):
            n = len(emitted[u])
            for j in range(k):
                out[u, j] = ref[u][n + j] if n + j < len(ref[u]) else 0
            a = target_accept(rnd, u, k)
            if a < k:
                out[u, a] = (int(out[u, a]) + 1) % vocab
        return out

    return hook


def compare_tokens(got: list, ref: list, n: int) -> dict:
    """First ``n`` ids of every user vs the reference: ``ok`` only when every user has ``n`` ids on both sides and they are equal."""
    bad = []
    for u, (g, r) in enumerate(zip(got, ref)):
        m = min(len(g), len(r), n)
        first = next((i for i in range(m) if g[i] != r[i]), None)
        if first is None and m < n:
            first = m
        if first is not None:
            bad.append(dict(user=u, first=first, got=g[first : first + 4], ref=r[first : first + 4]))
    return dict(ok=not bad and len(got) == len(ref), users=len(got), n=n, mismatches=bad)


def advance_histogram(rounds: list, w: int) -> list:
    """Counts of advance 1 .. w over all (round, user) of a ``generate_wide`` result."""
    h = [0] * w
    for r in rounds:
        for a in r["adv"]:
            h[a - 1] += 1
    return h


def steady(stamps: list, skip: int = SKIP_ROUNDS) -> list:
    """Round walls (s) between consecutive ``on_round`` stamps, the first ``skip`` dropped."""
    return [b - a for a, b in zip(stamps, stamps[1:])][skip:]


def summarize_ms(walls_s: list) -> dict:
    if not walls_s:
        return dict(n=0)
    ms = sorted(x * 1e3 for x in walls_s)
    q = statistics.quantiles(ms, n=4, method="inclusive") if len(ms) > 1 else [ms[0]] * 3
    return dict(
        n=len(ms), median=round(statistics.median(ms), 3), q1=round(q[0], 3), q3=round(q[2], 3), min=round(ms[0], 3)
    )


def fit_line(ws: list, ys: list):
    """Least squares y = a + c w: ``(c, a)``; None with fewer than two distinct widths."""
    if len(set(ws)) < 2:
        return None
    c, a = np.polyfit(np.asarray(ws, dtype=float), np.asarray(ys, dtype=float), 1)
    return float(c), float(a)


def band(w: int, wall_ms: float | None) -> str:
    """PASS / CONDITIONAL / OVER / STOP of one width's loop wall against ``GATES_MS`` (NA: no gate for that width or no number)."""
    g = GATES_MS.get(w)
    if g is None or wall_ms is None:
        return "NA"
    ok, cond, stop = g
    if wall_ms <= ok:
        return "PASS"
    if cond is not None and wall_ms <= cond:
        return "CONDITIONAL"
    if stop is not None and wall_ms > stop:
        return "STOP"
    return "OVER"


def terms(slope_ms: dict, qsa_c: float | None = None) -> dict:
    """Split the width slope c (ms per extra row) into the section-9 terms.  ``slope_ms``: ``total`` (the loop wall), ``commit`` (commit trace), ``host`` (loop wall - replay-only round - commit trace) and, from the
    ablation processes, ``gdn`` / ``ple`` (c of the baseline minus c of the ablated run).  MoE is the remainder; QSA is ``qsa_c`` (K-D's window) or the budget estimate; ``flat`` is folded into MoE.
    Every figure is a measured slope except the QSA estimate and the by-difference MoE."""
    t = dict(slope_ms)
    q = BUDGET_C_MS["qsa"] if qsa_c is None else qsa_c
    t["qsa"] = q
    known = sum(t.get(k, 0.0) for k in ("gdn", "ple", "commit", "host")) + q
    t["moe_incl_flat_by_difference"] = round(t["total"] - known, 4)
    t["budget"] = dict(BUDGET_C_MS)
    t["measured"] = [k for k in ("total", "commit", "host", "gdn", "ple") if k in t]
    return t


def combine(records: dict, qsa_c: float | None = None) -> dict:
    """``records``: ablate tag (None = the baseline, "gdn", "ple") -> that process's ``slope`` ms_per_extra_row.  c_GDN / c_PLE = baseline total slope - the ablated run's; the rest as ``terms``."""
    base = records[None]
    s = dict(total=base["total"], commit=base.get("commit", 0.0), host=base.get("host", 0.0))
    for tag in ("gdn", "ple"):
        if tag in records:
            s[tag] = round(base["total"] - records[tag]["total"], 4)
    return terms(s, qsa_c)


def read_slopes(paths: list) -> dict:
    """The ``slope`` record of each jsonl file, keyed by its ablate tag."""
    out = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if r.get("ev") == "slope":
                out[r.get("ablate")] = r["ms_per_extra_row"]
    return out


def verdict_lines(cells: dict, slope: dict | None = None) -> list:
    """``cells``: width -> dict(loop_ms, tokens_zero_ok, tokens_mixed_ok).  One line per gate; the last line is the overall G1 word: PASS only with every gate PASS and every token check ok."""
    lines, all_pass = [], True
    for w in sorted(cells, reverse=True):
        c = cells[w]
        b = band(w, c.get("loop_ms"))
        tok = c.get("tokens_zero_ok") and c.get("tokens_mixed_ok")
        gate = GATES_MS.get(w)
        lines.append(
            f"W={w} loop wall {c.get('loop_ms')} ms: {b}"
            + (
                f" (<= {gate[0]}"
                + (f", conditional <= {gate[1]}" if gate[1] else "")
                + (f", stop > {gate[2]}" if gate[2] else "")
                + ")"
                if gate
                else ""
            )
            + f"; tokens vs W=2 zero-draft {c.get('tokens_zero_ok')} mixed {c.get('tokens_mixed_ok')}"
        )
        all_pass &= tok is True and (b in ("PASS", "NA"))
    if slope and slope.get("total") is not None:
        lines.append(f"width slope c = {slope['total']:.3f} ms per extra row (loop wall); budget 0.84 (section 9, [E])")
    lines.append("G1 " + ("PASS" if all_pass else "NOT PASS (see the lines above)"))
    return lines


# ---- the device part -----------------------------------------------------------------------------------------------------------------------------------------
def parse(argv=None):
    from models.demos.blackhole.qwen4_35b_a3b.demo import decode_demo as dd

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=dd.ROOT)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--layers", type=int, default=dd.CFG.num_hidden_layers)
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--prompt-len", type=int, default=16)
    ap.add_argument("--prompts-file", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new-tokens", type=int, default=96)
    ap.add_argument(
        "--widths", default="8,6,5,4", help="widths to time, widest first; must be inside QWEN4_WIDE_WIDTHS"
    )
    ap.add_argument(
        "--ref-tokens",
        default=None,
        help="decode_demo --mtp --ring --tokens-out file of the production W = 2 path (same prompts); without it only the timing runs",
    )
    ap.add_argument("--no-mixed", action="store_true", help="skip the oracle-corrupted correctness run")
    ap.add_argument(
        "--ablate",
        choices=("gdn", "ple"),
        default=None,
        help="timing ablation (garbage tokens): sets QWEN4_WIDE_ABLATE and QWEN4_WIDE_TIMING_ONLY",
    )
    ap.add_argument(
        "--qsa-c",
        type=float,
        default=None,
        help="K-D's measured QSA ms per extra row (gd1 window); default the section-9 estimate",
    )
    ap.add_argument(
        "--trace-mb",
        type=int,
        default=768,
        help="trace region per device (several widths x the stage variants + one commit trace each)",
    )
    ap.add_argument("--l1-small", type=int, default=4096)
    ap.add_argument("--fused-trace", action="store_true")
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--out", default=None, help="append every record as one json line to this file")
    return ap.parse_args(argv)


def run(a):
    import torch

    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.demo import decode_demo as dd
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_wide import MtpWideModel

    if a.ablate:
        os.environ["QWEN4_WIDE_ABLATE"], os.environ["QWEN4_WIDE_TIMING_ONLY"] = a.ablate, "1"
    torch.set_num_threads(a.torch_threads)
    widths = [int(x) for x in a.widths.split(",")]
    W = WP.width_from_env()
    if W is None:
        raise SystemExit("QWEN4_WIDE=<W> (or QWEN4_DFL_K) must be set: the compile width")
    compiled = WP.widths_from_env(W)
    if any(w not in compiled for w in widths):
        raise SystemExit(f"--widths {widths} not inside the compiled widths {list(compiled)} (QWEN4_WIDE_WIDTHS)")
    B = a.users

    def rec(**k):
        print(json.dumps(k), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(k) + "\n")

    prompts = [p[: a.prompt_len] for p in dd.load_prompts(a)[:B]]
    if len(prompts) != B or len({len(p) for p in prompts}) != 1:
        raise SystemExit(f"need {B} prompts of one length (--prompt-len {a.prompt_len})")
    ref = json.load(open(a.ref_tokens)) if a.ref_tokens else None
    if ref is not None and (len(ref) < B or min(len(r) for r in ref[:B]) < a.new_tokens):
        raise SystemExit(f"--ref-tokens needs {B} users x >= {a.new_tokens} ids")
    M.apply_lever_defaults(
        B, v2=True, ring=True
    )  # the production lever defaults (+ the wide env bridge: QWEN4_WIDE / K2)
    mesh, ms, hooks = dd.open_ring(a)
    model = None
    try:
        opts = M.ModelOptions(
            live=B,
            context=a.context,
            split_trace=not a.fused_trace,
            use_trace=True,
            share_qsa_inputs=True,
            ple_mode=os.environ.get("QWEN4_PLE_MODE", "mmap"),
            mtp_lanes=True,
            ring_devices=len(dd.RING_CHIPS),
            mesh_chips=dd.RING_CHIPS,
        )
        kw = dict(
            chip=dd.RING_CHIPS[0],
            layer_ids=list(range(a.layers)),
            options=opts,
            hooks=hooks,
            log=lambda s: print("  " + s, flush=True),
        )
        kw.update(msl.ring_factories(ms, draft=False))
        ms.install()
        try:
            model = MtpWideModel(mesh, dd.CFG, a.root, **kw)
        finally:
            ms.uninstall()
        model.phase_s = {}
        rec(
            ev="built",
            build_s=round(model.build_s, 1),
            B=B,
            W=W,
            widths=list(compiled),
            ablate=a.ablate,
            layers=a.layers,
            new_tokens=a.new_tokens,
            prompt_len=a.prompt_len,
        )
        cells, vocab = {}, dd.CFG.vocab_size
        for w in widths:
            cell = dict(width=w)
            stamps, launch = [], []
            model.phase_s.clear()
            res = model.generate_wide(
                prompts,
                a.new_tokens,
                width=w,
                on_round=lambda r, ro: (stamps.append(time.perf_counter()), launch.append(ro.wall_s)),
            )
            walls = steady(stamps)
            loop = summarize_ms(walls)
            cell.update(loop=loop, loop_ms=loop.get("median"), launch_read=summarize_ms(launch[SKIP_ROUNDS:]), rounds=len(res.rounds), prefill_s=round(res.prefill_s, 2),
                        adv_hist=advance_histogram(res.rounds, w), host_phase_ms={k: round(statistics.median(v) * 1e3, 3) for k, v in model.phase_s.items() if len(v) > SKIP_ROUNDS})  # fmt: skip
            if ref is not None and not a.ablate:
                cmp0 = compare_tokens(res.tokens, ref[:B], a.new_tokens)
                cell.update(tokens_zero_ok=cmp0["ok"], tokens_zero=cmp0)
            if ref is not None and not a.ablate and not a.no_mixed:
                resm = model.generate_wide(
                    prompts, a.new_tokens, width=w, draft_hook=oracle_hook(ref[:B], B, w - 1, vocab)
                )
                cmpm = compare_tokens(resm.tokens, ref[:B], a.new_tokens)
                hist = advance_histogram(resm.rounds, w)
                cell.update(
                    tokens_mixed_ok=cmpm["ok"] and all(hist),
                    tokens_mixed=cmpm,
                    mixed_adv_hist=hist,
                    mixed_rounds=len(resm.rounds),
                )
            rnd, com, rnd_min, com_min = model.round_us(w, with_min=True)
            cell.update(replay_round_us=round(rnd, 1), replay_commit_us=round(com, 1), replay_total_ms=round((rnd + com) / 1e3, 3), replay_total_ms_min=round((rnd_min + com_min) / 1e3, 3),
                        stage_us=model.stage_us(w))  # fmt: skip
            cell["host_ms"] = (
                round(cell["loop_ms"] - cell["replay_total_ms"], 3) if cell.get("loop_ms") is not None else None
            )
            cells[w] = cell
            rec(ev="width", **cell)
        ws = sorted(cells)
        fits = {}
        for name, key in (
            ("total", "loop_ms"),
            ("round", "replay_round_us"),
            ("commit", "replay_commit_us"),
            ("host", "host_ms"),
        ):
            f = (
                fit_line(ws, [cells[w][key] / (1e3 if key.endswith("_us") else 1.0) for w in ws])
                if all(cells[w].get(key) is not None for w in ws)
                else None
            )
            if f is not None:
                fits[name] = round(f[0], 4)
        rec(ev="slope", ms_per_extra_row=fits, ablate=a.ablate)
        if not a.ablate:  # an ablated run is timing only (garbage tokens): no verdict, its slope goes to ``combine``
            for line in verdict_lines(
                {
                    w: dict(
                        loop_ms=c.get("loop_ms"),
                        tokens_zero_ok=c.get("tokens_zero_ok"),
                        tokens_mixed_ok=c.get("tokens_mixed_ok"),
                    )
                    for w, c in cells.items()
                },
                fits,
            ):
                rec(ev="verdict", line=line)
        bad = [w for w, c in cells.items() if c.get("tokens_zero_ok") is False or c.get("tokens_mixed_ok") is False]
        return 4 if bad else 0
    finally:
        if model is not None:
            model.close()
        msl.MeshSlices.reset_programs()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def main(argv=None):
    import faulthandler
    import signal

    faulthandler.register(
        signal.SIGTERM, all_threads=True, chain=True
    )  # a window's SIGTERM timeout leaves the stacks in the log
    argv = sys.argv[1:] if argv is None else argv
    if "--combine" in argv:  # host only: no ttnn import
        ap = argparse.ArgumentParser()
        ap.add_argument("--combine", nargs="+", required=True)
        ap.add_argument("--qsa-c", type=float, default=None)
        c = ap.parse_args(argv)
        print(json.dumps(combine(read_slopes(c.combine), c.qsa_c), indent=1))
        return 0
    return run(parse(argv))


if __name__ == "__main__":
    sys.exit(main())
