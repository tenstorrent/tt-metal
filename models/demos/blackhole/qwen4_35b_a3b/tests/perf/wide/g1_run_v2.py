# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H G1 runner v2 (D-720 / D-723; g1_run.py is the frozen v1 whose first window gave rc 4): two harness fixes, same model, same cells.

1. TOKEN GATE.  The v1 gate compared with ``decode_demo --ring --mtp`` (the production W = 2 path): its first emitted token already differed for two of four random-id prompts (near-flat logits: the production run has the
   K-split QSA + the K2a MoE stream + the k = 1 levers on, the wide round has none of them, so the bf16 accumulation order differs).  The wide path itself was consistent (the same ids at every width, zero and mixed drafts).
   v2 gates on that consistency: the REFERENCE is the same ``MtpWideModel`` at its NARROWEST compiled width (zero drafts; it is also the warm pass); the gate is: at every width, the zero-draft run AND the oracle-corrupted
   run (the forced drafts, every advance 1 .. w) emit exactly the reference ids.  ``--ref-tokens <decode_demo file> ...`` is only INFORMATIONAL now (``info`` events: first-token agreement per user; not a gate).
2. COLD ARTIFACT.  v1's W = 8 (the first width run) paid the mmap-backed PLE table's cold page reads (ple_rows 26.7 ms per round vs 0.85 at W = 6, prefill 14.0 s vs 1.2 s) and the first eager program creation.  v2 builds with
   ``ple_warm`` (``PleTable.warm``, the production default of ``ModelOptions.best``: QWEN4_PLE_WARM=0 opts out), runs the reference pass (all programs, the traces of the narrowest width and every PLE row the run touches) BEFORE
   any timed width, and flags a width whose loop wall is > 10 % off the leave-one-out linear model of the others (``cold_suspect``).  ``expected_loop_ms`` = replay-only round + commit + the host time extrapolated from the other widths.
3. STUB LABEL.  ``QWEN4_WIDE_GDN`` (serial | chunk; read by K-A's tree, NOT by this one: here the GDN is always the serial stand-in) labels the verdict: with the stub the timing bands are informational (``G1 STUB``), the
   gate is the tokens; with ``chunk`` the bands of v1 apply (W = 8 <= 27.1 ms, 28.9 conditional, stop 31.7; W = 6 <= 23.6; W = 5 <= 21.9).

    PYTHONPATH=<tree> python g1_run_v2.py --out cells.jsonl [--ref-tokens ref.json ...] [--ablate gdn|ple] [--widths 8,6,5,4] [--prompts-file p.json]

Pure helpers first (host tested: tests/test_g1_run_no_device.py); the device part is ``run``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path


def _load_v1():
    spec = importlib.util.spec_from_file_location("g1_run_v1", Path(__file__).with_name("g1_run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g1 = _load_v1()  # the frozen v1: pattern / oracle / comparison / statistics / bands / terms
COLD_TOL = 0.10


# ---- pure helpers --------------------------------------------------------------------------------------------------------------------------------------------
def info_compare(ref_run: list, files: dict, n: int) -> list:
    """INFORMATIONAL comparison of the in-process reference ids with decode_demo token files (label -> ids): first-token agreement per user and the first mismatch index per user (None = equal over ``n`` ids).  Never a gate."""
    lines = []
    for label, toks in files.items():
        users = min(len(ref_run), len(toks))
        c = g1.compare_tokens(ref_run[:users], toks[:users], n)
        first = {m["user"]: m["first"] for m in c["mismatches"]}
        lines.append(
            dict(
                label=label,
                users=users,
                first_token_equal=sum(1 for u in range(users) if ref_run[u][:1] == toks[u][:1]),
                ok=c["ok"],
                first_mismatch=[first.get(u) for u in range(users)],
            )
        )
    return lines


def expected_loop_ms(cells: dict, w: int) -> float | None:
    """The steady loop wall of width ``w`` from its OWN replay-only round + commit and the host time (loop - replay) extrapolated linearly from the OTHER widths (needs >= 2 of them)."""
    c = cells.get(w)
    others = [x for x in sorted(cells) if x != w and cells[x].get("host_ms") is not None]
    if c is None or c.get("replay_total_ms") is None or len(others) < 2:
        return None
    slope, icpt = g1.fit_line(others, [cells[x]["host_ms"] for x in others])
    return round(c["replay_total_ms"] + icpt + slope * w, 3)


def cold_check(cells: dict, tol: float = COLD_TOL) -> dict:
    """A width is ``suspect`` (cold PLE pages / first programs: not a measurement) when the OTHER widths (>= 3) lie on one straight line within ``tol / 2`` and it is more than ``tol`` off that line.  One outlier
    never flags its neighbours (the ambiguity of a plain leave-one-out)."""
    out = {}
    for w, c in cells.items():
        others = [x for x in sorted(cells) if x != w and cells[x].get("loop_ms") is not None]
        if c.get("loop_ms") is None or len(others) < 3:
            continue
        slope, icpt = g1.fit_line(others, [cells[x]["loop_ms"] for x in others])
        resid = max(abs(cells[x]["loop_ms"] / (icpt + slope * x) - 1) for x in others)
        pred = icpt + slope * w
        dev = c["loop_ms"] / pred - 1
        out[w] = dict(
            measured=c["loop_ms"],
            predicted=round(pred, 3),
            dev=round(dev, 3),
            others_resid=round(resid, 4),
            suspect=resid <= tol / 2 and abs(dev) > tol,
        )
    return out


def verdict_lines_v2(cells: dict, ref_w: int, gdn: str, slope: dict | None = None, info: list | None = None) -> list:
    """``cells``: width -> dict(loop_ms, tokens_zero_ok, tokens_mixed_ok).  The tokens are the gate (vs the W = ``ref_w`` zero-draft reference); the timing bands are the gate only with ``gdn == "chunk"``."""
    stub = gdn != "chunk"
    lines = [
        f"GDN path: {gdn}"
        + (
            " (serial gdn_step stand-in: the timing bands below are informational, c is NOT the chunked kernel's)"
            if stub
            else ""
        )
    ]
    tokens_ok, bands_ok = True, True
    for w in sorted(cells, reverse=True):
        c = cells[w]
        b = g1.band(w, c.get("loop_ms"))
        gate = g1.GATES_MS.get(w)
        lines.append(
            f"W={w} loop wall {c.get('loop_ms')} ms: {'STUB-' + b if stub else b}"
            + (
                f" (<= {gate[0]}"
                + (f", conditional <= {gate[1]}" if gate[1] else "")
                + (f", stop > {gate[2]}" if gate[2] else "")
                + ")"
                if gate
                else ""
            )
            + f"; tokens == the W={ref_w} reference: zero-draft {c.get('tokens_zero_ok')} mixed {c.get('tokens_mixed_ok')}"
        )
        tokens_ok &= c.get("tokens_zero_ok") is True and c.get("tokens_mixed_ok") is True
        bands_ok &= b in ("PASS", "NA")
    for i in info or []:
        lines.append(
            f"info (not a gate) vs {i['label']}: first token equal for {i['first_token_equal']}/{i['users']} users, first mismatch index per user {i['first_mismatch']}"
        )
    if slope and slope.get("total") is not None:
        lines.append(
            f"width slope c = {slope['total']:.3f} ms per extra row (loop wall)"
            + (" [serial stub]" if stub else "; budget 0.84 (section 9, [E])")
        )
    if stub:
        lines.append(
            "G1 STUB: tokens " + ("PASS" if tokens_ok else "FAIL") + " (timing informational: the serial-GDN stand-in)"
        )
    else:
        lines.append("G1 " + ("PASS" if tokens_ok and bands_ok else "NOT PASS (see the lines above)"))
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
    ap.add_argument(
        "--prompts-file",
        default=None,
        help="json list of token-id lists or of texts (decode_demo's loader); default: random ids (--seed)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new-tokens", type=int, default=96)
    ap.add_argument(
        "--widths",
        default="8,6,5,4",
        help="widths to time, widest first; inside QWEN4_WIDE_WIDTHS; the reference width is the narrowest COMPILED one",
    )
    ap.add_argument(
        "--ref-tokens",
        nargs="*",
        default=[],
        help="decode_demo --mtp --ring --tokens-out files (same prompts), INFORMATIONAL only",
    )
    ap.add_argument("--no-mixed", action="store_true", help="skip the oracle-corrupted run")
    ap.add_argument(
        "--ablate",
        choices=("gdn", "ple"),
        default=None,
        help="timing ablation (garbage tokens): QWEN4_WIDE_ABLATE + QWEN4_WIDE_TIMING_ONLY",
    )
    ap.add_argument("--trace-mb", type=int, default=768, help="trace region per device")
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
    ref_w, B, gdn = min(compiled), a.users, os.environ.get("QWEN4_WIDE_GDN", "serial")

    def rec(**k):
        print(json.dumps(k), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(k) + "\n")

    prompts = [p[: a.prompt_len] for p in dd.load_prompts(a)[:B]]
    if len(prompts) != B or {len(p) for p in prompts} != {a.prompt_len}:
        raise SystemExit(f"need {B} prompts of exactly {a.prompt_len} ids (--prompt-len / --prompts-file)")
    files = {Path(p).name: json.load(open(p)) for p in a.ref_tokens}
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
            ple_warm=os.environ.get("QWEN4_PLE_WARM", "1")
            == "1",  # v2: the whole PLE table page-cache resident before the first round (v1 left it cold)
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
        ple_tab = getattr(getattr(model.parts, "ple_host", None), "table", None)
        rec(ev="built", v=2, build_s=round(model.build_s, 1), B=B, W=W, widths=list(compiled), ref_w=ref_w, gdn=gdn, ablate=a.ablate, layers=a.layers, new_tokens=a.new_tokens, prompt_len=a.prompt_len,
            ple_warm=getattr(model.parts, "ple_warm_info", None), ple_resident=None if ple_tab is None else round(ple_tab.resident_fraction(), 4))  # fmt: skip
        # the reference pass: the narrowest width, zero drafts: the reference ids AND the warm pass (programs, the traces of that width, every PLE row this run touches)
        t0 = time.perf_counter()
        ref = model.generate_wide(prompts, a.new_tokens, width=ref_w).tokens
        rec(ev="reference", width=ref_w, secs=round(time.perf_counter() - t0, 2), first_ids=[t[:4] for t in ref])
        info = info_compare(ref, files, a.new_tokens)
        for i in info:
            rec(ev="info", **i)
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
            loop = g1.summarize_ms(g1.steady(stamps))
            cell.update(loop=loop, loop_ms=loop.get("median"), launch_read=g1.summarize_ms(launch[g1.SKIP_ROUNDS :]), rounds=len(res.rounds), prefill_s=round(res.prefill_s, 2),
                        adv_hist=g1.advance_histogram(res.rounds, w), host_phase_ms={k: round(statistics.median(v) * 1e3, 3) for k, v in model.phase_s.items() if len(v) > g1.SKIP_ROUNDS})  # fmt: skip
            if not a.ablate:
                zero = g1.compare_tokens(res.tokens, ref, a.new_tokens)
                cell.update(tokens_zero_ok=zero["ok"], **({} if zero["ok"] else dict(tokens_zero=zero)))
                if not a.no_mixed:
                    resm = model.generate_wide(
                        prompts, a.new_tokens, width=w, draft_hook=g1.oracle_hook(ref, B, w - 1, vocab)
                    )
                    mixed = g1.compare_tokens(resm.tokens, ref, a.new_tokens)
                    hist = g1.advance_histogram(resm.rounds, w)
                    cell.update(
                        tokens_mixed_ok=mixed["ok"] and all(hist),
                        mixed_adv_hist=hist,
                        mixed_rounds=len(resm.rounds),
                        **({} if mixed["ok"] else dict(tokens_mixed=mixed)),
                    )
            rnd, com, rnd_min, com_min = model.round_us(w, with_min=True)
            cell.update(replay_round_us=round(rnd, 1), replay_commit_us=round(com, 1), replay_total_ms=round((rnd + com) / 1e3, 3), replay_total_ms_min=round((rnd_min + com_min) / 1e3, 3),
                        stage_us=model.stage_us(w))  # fmt: skip
            cell["host_ms"] = (
                round(cell["loop_ms"] - cell["replay_total_ms"], 3) if cell.get("loop_ms") is not None else None
            )
            cells[w] = cell
            rec(ev="width", **cell)
        ws, fits = sorted(cells), {}
        for w, c in cold_check(cells).items():
            if c["suspect"]:
                rec(ev="cold_suspect", width=w, **c, expected_loop_ms=expected_loop_ms(cells, w))
        rec(ev="expected", expected_loop_ms={w: expected_loop_ms(cells, w) for w in ws})
        for name, key in (
            ("total", "loop_ms"),
            ("round", "replay_round_us"),
            ("commit", "replay_commit_us"),
            ("host", "host_ms"),
        ):
            if all(cells[w].get(key) is not None for w in ws) and len(ws) > 1:
                fits[name] = round(
                    g1.fit_line(ws, [cells[w][key] / (1e3 if key.endswith("_us") else 1.0) for w in ws])[0], 4
                )
        rec(ev="slope", ms_per_extra_row=fits, ablate=a.ablate, gdn=gdn)
        if (
            a.ablate
        ):  # an ablated run is timing only (garbage tokens): no verdict; its slope goes to ``g1_run.py --combine``
            return 0
        cut = {w: {k: c.get(k) for k in ("loop_ms", "tokens_zero_ok", "tokens_mixed_ok")} for w, c in cells.items()}
        for line in verdict_lines_v2(cut, ref_w, gdn, fits, info):
            rec(ev="verdict", line=line)
        bad = [
            w
            for w, c in cells.items()
            if c.get("tokens_zero_ok") is not True or (not a.no_mixed and c.get("tokens_mixed_ok") is not True)
        ]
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
    if "--combine" in argv:  # host only: no ttnn import (the v1 combine: slopes of the baseline + ablation cell files)
        return g1.main(argv)
    return run(parse(argv))


if __name__ == "__main__":
    sys.exit(main())
