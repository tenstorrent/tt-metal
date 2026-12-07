# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GSM8K batch loop on the V2 MTP ring (D-254 relative gate; also the final-stack GSM8K regression check).

One process = one build with the flags of ONE arm (the environment decides: before D-274 nothing exported = the shipped default and ``QWEN4_QSA_KSPLIT=1 QWEN4_QSA_KSPLIT_X=50 QWEN4_MOE_STREAM=1`` = the K-split + K2a stack; since D-274 the stack is the B = 4 default, the OFF arm exports ``QWEN4_QSA_KSPLIT=0 QWEN4_MOE_STREAM=0``) that
runs a list of equal-length batches of 0-shot GSM8K prompts (``Question: {q}\\nAnswer:``, B = 4 users, 271 generated tokens: the b6 / D-52 protocol) through ``MtpV2Model.generate_mtp`` and dumps the tokens of
every batch (``<out>/b<k>.json``, written atomically, a re-run skips the dumped batches: resume).  The build is decode_demo's own (``--mtp --ring``): this script only swaps ``MtpV2Model.generate_mtp`` for a loop
over the batches, so the lever defaults, the ring, the hooks, the traces and the final report are exactly the validated ones.

    python gsm8k_v2_loop.py --make-manifest m.json [--B 4 --seed 0]                      (CPU: every GSM8K test question, equal-length batches, seeded order)
    python gsm8k_v2_loop.py --manifest m.json --ks 0-59 --out dir [--budget-s 840] -- [decode_demo flags]   (device: needs the ring; the decode_demo flags default to the V2 ring cell)

Batches are equal-length groups of questions (``generate_mtp`` needs B prompts of one length); the last batch of a length group is padded with repeats of its OWN members (dead lanes: scored never, ``real`` counts the
live ones).  The manifest order is a seeded shuffle of those batches, so any prefix is a random sample of the question set and the claims can take consecutive ranges.  The 2nd and later ``generate_mtp`` calls of a
process run on a warm model (``reset_state`` inside the call, traces already captured): after the batches the first one is run AGAIN and compared with its dump (``recheck.json``; and once after the 3rd batch, a mismatch there raises at once): a mismatch = state leaking
between calls.  ``gsm8k_pair.py`` scores two arms (and the OFF repeat) with the D-254 rule.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[
    6
]  # the repo root: run as a script, sys.path[0] is this directory, not the root (decode_demo does the same)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "prefill"))

NEW_TOKENS = 271
STAMP = "%Y-%m-%dT%H:%M:%SZ"


def parse_ks(spec: str) -> list[int]:
    """``0-59`` / ``0-39,60,70-71`` -> sorted batch indices (inclusive ranges)."""
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return sorted(out)


def build_manifest_from_ids(ids: list[list[int]], B: int = 4, seed: int = 0) -> dict:
    """Equal-length batches of ``ids`` (prompt token lists in dataset order) in a seeded random order: ``order[k] = dict(k, q [B], real, plen, ids [B][plen])``."""
    from b7_batches import equal_length_batches, stats

    batches = equal_length_batches([len(x) for x in ids], B)
    perm = random.Random(seed).sample(range(len(batches)), len(batches))
    order = []
    for k, i in enumerate(perm):
        b = dict(batches[i])
        b["k"], b["ids"] = k, [ids[q] for q in b["q"]]
        order.append(b)
    return dict(protocol="0-shot 'Question: {q}\\nAnswer:' (no chat template), 271 generated tokens", B=B, seed=seed,
                new_tokens=NEW_TOKENS, n_questions=len(ids), stats=stats(batches, B), order=order)  # fmt: skip


def build_manifest(B: int = 4, seed: int = 0) -> dict:
    from gsm8k_batches import load_all_rows

    rows, tk = load_all_rows()
    return build_manifest_from_ids([tk.encode(r[0]).ids for r in rows], B, seed)


def _dump(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def run_batches(generate, manifest: dict, ks: list[int], out: Path, budget_s: float | None = None, recheck: bool = True,
                first_kw: dict | None = None, log=print, early: int = 3) -> dict:  # fmt: skip
    """Run the manifest batches ``ks`` through ``generate(prompts, new_tokens, **kw) -> result(tokens, rounds, prefill_s)`` (kw = ``first_kw`` on the first call only), dump each, skip the dumped ones
    (the FIRST batch always runs: a dumped one is compared instead of overwritten), stop starting batches when ``budget_s`` could not hold one more.  -> summary dict (also ``out/loop_summary.json``).
    """
    out.mkdir(parents=True, exist_ok=True)
    B, nt, t0 = manifest["B"], manifest["new_tokens"], time.time()
    done, ran, secs, first_res, mism = [], [], [], None, []
    for i, k in enumerate(ks):
        f, b = out / f"b{k:04d}.json", manifest["order"][k]
        if f.exists() and i > 0:
            done.append(k)
            continue
        if budget_s is not None and ran and time.time() - t0 + 1.5 * max(secs) > budget_s:
            log(json.dumps(dict(ev="gsm_budget_stop", k=k, ran=len(ran), elapsed_s=round(time.time() - t0, 1))))
            break
        t1 = time.time()
        res = generate(b["ids"], nt, **((first_kw or {}) if i == 0 else {}))
        first_res = first_res or res
        dt = time.time() - t1
        toks = [list(map(int, t)) for t in res.tokens]
        assert len(toks) == B and all(len(t) == nt for t in toks), ("tokens", len(toks), [len(t) for t in toks])
        rec = dict(k=k, q=b["q"], real=b["real"], plen=b["plen"], tokens=toks, secs=round(dt, 2), prefill_s=round(res.prefill_s, 2),
                   rounds=len(res.rounds), acc=round(sum(sum(r["acc"]) for r in res.rounds) / max(1, len(res.rounds) * B), 4),
                   t=time.strftime(STAMP, time.gmtime()))  # fmt: skip
        if f.exists():  # the first batch of a resumed process: compare, never overwrite
            same = json.loads(f.read_text())["tokens"] == toks
            mism += [] if same else [k]
            log(json.dumps(dict(ev="gsm_resume_check", k=k, equal=same)))
        else:
            _dump(f, rec)
        ran.append(k)
        secs.append(dt)
        if (
            recheck and len(ran) == early
        ):  # fail fast: the first batch again, now on a model that has run ``early`` calls
            again = generate(manifest["order"][ks[0]]["ids"], nt)
            if [list(map(int, t)) for t in again.tokens] != json.loads((out / f"b{ks[0]:04d}.json").read_text())[
                "tokens"
            ]:
                raise RuntimeError(
                    f"generate_mtp state leak: batch {ks[0]} differs on its re-run after {early} calls (see {out})"
                )
        log(
            json.dumps(
                {
                    "ev": "gsm_batch",
                    **{x: rec[x] for x in ("k", "plen", "real", "secs", "prefill_s", "rounds", "acc")},
                    "n_done": len(ran),
                }
            )
        )
    summ = dict(ks_planned=len(ks), ran=ran, skipped_dumped=done, resume_mismatch=mism, secs_median=sorted(secs)[len(secs) // 2] if secs else None,
                elapsed_s=round(time.time() - t0, 1))  # fmt: skip
    if recheck and ran:
        k = ks[0]
        res = generate(manifest["order"][k]["ids"], nt)
        eq = [list(map(int, t)) for t in res.tokens] == json.loads((out / f"b{k:04d}.json").read_text())["tokens"]
        summ["recheck"] = dict(k=k, equal=eq, after_calls=len(ran))
        _dump(out / "recheck.json", summ["recheck"])
        log(json.dumps(dict(ev="gsm_recheck", **summ["recheck"])))
    _dump(out / "loop_summary.json", summ)
    return dict(summ, first=first_res)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--make-manifest", default=None)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest")
    ap.add_argument("--ks", default="0-59", help="batch indices of the manifest order, e.g. 0-59 or 0-39,80")
    ap.add_argument("--out")
    ap.add_argument("--budget-s", type=float, default=None)
    ap.add_argument("--no-recheck", action="store_true")
    a = ap.parse_args(argv[: argv.index("--")] if "--" in argv else argv)
    if a.make_manifest:
        m = build_manifest(a.B, a.seed)
        Path(a.make_manifest).write_text(json.dumps(m))
        print(json.dumps(m["stats"]))
        return 0
    if not (a.manifest and a.out):
        ap.error("--manifest and --out (or --make-manifest)")
    manifest, ks, out = json.loads(Path(a.manifest).read_text()), parse_ks(a.ks), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    first = manifest["order"][ks[0]]
    pf = out / "_first_prompts.json"
    pf.write_text(json.dumps(first["ids"]))
    defaults = [
        "--mtp",
        "--ring",
        "--live",
        str(manifest["B"]),
        "--new-tokens",
        str(manifest["new_tokens"]),
        "--trace-mb",
        "1024",
        "--layers",
        "40",
    ]
    sys.argv = ["decode_demo.py", *defaults, *rest, "--prompt-len", str(first["plen"]), "--prompts-file", str(pf),
                "--json", str(out / "summary.json"), "--tokens-out", str(out / "_first_tokens.json")]  # fmt: skip
    from models.demos.blackhole.qwen4_35b_a3b.demo import decode_demo
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2

    orig = mtp_v2.MtpV2Model.generate_mtp

    def loop(self, prompts, new_tokens, **kw):
        """decode_demo's one call (batch ks[0], ``on_round`` for its wall stamps) becomes the whole loop; its result (batch ks[0]) goes back to decode_demo's report."""
        r = run_batches(
            lambda p, n, **k: orig(self, p, n, **k),
            manifest,
            ks,
            out,
            a.budget_s,
            not a.no_recheck,
            kw,
            log=lambda s: print(s, flush=True),
        )
        return r["first"]

    mtp_v2.MtpV2Model.generate_mtp = loop
    decode_demo.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
