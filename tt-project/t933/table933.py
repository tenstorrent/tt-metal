# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t933: the per-request table of one plan's results.jsonl (drive_t933.py), and for plan `preset` the landing e2e's
verdict as RESULT.md.

  table933.py <out/plan dir>                       prints the table (markdown)
  table933.py <out/preset dir> --result <RESULT.md> <head>   also writes the verdict; exit 1 on a FAIL

Columns: seconds from the request to the first step's end, the mean dense and sparse forward (the stage's first
forward left out: it carries the set-up), render seconds (the pipeline call), programs the request added to the
device's program cache, the pipeline's own miss counts, adaLN rows written, the clip's frame count read back.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

SECONDS = {107: 4, 158: 6, 243: 10, 362: 15}


def frames_of(clip):
    if not clip or not Path(clip).exists():
        return None
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets",
         "-of", "csv=p=0", clip], capture_output=True, text=True)
    return int(out.stdout.strip() or 0) if out.returncode == 0 else 0


def row(r):
    s = r.get("step_s") or []
    log = " ".join(r.get("log", []))
    # under Sol with 3 dense steps a 4- or 8-forward clip runs forwards 1-3 dense and the rest sparse
    r["dense_s"] = round(sum(s[1:3]) / 2, 3) if len(s) >= 3 else None
    r["tail_s"] = round(sum(s[3:]) / len(s[3:]), 3) if len(s) > 3 else None
    r["ratio"] = round(r["tail_s"] / r["dense_s"], 3) if r["dense_s"] and r["tail_s"] else None
    r["rows"] = sum(int(n) for n in re.findall(r"adaLN tables: wrote (\d+) rows", log))
    r["captured"] = bool(re.search(r"captur", log, re.I))
    r["sol_line"] = "Sol-Attn" in log
    r["dense_line"] = "attention: dense ring" in log
    r["miss"] = sum(v for v in (r.get("misses") or {}).values() if isinstance(v, int))
    r["read_frames"] = frames_of(r.get("clip"))
    return r


def table(recs):
    head = "| # | request | phase | first step s | dense fwd s | later fwd s | later/dense | render s | programs added | misses | adaLN rows | clip frames |"
    lines = [head, "|" + "---|" * 12]
    for r in recs:
        if r.get("skipped"):
            lines.append(f"| {r['i']} | {r['tag']}: {SECONDS.get(r['frames'], r['frames'])} s {r['kind']}, {r['forwards']} fwd | {r['phase']} | skipped: {r['skipped']} |" + " |" * 8)
            continue
        what = f"{r['tag']}: {SECONDS.get(r['frames'], r['frames'])} s {r['kind']}, {r['forwards']} fwd, H3_SOL_ATTN {r['sol']}"
        clip = "-" if r["phase"] == "warm" else f"{r['read_frames']}/{r['frames']}"
        lines.append(
            f"| {r['i']} | {what} | {r['phase']} | {r.get('to_first_step_s')} | {r['dense_s']} | {r['tail_s']} | {r['ratio']} "
            f"| {r['wall_s']} | {r['programs_added']} | {r['miss']} | {r['rows']} | {clip} |"
            + (f" audio traces captured before it: {r['audio_capture_before_s']} s" if r.get("audio_capture_before_s") else "")
            + (f" ERROR {r['error'][:120]}" if r.get("error") else "")
        )
    return "\n".join(lines)


def preset_verdict(recs, head, where):
    by = {r["tag"]: r for r in recs}
    checks = []  # (clip, pass, why)

    def check(tag, ok, why):
        checks.append((tag, bool(ok), why))

    need = ["p6.cold", "p6.s0", "p10.cold", "p10.s0", "p6.back", "p10.back", "off6.cold", "off6.s0"]
    missing = [t for t in need if t not in by]
    if missing:
        check("plan", False, f"gens not run: {missing}")
    def clip_ok(r):
        return r["read_frames"] == r["frames"]
    if "p6.cold" in by:
        check("p6.cold", by["p6.cold"]["sol_line"] and "tau 1.13, dense steps 3, dense layers 0" in " ".join(by["p6.cold"]["log"]),
              "the default logs Sol-Attn (tau 1.13, dense steps 3, dense layers 0) with no H3_SOL_* set")
    if "p6.s0" in by:
        r = by["p6.s0"]
        check("p6.s0", r["ratio"] is not None and r["ratio"] < 0.9 and r["programs_added"] == 0 and not r["captured"] and clip_ok(r),
              f"6 s text, 8 forwards, default: forwards 4-8 at {r['ratio']} of forwards 2-3 (sparse under 0.9), "
              f"{r['programs_added']} programs added, {r['read_frames']} frames, {r['wall_s']} s")
    if "p10.s0" in by:
        r = by["p10.s0"]
        check("p10.s0", r["ratio"] is not None and r["ratio"] > 0.95 and r["programs_added"] == 0 and not r["captured"] and clip_ok(r),
              f"10 s text, 8 forwards, default: every step dense (forwards 4-8 at {r['ratio']} of 2-3), "
              f"{r['programs_added']} programs added, capture lines: {'yes' if r['captured'] else 'no'}, {r['read_frames']} frames, {r['wall_s']} s")
    for tag, was in (("p6.back", "p6.s0"), ("p10.back", "p10.s0")):
        if tag in by and was in by:
            r, w = by[tag], by[was]
            check(tag, r["programs_added"] == 0 and not r["captured"] and r["wall_s"] < 1.1 * w["wall_s"] and clip_ok(r),
                  f"after a change of length: {r['wall_s']} s against {w['wall_s']} s, {r['programs_added']} programs added")
    if "off6.s0" in by and "off6.cold" in by:
        r = by["off6.s0"]
        check("off6.s0", r["ratio"] is not None and r["ratio"] > 0.95 and clip_ok(r),
              f"H3_SOL_ATTN=0: every step dense (forwards 4-8 at {r['ratio']} of 2-3), {r['read_frames']} frames, {r['wall_s']} s")
    errors = [f"{r['tag']}: {r['error']}" for r in recs if r.get("error")]
    ok = all(c[1] for c in checks) and not errors
    served = [by[t] for t in ("p6.s0", "p10.s0", "p6.back", "p10.back") if t in by]
    capture = any(r["captured"] or r["programs_added"] for r in served)
    job = next((r.get("job") for r in recs if r.get("job")), "?")
    text = [
        f"# Preset landing e2e on {head}: {'PASS' if ok else 'FAIL'}",
        "",
        f"- head: {head} (task 929's branch head; holds 901b3b059a6a and origin/ltx-rt 006e48b30d3)",
        f"- blx04 broker job: {job} (preemptable, 600 s limit, one model load), 10Eros-Max Turbo (v1t.safetensors), task t2va,",
        "  1344x768, fox prompt, 8 forwards, no H3_SOL_* set; warm-up: one clip of each length with audio decoded untraced,",
        "  then the audio trace of each length captured (the pipeline's own warm-up order), then the served clips",
        f"- trace capture at request time: {'yes' if capture else 'no'} (programs added to the device's program cache and",
        "  capture log lines of the served clips p6.s0, p10.s0, p6.back, p10.back)",
        f"- results: {where}/results.jsonl, clips in {where}/clips/, log {where}/batch/run.log",
        "",
        "| clip | verdict | what was checked |",
        "|---|---|---|",
        *[f"| {tag} | {'PASS' if good else 'FAIL'} | {why} |" for tag, good, why in checks],
        *[f"| error | FAIL | {e} |" for e in errors],
        "",
        table(recs),
        "",
    ]
    return ok, "\n".join(text)


def main(argv):
    where = Path(argv[1])
    recs = [row(json.loads(line)) for line in (where / "results.jsonl").read_text().splitlines() if line.strip()]
    if "--result" in argv:
        out, head = argv[argv.index("--result") + 1], argv[argv.index("--result") + 2]
        ok, text = preset_verdict(recs, head, where)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text)
        print(text)
        return 0 if ok else 1
    print(table(recs))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
