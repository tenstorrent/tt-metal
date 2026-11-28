#!/usr/bin/env python3
"""Task 857's last step, run model-free once gate857 has ended: on PUSHED write the final hand-off, tell sulphur
and record the landing; on any other verdict exit 1 so the task wakes and judges. Safe to run twice.
`finish857.py --dry TABLE.json` prints the hand-off for that table and changes nothing."""
import json, os, re, subprocess, sys

P = "/home/smarton/fasth3/tt-metal/tt-project"
D = f"{P}/t857"
TTP = f"{P}/harness/bin/ttp"
HEAD = "006e48b30d37628099290cab727142536ebf1302"
OFF = "MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2, MINIMAX_H3_QKV_MM_FIDELITY=hifi2"
SHEET = "/home/smarton/fasth3/private/matmul-sheet/index.html"
GAP = "/home/smarton/fasth3/private/gap-table/index.html"


def run(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return r.returncode, (r.stdout + r.stderr).strip()


def main():
    dry = len(sys.argv) > 2 and sys.argv[1] == "--dry"
    if dry:
        last, table_path, job = "2026-11-27 00:00:00 PST PUSHED (dry run)", sys.argv[2], "905"
    else:
        lines = open(f"{D}/gate857.verdict").read().strip().splitlines()
        last, table_path = (lines[-1] if lines else ""), f"{D}/gate857.table.json"
        if " PUSHED " not in last:
            print("gate857 did not push:", *lines[-6:], sep="\n")
            return 1
        job = (re.findall(r"submitted job (\d+)", open(f"{P}/state/runs/3266/chain857b.log").read()) or ["?"])[-1]
    when = last[11:16] + " PST 11-27"
    t = json.load(open(table_path))
    arms, g = t["arms"], t["gains"]
    ms = {a: arms[a]["steady_ms_mean"] for a in ("off", "mid", "default")}
    mean = lambda a, k: sum(c[k] for c in arms[a]["clips"]) / len(arms[a]["clips"])
    den = {a: mean(a, "denoise_s") for a in ms}
    walls = {a: " / ".join(f"{c['wall_s']:.2f}" for c in arms[a]["clips"]) for a in ms}
    c = min(arms["default"]["clips"], key=lambda c: c["wall_s"])
    parts = c["encoder_s"] + c["denoise_s"] + c["audio_s"] + c["vae_s"]
    saved = den["off"] - den["default"]
    numbers = (
        f"10Eros-Max, 10 s 1344x768, 8 steps, text job, blx04 job {job} on the landed head, 2 warm clips an arm: "
        f"{ms['off']:.0f} ms a steady step with both off, {ms['mid']:.0f} with LoFi on ({g['lofi_off_to_mid_ms']:.0f} "
        f"ms gained), {ms['default']:.0f} with the balanced pins too ({g['pins_mid_to_default_ms']:.0f} ms more; "
        f"{g['both_ms']:.0f} ms together, {ms['off'] / ms['default']:.3f}x). Denoise {den['off']:.2f} -> "
        f"{den['default']:.2f} s, so {saved:.2f} s saved a clip; whole clip {walls['off']} s off, {walls['default']} s "
        f"default."
    )
    reconcile = (
        f"Reconcile (default, seed {c['seed']}): steps sum {c['steps_sum_s']:.3f} s of a {c['denoise_s']:.3f} s "
        f"denoise; encoder {c['encoder_s']:.3f} + denoise {c['denoise_s']:.3f} + audio {c['audio_s']:.3f} + VAE "
        f"{c['vae_s']:.3f} = {parts:.3f} s of a {c['wall_s']:.3f} s clip ({c['wall_s'] - parts:.3f} s other)."
    )
    message = (
        f"Task #857: task #769's two matmul gains are on ltx-rt and on by default since {when} (commits 048cb852138 "
        f"and 006e48b30d3): balanced all-gather matmul pins for to_qkv and FF up, and LoFi for those matmuls on "
        f"pruned checkpoints. {numbers} {reconcile} Gap: the clip is {c['wall_s']:.1f} s against NVIDIA's 3.7 s; the "
        f"gap table's matmul row said 1.2-1.4 s a clip and this box measured {saved:.2f} s (exabox in task #769: "
        f"1.39 s); the open cuts are in {GAP}. Quality: task #769's 5 seeds (no VBench dimension lower outside the "
        f"seed spread, no seams, audio unchanged by its own measures), and this job's default clip matches the "
        f"clip whose frames were looked at; sheet {SHEET}. Off switches: {OFF}. Sulphur has the commit and switches."
    )
    result = {
        "status": "done",
        "outcome": "landed",
        "summary": f"Landed {HEAD[:11]} on origin/ltx-rt ({last[24:]}). {numbers} {reconcile} CPU tests: the two "
        f"test files 23 passed; ttp checks passed on the head (run 3266). Sheet: {SHEET}.",
        "message": message,
        "cells": {k: "done" for k in "sheet pick cpu_tests checks build e2e_default_10s e2e_off_10s push".split()},
        "metrics": {"landed": HEAD, "job": job, "box": "blx04", **{f"{a}_ms_step": v for a, v in ms.items()}, **g,
                    "denoise_saved_s": round(saved, 3), "default_clip_s": c["wall_s"], "target_s": 3.7},
        "artifacts": [f"{D}/gate857.table.json", f"{D}/gate857.verdict", SHEET, "/home/smarton/fasth3/data/t857/out_land2/"],
        "self_check": "gate857 pushed only after: chain exit 0, each arm's switches read back, at least 38 ms a step "
        "per stage, the default clip within 35 dB of the looked-at one on every frame, ttp checks passed, ltx-rt "
        "unchanged. finish857.py was dry-run on job 905's table. The added tests are task 769's reviewed ones "
        "(23 passed on the head). The sheet's landing table was not rebuilt: the arm table is in this hand-off.",
    }
    if dry:
        print(json.dumps(result, indent=1))
        return 0
    notes = []
    if not os.path.exists(f"{D}/sulphur-note.done"):
        rc, out = run(TTP, "note", "--to", "sulphur",
                      f"FastH3 data, not an order: ltx-rt now has commits 048cb852138 and 006e48b30d3, on by default "
                      f"for H3 on Blackhole: balanced all-gather matmul pins for to_qkv and FF up (act only on the "
                      f"bucketed path, MINIMAX_H3_DYNAMIC_LENGTH=0) and LoFi for those matmuls on pruned checkpoints "
                      f"(10Eros-Max). Off switches: {OFF}. {numbers} [Authored by AI]")
        notes.append(f"note to sulphur rc {rc}: {out[-200:]}")
        if rc != 0:  # the message says sulphur has it: the wake sends the note and hands off
            print(notes[-1])
            return 1
        open(f"{D}/sulphur-note.done", "w").write(out + "\n")
    if not os.path.exists(f"{D}/superseded.done"):
        rc, out = run(TTP, "task", "FastH3", "superseded", "769", HEAD)
        notes.append(f"superseded 769 rc {rc}")
        if rc == 0:
            open(f"{D}/superseded.done", "w").write(out + "\n")
    json.dump({"landed": HEAD, "verdict": last, "job": job, "arms": arms, "gains": g}, open(f"{D}/landing.json", "w"), indent=1)
    notes.append("o93 progress rc %d" % run(TTP, "obligation", "progress", "o93", f"#857 landed {HEAD[:11]} on ltx-rt; blx04 job {job}: {g['both_ms']} ms a step, {saved:.2f} s a 10 s clip")[0])
    notes.append("tp-commit rc %d" % run(f"{P}/harness/bin/tp-commit", "tt-project: t857 landing record",
                                         *(f"tt-project/t857/{f}" for f in ("landing.json", "gate857.table.json", "gate857.verdict")))[0])
    result["summary"] += " " + "; ".join(notes) + "."
    json.dump(result, open(os.environ["TTP_RESULT"], "w"), indent=1)
    print("\n".join(notes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
