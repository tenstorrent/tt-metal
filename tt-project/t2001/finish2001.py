#!/usr/bin/env python3
"""Task 2001: the steps left once the Flash chain (t2001-chain4) has ended, run model-free as the wait's on_pass_cmd.

    python3 -I -B tt-project/t2001/finish2001.py [--dry]

Delivers arm h (Flash) into /home/smarton/relayer-momo/mallow with the reader on this host (no word error: the host
with the recogniser, yyz2-c31u02, has no route and is Quad's until 22:30 PST), checks line h of ROWS.txt and the h
block of INDEX.txt, posts the rows note once and writes the `done` hand-off to $TTP_RESULT. Safe to run twice:
deliver2001.py skips delivered arms and only rewrites ROWS.txt and INDEX.txt; the note and the receipts go out once
(marker files in the data folder). Any doubt (no Flash clip, the deliver failed, a row or an INDEX line not as
expected): exit 1 with the reason and the log tails, so a model run reads them. --dry: build and print the hand-off
from the files as they are (line h may be absent), deliver nothing, post nothing, write nothing.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

R = Path("/home/smarton/fasth3/tt-metal")
K = R / "tt-project/t2001"
Q = Path("/home/smarton/fasth3/data/t2001")
M = Path("/home/smarton/relayer-momo/mallow")
TTP = R / "tt-project/harness/bin/ttp"
NAMES = ["a-erosmax-fast-bad", "b-erosmax-fast-fixed", "c-old10eros-4", "d-lightx2v-4", "e-hyperflow-8", "f-h3-full-50", "g-console-lightx2v", "h-flash-6"]
NUM = r"(-?\d+\.\d+)"
ROW = re.compile(rf"^(\S+)\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}\s+(\d+)\s+{NUM}\s+(not read|\d+\.\d+)$")
WORDS = 14


def tail(p, n=6):
    try:
        return [f"  {p.name}: {ln[:300]}" for ln in p.read_text(errors="replace").splitlines()[-n:]]
    except OSError:
        return [f"  {p.name}: not there"]


def stop(why):
    print("finish2001: NOT finished: " + why)
    for p in (Q / "chain-steps.log", R / "tt-project/state/runs/8054/t2001-chain4.log", Q / "finish-deliver.log"):
        print("\n".join(tail(p)))
    sys.exit(1)


def rows():
    out = {}
    for ln in (M / "ROWS.txt").read_text().splitlines():
        m = ROW.match(ln.rstrip())
        if m and m.group(1) in NAMES:
            t = m.groups()
            out[t[0]] = {"side": [float(x) for x in t[1:5]], "lufs": float(t[5]), "peak": float(t[6]), "clipped": int(t[7]), "hi": float(t[8]),
                         "werr": None if t[9] == "not read" else float(t[9])}
    return out


def side(r):
    return " / ".join(f"{v:.2f}" for v in r["side"])


def words(r):
    if r["werr"] is None:
        return "words not read yet"
    n = round(r["werr"] * WORDS)
    return f"all {WORDS} words read" if n == 0 else f"{n} of {WORDS} words misread"


def level(r):
    return f"{r['lufs']:.2f} LUFS, peak {r['peak']:.2f} dBFS, {r['clipped']} clipped samples, {words(r)}"


def index_block(name):
    L = (M / "INDEX.txt").read_text().splitlines()
    if name not in L:
        return None
    i = L.index(name)
    j = next((k for k in range(i + 1, len(L)) if not L[k].strip()), len(L))
    return L[i:j]


def once(mark, cmd):
    """Run a ttp command once; a marker file keeps a second run of this script from repeating it."""
    p = Q / mark
    if p.is_file():
        return p.read_text().strip() or "sent"
    r = subprocess.run([str(TTP)] + cmd, cwd=R, timeout=120, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    res = "sent" if r.returncode == 0 else f"not sent (rc {r.returncode}: {r.stdout.strip()[-160:]})"
    if r.returncode == 0:
        p.write_text(res + "\n")
    print(f"finish2001: ttp {cmd[0]} {cmd[1] if len(cmd) > 1 else ''}: {res}")
    return res


def main():
    dry = "--dry" in sys.argv[1:]
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    now = time.strftime("%H:%M %Z")
    if not dry:
        if not (Q / "out/fl/done-fl6-s42.json").is_file() or not (Q / "out/fl/clip-fl6-s42.mp4").is_file():
            stop("the Flash clip is not there (out/fl/done-fl6-s42.json or clip-fl6-s42.mp4): the chain ended without it")
        env = dict(os.environ, READ2001_LOCAL="1")
        with open(Q / "finish-deliver.log", "w") as f:
            rc = subprocess.run([sys.executable, "-I", "-B", str(K / "deliver2001.py")], cwd=R, env=env, timeout=540, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            stop(f"deliver2001.py ended with rc {rc}")
    rw = rows()
    lost = [n for n in NAMES if n not in rw and not (dry and n == "h-flash-6")]
    if lost:
        stop("ROWS.txt has no row for " + ", ".join(lost))
    h = rw.get("h-flash-6")
    blk = index_block("h-flash-6") or []
    if not dry:
        text = "\n".join(blk)
        for want in ("box: blx04", "commit: c3aa12b56948", "seed: 42", "h-flash-6.mp4", "h-flash-6.wav", "h-flash-6.png"):
            if want not in text:
                stop(f"the h block of INDEX.txt lacks '{want}'")
        if "broker job: not recorded" in text or "keys: none recorded" in text or "DIFFERS" in text:
            stop("the h block of INDEX.txt has no broker job, no keys or a commit that differs: " + " | ".join(x.strip() for x in blk[:12])[:400])
        for ext in ("mp4", "wav", "png"):
            if not (M / f"h-flash-6.{ext}").is_file():
                stop(f"h-flash-6.{ext} is not in {M}")
    a, b, f, g = rw["a-erosmax-fast-bad"], rw["b-erosmax-fast-fixed"], rw["f-h3-full-50"], rw["g-console-lightx2v"]
    job = next((x.split(":", 1)[1].strip() for x in blk if x.strip().startswith("broker job:")), "see INDEX.txt")
    hs = side(h) if h else "(dry run: no row yet)"
    hl = level(h) if h else "(dry run: no row yet)"
    noread = [n for n in NAMES if n in rw and rw[n]["werr"] is None]
    message = (
        f"The mallow set is complete in {M}/: eight clips, each with its mp4, wav and picture (waveform and spectrogram of left, right, mid and side, "
        "same scales in every picture), listed in ROWS.txt and INDEX.txt. The arms: ErosMax fast as served (broken), ErosMax fast with the fix, old 10Eros "
        "at 4 forwards (assumed to be the model of the first render; nobody confirmed it), LightX2V 4, HyperFlow 8, full H3 at 50 steps, Console (its "
        "LightX2V model, one request) and Flash as served (6 forwards). Same prompt, same picture at both ends, seed 42, 10 s.\n\n"
        f"Side against mid on speech, in dB (whole / 1-2 kHz / 2-4 kHz / voice band): broken {side(a)}; fixed {side(b)}; full H3 {side(f)}; "
        f"Console {side(g)}; Flash {hs}.\n"
        f"Level: broken {level(a)}; fixed {level(b)}; full H3 {level(f)}; Console {level(g)}; Flash {hl}.\n\n"
        + ("Missing: the word check (how many of the 14 spoken words a speech recogniser reads back) for " + " and ".join("the Console clip" if n.startswith("g-") else "the Flash clip" if n.startswith("h-") else n for n in noread)
           + ". The host with the speech recogniser (yyz2-c31u02) has had no route since 13:37 PST and Quad uses it until 22:30 PST, so these clips were read "
           "on the project host with the same reader, which gives every row but that one; it is added once that host answers. " if noread else "")
        + "Chili is not in the folder: the owner's agent adds it on the page.\n\n"
        "The Flash clip is the raw pipeline output like the other clips of ours (serving's post steps are not applied); the Console clip is the file "
        "Console returned. Rows and pictures only; I make no call on which clip sounds better.")
    summary = (
        f"All eight mallow arms are in {M}/ (a bad, b fixed, c old 10Eros 4 'assumed', d LightX2V 4, e HyperFlow 8, f full H3 50, g Console, h Flash 6; mp4, wav, png "
        f"each; ROWS.txt and INDEX.txt rewritten {now}). Flash (order o1079) was rendered on blx04 through its broker ({job}) and delivered by "
        "tt-project/t2001/finish2001.py, the wait's on_pass_cmd, with no model run. "
        f"Side against mid whole: bad {a['side'][0]:.2f} dB, fixed {b['side'][0]:.2f} dB, full H3 {f['side'][0]:.2f} dB, Console {g['side'][0]:.2f} dB, "
        f"Flash {h['side'][0]:.2f} dB. " if h else "DRY RUN. ")
    summary += ("The word error of " + ", ".join(noread) + " is not read: these were read on the project host (no recogniser there; yyz2-c31u02 has no route and is "
                "Quad's until 22:30 PST); the follow-up adds it. " if noread else "")
    summary += "One Console request was sent in all (job c35cbaef-ea9a-439a-8655-9b02708a62a5). No code change; nothing pushed."
    notes = {}
    if not dry:
        notes["rows note"] = once("finish.noted", ["note", f"ROWS mallow all: h Flash 6 side/mid {hs} dB (whole / 1-2k / 2-4k / voice), {hl}; eight arms in {M}/ "
                                                           f"(ROWS.txt, INDEX.txt of {now}); words of " + (", ".join(noread) or "no clip") + " not read yet"])
        ev = f"eight mallow arms with mp4, wav, picture, ROWS.txt and INDEX.txt in {M}/ ({now}); word error of " + (", ".join(noread) or "no clip") + " still to add"
        notes["receipt o1078"] = once("finish.o1078", ["obligation", "receipt", "o1078", ev, "--task", "2001"])
        notes["receipt o1079"] = once("finish.o1079", ["obligation", "receipt", "o1079", f"Flash is the eighth arm of the mallow set: h-flash-6 in {M}/ with its rows "
                                                                                      f"(side/mid {hs} dB; {hl}); {job}", "--task", "2001"])
    result = {
        "status": "done",
        "summary": summary + " " + "; ".join(f"{k}: {v}" for k, v in notes.items()),
        "message": message,
        "outcome": "kept",
        "no_push": "clips, rows and notes only; no code change.",
        "verdict": "rows and pictures only, no judgement of which clip sounds better",
        "cells": {"scene": "done", "erosmax-fast-bad": "delivered", "erosmax-fast-fixed": "delivered", "first-render-model": "delivered (old 10Eros 4, assumed)",
                  "lightx2v4": "delivered", "hyperflow8": "delivered", "h3-full-50": "delivered", "console": "delivered (word error not read yet)",
                  "flash": "delivered (word error not read yet)" if h and h["werr"] is None else "delivered"},
        "artifacts": [str(M / "INDEX.txt"), str(M / "ROWS.txt")] + [str(M / f"{n}.{e}") for n in NAMES for e in ("mp4", "png")] + [str(K / "NOTES.md")],
        "metrics": {"side_vs_mid_db whole/1-2k/2-4k/voice": {n: r["side"] for n, r in rw.items()}, "lufs": {n: r["lufs"] for n, r in rw.items()},
                    "peak_dbfs": {n: r["peak"] for n, r in rw.items()}, "clipped_samples": {n: r["clipped"] for n, r in rw.items()},
                    "word_error": {n: r["werr"] for n, r in rw.items()}, "arms_delivered": len(rw), "arms_wanted": 8},
        "folders": [f"{Q} (blx04)", f"{M} (ledger entry 11198, expires 2026-12-23)",
                    "/mnt/raid/smarton/fasth3-c21u08/t2001/ on yyz2-c21u08 (tree, kit, inputs, job 309 and 311 output; no route now, the follow-up removes it)",
                    "/mnt/raid/smarton/fasth3-t1735/t2001/ on yyz2-c31u02 (reader inputs and results)"],
        "context_gaps": ["Which model the first mallow render used was not passed on: arm c is old 10Eros at 4 forwards, marked 'assumed'.",
                         "ltx-rt-mac's frames of the first render were not passed on; the scene uses one picture at both ends."],
        "followups": [{
            "title": "continue: word error of the Console and Flash rows of the mallow set, once yyz2-c31u02 answers",
            "spec": ("Task 2001 delivered all eight mallow arms to /home/smarton/relayer-momo/mallow/ (ROWS.txt, INDEX.txt); the rows of g-console-lightx2v and h-flash-6 "
                     "were read on the project host because the reader host yyz2-c31u02 had no route (Mac bridge down since 13:37 PST 12-16) and is Quad's until 22:30 "
                     "PST 12-16, so their word error says 'not read'. No device job, no Console request, no new render. Start only when "
                     "`timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c31u02 true` answers and it is after 22:30 PST 12-16. Then, from the project root: "
                     "`python3 -I -B tt-project/t2001/deliver2001.py` (without READ2001_LOCAL: it re-reads only the clips whose row has no word error, through "
                     "tt-project/t2001/stage-read2001.sh on yyz2-c31u02, CPU only, and rewrites ROWS.txt and INDEX.txt). Check that lines g and h of ROWS.txt now carry "
                     "a word error and that the other numbers of those lines did not move; `ttp note` the two numbers; tell the user's chat in one line. Then remove "
                     "this task's folders on the far boxes: /mnt/raid/smarton/fasth3-c21u08/t2001/ on yyz2-c21u08 (CPU-only file removal; that box takes device jobs "
                     "only through its broker) and /mnt/raid/smarton/fasth3-t1735/t2001/ on yyz2-c31u02. Rows only, no verdict on which clip sounds better. "
                     "Notes: tt-project/t2001/NOTES.md."),
        }],
    }
    if dry:
        print(json.dumps(result, indent=1)[:200] + " ...")
        print("--- message ---\n" + message + "\n--- summary ---\n" + result["summary"])
        return
    out = os.environ.get("TTP_RESULT")
    if not out:
        stop("TTP_RESULT is not set: the arm is delivered and noted, the hand-off is not written")
    tmp = Path(out + ".part")
    tmp.write_text(json.dumps(result, indent=1) + "\n")
    os.replace(tmp, out)
    print(f"finish2001: h delivered, hand-off written to {out}")


if __name__ == "__main__":
    main()
