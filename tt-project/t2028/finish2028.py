#!/usr/bin/env python3
"""Task 2028: the steps left once the render chains have ended (chain.done, c21.done), run model-free as the wait's on_pass_cmd.

    python3 -I -B tt-project/t2028/finish2028.py [--dry] [--receipt <obligation id>]... [--extra <file.json>]

Task 2001's finish2001.py for Harry's clip. In this order:
 1. needs $TTP_RESULT (stops before anything is sent if it is not set);
 2. asks once whether yyz2-c31u02 answers (ssh, 20 s); if not, the reads run here without the words (READ2028_LOCAL=1);
 3. runs deliver2028.py (log: /home/smarton/fasth3/data/t2028/finish-deliver.log): every arm that is there is read, pictured and
    copied to /home/smarton/relayer-momo/mallow/harry/, ROWS.txt and INDEX.txt are rewritten;
 4. checks that ROWS.txt has a line for all eight arms of arms.tsv and for the reference, that each arm's INDEX.txt block says
    delivered with seed 42, its commit, a box, a job and keys and no DIFFERS, that the three files of each arm are in the folder,
    and that the ErosMax pair reads first pass / second pass with two different sound files;
 5. posts the rows note once (`ttp note`) and, per --receipt, `ttp obligation receipt <id> <evidence> --task 2028` once
    (marker files finish.noted and finish.<id> in the data folder);
 6. writes the `done` hand-off to $TTP_RESULT. --extra: a JSON object laid over the hand-off: a key replaces the built one,
    a key ending in "+" is added to it (list: appended, text: appended, object: updated), e.g. {"cells": {...}, "folders+": [...]}.
Any doubt (an arm not rendered, the deliver failed, a row or an INDEX line not as expected): exit 1 with the reason and the log
tails, nothing posted, no hand-off written, so a model run reads them. Safe to run again: deliver2028.py skips what is done,
the note and the receipts go out once, the hand-off is written anew.
--dry: build and print the hand-off from the files as they are (arms may be absent); delivers, posts and writes nothing.
No device job, no request to Console, no render: files, CPU reads, copies, ttp note and receipt only.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

R = Path("/home/smarton/fasth3/tt-metal")
K = R / "tt-project/t2028"
Q = Path("/home/smarton/fasth3/data/t2028")
M = Path("/home/smarton/relayer-momo/mallow/harry")
TTP = R / "tt-project/harness/bin/ttp"
HOST = "yyz2-c31u02"
REF = "ref-harry-fal"
COLS = ["name", "arm", "dir", "sound", "box", "job", "commit", "model", "forwards", "note"]
NUM = r"(-?\d+\.\d+)"
ROW = re.compile(rf"^(\S+)\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}\s+(\d+)\s+{NUM}\s+{NUM}\s+(not read|\d+/\d+)\s+(not read|\d+)(\s+reference, not an arm)?$")
SHORT = {"a-erosmax-fast-bad": "ErosMax fast, first pass's sound (as served until the fix)", "b-erosmax-fast-fixed": "ErosMax fast with the fix (second pass's sound)",
         "c-old10eros-4": "old 10Eros, 4 forwards", "d-lightx2v-4": "LightX2V, 4 forwards", "e-hyperflow-8": "HyperFlow, 8 forwards",
         "f-h3-full-50": "full H3, 50 steps", "g-console-lightx2v": "Console (its LightX2V model, one request)", "h-flash-6": "Flash, 6 forwards",
         REF: "Harry's Fal H3 render (reference)"}


def tail(p, n=6):
    try:
        return [f"  {p.name}: {ln[:300]}" for ln in p.read_text(errors="replace").splitlines()[-n:]]
    except OSError:
        return [f"  {p.name}: not there"]


def stop(why):
    print("finish2028: NOT finished: " + why)
    for p in (Q / "chain-steps.log", Q / "c21/steps.log", Q / "finish-deliver.log"):
        print("\n".join(tail(p)))
    sys.exit(1)


def arms():
    out = []
    for ln in (K / "arms.tsv").read_text().splitlines():
        if ln.strip() and not ln.startswith("#"):
            t = [x.strip() for x in ln.split("\t")]
            if len(t) != len(COLS):
                stop(f"arms.tsv: {len(t)} columns, {len(COLS)} wanted: {ln[:80]}")
            out.append(dict(zip(COLS, t)))
    return out


def rows():
    out = {}
    p = M / "ROWS.txt"
    for ln in p.read_text().splitlines() if p.is_file() else []:
        m = ROW.match(ln.rstrip())
        if m:
            t = m.groups()
            out[t[0]] = {"side": [float(x) for x in t[1:5]], "lufs": float(t[5]), "peak": float(t[6]), "full_scale": int(t[7]), "floor": float(t[8]),
                         "floor_rel": float(t[9]), "heard": None if t[10] == "not read" else t[10], "extra": None if t[11] == "not read" else int(t[11])}
    return out


def words(r):
    if r["heard"] is None:
        return "words not read"
    return f"{r['heard']} words of the line heard, {r['extra']} extra"


def line(name, r):
    return (f"{SHORT.get(name, name)}: side against mid {r['side'][0]:.2f} dB (voice band {r['side'][3]:.2f} dB), {r['lufs']:.2f} LUFS, peak {r['peak']:.2f} dBFS, "
            f"{r['full_scale']} full-scale samples, noise floor {r['floor']:.2f} dBFS ({abs(r['floor_rel']):.1f} dB under the speech), {words(r)}")


def index_block(name):
    p = M / "INDEX.txt"
    L = p.read_text().splitlines() if p.is_file() else []
    if name not in L:
        return []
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
    print(f"finish2028: ttp {cmd[0]} {cmd[1] if len(cmd) > 1 else ''}: {res}")
    return res


def main():
    args, dry, receipts, extra = sys.argv[1:], False, [], {}
    while args:
        o = args.pop(0)
        if o == "--dry":
            dry = True
        elif o == "--receipt" and args and re.fullmatch(r"[A-Za-z0-9_-]+", args[0]):
            receipts.append(args.pop(0))
        elif o == "--extra" and args:
            extra = json.loads(Path(args.pop(0)).read_text())
            if not isinstance(extra, dict):
                sys.exit("finish2028: --extra wants a JSON object")
        else:
            sys.exit(__doc__)
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    now = time.strftime("%H:%M %Z")
    out = os.environ.get("TTP_RESULT")
    A = arms()
    names = [a["name"] for a in A]
    if not dry:
        if not out:
            stop("TTP_RESULT is not set: nothing delivered, nothing sent")
        env = dict(os.environ)
        try:
            up = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", HOST, "true"], timeout=20, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        except subprocess.TimeoutExpired:
            up = False
        if not up:
            env["READ2028_LOCAL"] = "1"
        print(f"finish2028: {HOST} " + ("answers: reads with words there" if up else "has no route: reads here, no words"), flush=True)
        with open(Q / "finish-deliver.log", "w") as f:
            try:
                rc = subprocess.run([sys.executable, "-I", "-B", str(K / "deliver2028.py")], cwd=R, env=env, timeout=540, stdout=f, stderr=subprocess.STDOUT).returncode
            except subprocess.TimeoutExpired:
                rc = "none (540 s were not enough; run it again)"
        if rc != 0:
            stop(f"deliver2028.py ended with rc {rc}")
    rw = rows()
    have = [n for n in names if n in rw]
    lost = [n for n in names + [REF] if n not in rw]
    jobs = {}
    for a in A:
        blk = index_block(a["name"])
        jobs[a["name"]] = next((x.split(":", 1)[1].strip() for x in blk if x.strip().startswith(("broker job:", "Console job:"))), "see INDEX.txt")
    if not dry:
        if lost:
            stop("ROWS.txt has no row for " + ", ".join(lost) + " (an arm that is not rendered is listed there as still missing)")
        if "state: reference, read" not in "\n".join(index_block(REF)):
            stop("the reference block of INDEX.txt does not say it was read")
        for a in A:
            n, text = a["name"], "\n".join(index_block(a["name"]))
            want = ["state: delivered", "seed: 42", "box: ", f"{n}.mp4", f"{n}.wav", f"{n}.png"] + ([] if a["commit"] in ("-", "none") else [f"commit: {a['commit']}"])
            for w in want:
                if w not in text:
                    stop(f"the {n} block of INDEX.txt lacks '{w}'")
            if "not recorded" in text or "keys: none recorded" in text or "DIFFERS" in text:
                stop(f"the {n} block of INDEX.txt has no job, no keys, or a box, commit or sha256 that differs: " + " | ".join(x.strip() for x in text.splitlines()[:14])[:500])
            for ext in ("mp4", "wav", "png"):
                if not (M / f"{n}.{ext}").is_file():
                    stop(f"{n}.{ext} is not in {M}")
        rt = (M / "ROWS.txt").read_text()
        for a in A:
            if a["model"].startswith("ErosMax") and a["arm"] in ("bad", "fixed"):
                w = f"  {a['name']}: the {'FIRST' if a['arm'] == 'bad' else 'SECOND'} pass's sound"
                if w not in rt:
                    stop(f"ROWS.txt does not say '{w.strip()}': the keys of that arm are not the ones meant")
        if "the two arms' sound files differ (sha256)." not in rt:
            stop("ROWS.txt does not say that the sound files of the two ErosMax arms differ")
    noread = [n for n in [REF] + have if n in rw and rw[n]["heard"] is None]
    notall = [n for n in have if rw[n]["heard"] is not None and (rw[n]["heard"].split("/")[0] != rw[n]["heard"].split("/")[1] or rw[n]["extra"])]
    head = (f"The mallow set on Harry's clip is in {M}/: {len(have)} of {len(names)} clips, each with its mp4, wav and picture (waveform and spectrogram of left, "
            "right, mid and side, same scales in every picture), listed in ROWS.txt and INDEX.txt. Same prompt, Harry's first and last picture, seed 42, 5 s. "
            "Harry's own Fal H3 render went through the same reader as a reference row.")
    message = (head + "\n\n"
               + "\n".join("- " + line(n, rw[n]) for n in [REF] + names if n in rw) + "\n\n"
               + (f"Not there yet: {', '.join(n for n in names if n not in rw)}.\n\n" if len(have) < len(names) else "")
               + ("The word check is missing for " + ", ".join(noread) + f": the host with the speech recogniser ({HOST}) had no route, so these were read on the project "
                  "host with the same reader, which gives every row but the words.\n\n" if noread else "")
               + "Our clips are the raw pipeline output (serving's post steps are not applied); the Console clip is the file Console returned; the reference is a "
               "Slack re-encode. Side against mid: lower is closer to mono. Rows and pictures only; I make no call on which clip sounds better.")
    summary = ("DRY RUN. " if dry else "") + (
        f"{len(have)} of {len(names)} mallow arms on Harry's clip (5 s first + last, 124 frames, seed 42) are in {M}/ (mp4, wav, png each; ROWS.txt and INDEX.txt "
        f"rewritten {now}), with the reference row {REF} (Harry's Fal H3 render) through the same reader. Delivered by tt-project/t2028/finish2028.py"
        + ("" if dry else ", the wait's on_pass_cmd, with no model run") + ". Side against mid, whole, dB: "
        + ", ".join(f"{n.split('-')[0]} {rw[n]['side'][0]:.2f}" for n in [REF] + have if n in rw).replace("ref ", "reference ") + ". "
        + ("Words not read for " + ", ".join(noread) + f" ({HOST} had no route; the follow-up adds them). " if noread else
           "Words: every clip read on " + HOST + "; " + ("all words of the line heard in every clip, no extra word. " if not notall else
                                                     "not all words or extra words in " + ", ".join(notall) + " (ROWS.txt). "))
        + "Jobs: " + "; ".join(f"{n.split('-')[0]} {jobs[n]}" for n in have) + ". No code change to the model tree; nothing pushed.")
    notes = {}
    if not dry:
        notes["rows note"] = once("finish.noted", ["note", f"ROWS mallow harry, all {len(names)} arms in {M}/ (ROWS.txt, INDEX.txt of {now}). "
                                                           + " | ".join(line(n, rw[n]) for n in [REF] + names)])
        ev = (f"{len(names)} mallow arms on Harry's clip with mp4, wav, picture, ROWS.txt and INDEX.txt in {M}/ ({now}), reference row {REF}; "
              + ("words of " + ", ".join(noread) + " still to read" if noread else "words read for every clip"))
        for rid in receipts:
            notes[f"receipt {rid}"] = once(f"finish.{rid}", ["obligation", "receipt", rid, ev, "--task", "2028"])
    m = lambda key: {n: rw[n][key] for n in [REF] + have if n in rw}
    result = {
        "status": "done",
        "summary": (summary + " " + "; ".join(f"{k}: {v}" for k, v in notes.items())).strip(),
        "message": message,
        "outcome": "kept",
        "no_push": "clips, rows, pictures and the task's own kit (tt-project/t2028); no change to the model tree.",
        "verdict": "rows and pictures only, no judgement of which clip sounds better",
        "cells": dict({n: ("delivered" + ("" if rw[n]["heard"] else " (words not read yet)")) if n in rw else "not rendered" for n in names},
                      **{"reference": "read" + ("" if (rw.get(REF) or {}).get("heard") else " (words not read yet)") if REF in rw else "not read"}),
        "artifacts": [str(M / "INDEX.txt"), str(M / "ROWS.txt")] + [str(M / f"{n}.{e}") for n in have for e in ("mp4", "png")] + [str(K / "NOTES.md")],
        "metrics": {"side_vs_mid_db whole/1-2k/2-4k/voice": m("side"), "lufs": m("lufs"), "peak_dbfs": m("peak"), "full_scale_samples": m("full_scale"),
                    "noise_floor_dbfs": m("floor"), "noise_floor_db_to_speech": m("floor_rel"), "line_words_heard": m("heard"), "extra_words": m("extra"),
                    "arms_delivered": len(have), "arms_wanted": len(names)},
        "folders": [f"{Q} (blx04)", f"{M} (blx04)", f"/mnt/raid/smarton/fasth3-t1735/t2028/ on {HOST} (the reader, its inputs and results)"],
        "context_gaps": [],
        "followups": [],
    }
    if noread:
        result["followups"].append({
            "title": f"continue: words of the mallow rows on Harry's clip that were read without {HOST}",
            "spec": (f"Task 2028 delivered the mallow arms on Harry's clip to {M}/ (ROWS.txt, INDEX.txt); the rows of " + ", ".join(noread) + " were read on the project "
                     f"host because the reader host {HOST} had no route, so their words say 'not read'. No device job, no Console request, no new render. Start only "
                     f"when `timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 {HOST} true` answers. Then, from the project root: "
                     "`python3 -I -B tt-project/t2028/deliver2028.py` (without READ2028_LOCAL: it re-reads only the clips whose row has no words, through "
                     f"tt-project/t2028/stage-read2028.sh on {HOST}, CPU only, and rewrites ROWS.txt and INDEX.txt). Check that those lines of ROWS.txt now carry "
                     "the words and that their other numbers did not move; `ttp note` them; tell the user's chat in one line. Rows only, no verdict on which clip "
                     "sounds better. Notes: tt-project/t2028/NOTES.md."),
        })
    for k, v in extra.items():
        if k.endswith("+") and k[:-1] in result:
            b = result[k[:-1]]
            if isinstance(b, list):
                b.extend(v if isinstance(v, list) else [v])
            elif isinstance(b, dict) and isinstance(v, dict):
                b.update(v)
            else:
                result[k[:-1]] = f"{b} {v}"
        else:
            result[k.rstrip("+")] = v
    if dry:
        print(json.dumps(result, indent=1)[:200] + " ...")
        print("--- message ---\n" + result["message"] + "\n--- summary ---\n" + result["summary"] + "\n--- cells ---\n" + json.dumps(result["cells"]))
        if lost:
            print("--- no row yet: " + ", ".join(lost))
        return
    tmp = Path(out + ".part")
    tmp.write_text(json.dumps(result, indent=1) + "\n")
    os.replace(tmp, out)
    print(f"finish2028: {len(have)} arms delivered, hand-off written to {out}")


if __name__ == "__main__":
    main()
