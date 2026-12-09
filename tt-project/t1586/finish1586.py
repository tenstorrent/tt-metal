#!/usr/bin/env python3
"""Final message and hand-off of task #1586 from job e's rows (label splitlx2). Model-free.

  finish1586.py            message-final-out.md + result-final.json (status done). Exit 0: both written;
                           exit 3: no row, or a row that needs a reader (the reason is printed).
  finish1586.py --interim  message-interim.md + result-interim.json (status waiting; the row is pending)
  --rows FILE --arm TEXT   test hooks: another rows file, another start of the arm's line
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = "/home/smarton/fasth3/data/t1586/rows-splitlx2.txt"
RC = "/home/smarton/fasth3/tt-metal/tt-project/state/runs/6059/chain1586e.rc"
ARM = re.compile(
    r"^- (?P<what>.+?) \(forwards (?P<pat>[A-Za-z]+)(?P<exp>, expected [^)]*)?\): (?P<call>[\d.]+) s warm, "
    r"mean of (?P<n>\d+) clips?(?: \((?P<delta>[+-][\d.]+) s against as served\))? = (?P<split>encodes .+?); "
    r"1-minute host load (?P<lo>[\d.]+) to (?P<hi>[\d.]+)\. Flicker \([^)]*\): sign text (?P<t>[\d.]+), "
    r"leaves (?P<v>[\d.]+)(?: = (?P<rt>[\d.]+)x and (?P<rv>[\d.]+)x as served \((?P<noise>[^)]*)\): "
    r"(?P<verdict>passes|fails) the 1\.05x line)?\.(?: Same clip from its lossless frames at x264 veryfast crf 17 "
    r"\([^)]*\): (?P<t17>[\d.]+), (?P<v17>[\d.]+)(?: = (?P<rt17>[\d.]+)x and (?P<rv17>[\d.]+)x as served: "
    r"(?P<verdict17>passes|fails))?\.)?"
)

O639 = (
    "**Order o639 (is Sol/sparse attention as good as Flash; refocus on Flash):** this task has no Flash clip from "
    "the same noise, so the one table of Sol-Attn against Flash is not in it. What its rows give that table: every "
    "Sol-Attn arm fails the 1.05x flicker line against dense steps from the same noise (HyperFlow 2.71x / 3.42x, "
    "LightX2V 1.25x / 1.72x), and the low-res first stage alone passes on HyperFlow. What I changed for the order: "
    "no further HyperFlow job (its last 2 s is parked); one LightX2V low-res job added, submitted after the users' "
    "queued jobs and behind Flash jobs with a retry every 10 minutes; the low-res landing on the HyperFlow 8-step "
    "is task #1591's change, not made here.\n\n"
)
HEAD = "**LightX2V first + last, low-res first stage alone**"
KEYS = "the request names `MINIMAX_H3_LOWRES_STEPS=2` at scale 2/3: a first + last job runs the low-res stage only when the request names it"
PROMPT = "- The start and last pictures stay in the prompt with the low-res key on LightX2V (from code: only ErosMax cells are listed text-only)."
TOP_OLD = "only the low-res first stage on HyperFlow text passes. I changed no default."
GAP_OLD = "LightX2V first + last: no shortcut passes, so 12.32 s stands: 2.3 s over the 12-01 row (10.0 s), 4.3 s over 8.0 s."
ANCHOR = "**LightX2V first + last with the LoFi ring matmuls loaded**"
O634 = "**Order o634 (stop crowding blx04):**"
TABLE_OLD = "`SPLIT-lightx2v.txt`"


def need_reader(why):
    print("finish1586: needs a reader: " + why)
    sys.exit(3)


def swap(s, old, new):
    assert s.count(old) == 1, (old[:60], s.count(old))
    return s.replace(old, new)


def parse(path, arm):
    if not os.path.exists(path):
        rc = open(RC).read().strip() if os.path.exists(RC) else "none yet"
        need_reader("no rows file %s (chain rc: %s)" % (path, rc))
    lines = open(path).read().splitlines()
    job = re.search(r"blx04 job (\d+)", lines[0])
    rows = [m.groupdict() for m in (ARM.match(x) for x in lines) if m]
    ref = [r for r in rows if r["what"].startswith("as served")]
    low = [r for r in rows if r["what"].startswith(arm)]
    if not job or len(ref) != 1 or len(low) != 1:
        need_reader("rows file does not parse: job %s, as served %d, arm %d" % (bool(job), len(ref), len(low)))
    return job.group(1), ref[0], low[0]


def block(job, ref, low, want):
    for r, pat in ((ref, "dddd"), (low, want)):
        if r["exp"] or r["pat"] != pat:
            need_reader("%s ran forwards %s%s, wanted %s" % (r["what"], r["pat"], r["exp"] or "", pat))
        if r["n"] != "3":
            need_reader("%s has %s timed clips, wanted 3" % (r["what"], r["n"]))
    if not low["verdict"] or "same noise" not in (low["noise"] or ""):
        need_reader("no flicker verdict from the same noise on the arm's line")
    ok = low["verdict"] == "passes"
    out = "%s (blx04 job %s, mean of 3 warm clips, as served in the same job; %s)\n\n" % (HEAD, job, KEYS)
    out += "| arm | forwards | seconds | against as served | flicker | against as served | 1.05x line |\n|---|---|---|---|---|---|---|\n"
    out += "| as served | %s | %s | | %s / %s | | |\n" % (ref["pat"], ref["call"], ref["t"], ref["v"])
    out += "| low-res first stage alone | %s | %s | %s | %s / %s | %sx / %sx | %s |\n\n" % (
        low["pat"], low["call"], low["delta"], low["t"], low["v"], low["rt"], low["rv"], low["verdict"])
    for name, r in (("as served", ref), ("low-res alone", low)):
        out += "- Stage split, %s: %s = %s s [1-minute host load %s-%s]\n" % (name, r["split"], r["call"], r["lo"], r["hi"])
    if low["verdict17"]:
        out += "- From lossless frames at crf 17 (the encode of the 12-02 records): as served %s / %s, low-res alone %s / %s = %sx / %sx: %s.\n" % (
            ref["t17"], ref["v17"], low["t17"], low["v17"], low["rt17"], low["rv17"], low["verdict17"])
    if ok:
        out += ("- It passes on flicker only, one scene and seed (hedgehog ex4, seed 44), like the HyperFlow row: its "
                "detail rows and seeds 42 and 43 need a look before it becomes a default (task #1591).\n")
    else:
        out += "- It fails the line, so it stays off on LightX2V first + last.\n"
    return out + PROMPT + "\n\n", ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", action="store_true")
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--arm", default="low-res first stage alone")
    ap.add_argument("--want", default="LLdd")
    a = ap.parse_args()
    msg = open(os.path.join(HERE, "message-final.md")).read()
    res = json.load(open(os.path.join(HERE, "result-base.json")))
    fu = res["followups"][0]
    fu["spec"] += (" Order o639 (user msg 4406): low-res alone lands on the HyperFlow 8-step (default "
                   "MINIMAX_H3_LOWRES_STEPS=2 for that cell, off switch MINIMAX_H3_LOWRES_STEPS=0); its last 2 s is parked.")
    o634 = (" Job 5 (LightX2V low-res alone) also went to blx04: no lane was READY at 01:58 EST; it waited out the "
            "users' pause and was submitted once, with a retry every 10 minutes, behind Flash jobs.")
    if a.interim:
        blk = ("%s (%s): no row yet. Its one 600 s blx04 job (as served and low-res alone from the same noise) waits "
               "for the users' queued jobs and for Flash jobs; this message is replaced when it has run.\n\n" % (HEAD, KEYS))
        res.update(status="waiting")
        name = "interim"
    else:
        job, ref, low = parse(a.rows, a.arm)
        blk, ok = block(job, ref, low, a.want)
        call, ratio = float(low["call"]), "%sx / %sx" % (low["rt"], low["rv"])
        if ok:
            msg = swap(msg, TOP_OLD, "only the low-res first stage passes, on HyperFlow text and on LightX2V first + last. I changed no default.")
            msg = swap(msg, GAP_OLD, "LightX2V first + last: the passing arm (low-res alone) is %s s: %.1f s over the 12-01 row (10.0 s), %.1f s over 8.0 s." % (
                low["call"], call - 10.0, call - 8.0))
            fu["spec"] += (" LightX2V first + last 10 s 1344x768 (blx04 job %s, same noise): low-res first stage alone %s s against %s s as "
                           "served, flicker %s: passes on hedgehog ex4 seed 44 only. Default-on change for that cell: the request sends "
                           "MINIMAX_H3_LOWRES_STEPS=2 at scale 2/3 (a frame job runs low-res only when the request names it); off switch: "
                           "MINIMAX_H3_LOWRES_STEPS=0 or no key. Same checks before it lands as for the HyperFlow cell." % (job, low["call"], ref["call"], ratio))
        else:
            msg = swap(msg, TOP_OLD, "only the low-res first stage on HyperFlow text passes; on LightX2V first + last it fails too. I changed no default.")
        word = "passes" if ok else "fails"
        res["summary"] += (" Run 6059 added the row the 01:50 EST update asked for (blx04 job %s): LightX2V first + last, low-res first stage "
                           "alone %s s against %s s as served in the same job, flicker %s as served: %s the 1.05x line. For order o639: no "
                           "further HyperFlow job, that one job yielded to Flash jobs; this task has no Flash clip, so the Sol-against-Flash "
                           "table is not its own." % (job, low["call"], ref["call"], ratio, word))
        res["metrics"].update(lightx2v_fl_lowres_alone_s=call, lightx2v_fl_as_served_job5_s=float(ref["call"]),
                              flicker_ratio_lightx2v_lowres_alone=ratio, blx04_jobs=res["metrics"]["blx04_jobs"] + ", " + job)
        res["cells"]["split-lightx2v-fl"] += "; low-res alone %s s against %s s in job %s (%s, %s)" % (low["call"], ref["call"], job, ratio, word)
        res["tried"].append({"title": "LightX2V first + last: low-res first stage alone (MINIMAX_H3_LOWRES_STEPS=2 in the request)",
                             "outcome": "kept" if ok else "shelved",
                             "result": "%s s against %s s; flicker %s as served: %s the 1.05x line" % (low["call"], ref["call"], ratio, word)})
        res["artifacts"].append("/home/smarton/fasth3/private/h3-warm-seconds/SPLIT-lightx2v-lowres.txt")
        res["artifacts"] = [x.replace("message-final.md", "message-final-out.md") for x in res["artifacts"]]
        res.update(status="done")
        name = "final"
    msg = swap(msg, ANCHOR, "\n" + blk + ANCHOR)
    msg = swap(msg, O634, O639 + O634)
    i = msg.index(O634)
    j = msg.index("\n", i)
    msg = msg[:j] + o634 + msg[j:]
    msg = swap(msg, TABLE_OLD, "`SPLIT-lightx2v.txt`, `SPLIT-lightx2v-lowres.txt`") if not a.interim else msg
    res["message"] = msg
    out = {"interim": ("message-interim.md", "result-interim.json"), "final": ("message-final-out.md", "result-final.json")}[name]
    for f, text in ((out[0], msg), (out[1], json.dumps(res, indent=1) + "\n")):
        with open(os.path.join(HERE, f + ".tmp"), "w") as h:
            h.write(text)
        os.replace(os.path.join(HERE, f + ".tmp"), os.path.join(HERE, f))
    print("finish1586: wrote %s and %s (%s)" % (out[0], out[1], res["status"]))


if __name__ == "__main__":
    main()
