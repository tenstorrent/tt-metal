#!/usr/bin/env python3
"""section1745.py TABLE.md table1745.md table1745.json console-records.json under1745.md STATE_LINE_FILE
Puts task 1745's sub-section (Console's LightX2V scored with the rule's own lines) and its state line into the
as-served table file. Both are put between markers, so a second call replaces them and nothing else in the file
changes. The file is written beside itself and renamed over it; the copy from before the first call is kept as
/home/smarton/fasth3/data/console-lines/TABLE-before-t1745.md. Reads only local files; run with python -I."""
import json, os, shutil, sys

S0, S1 = "<!-- t1745 console lines: start -->", "<!-- t1745 console lines: end -->"
L0, L1 = "<!-- t1745 state line: start -->", "<!-- t1745 state line: end -->"
HEAD = "## On today's tree (2026-12-12, task #1712)"
BEFORE = "### What serving runs today: the serving project's figures"
KEEP = os.environ.get("T1745_KEEP", "/home/smarton/fasth3/data/console-lines/TABLE-before-t1745.md")
REQ = {"mos-t": "text alone, the `mo` prompt of task #1712", "ex4s-t": "text alone, the hedgehog ex4 prompt",
       "ex4s-a": "start picture, hedgehog ex4 (`image`)", "ex4s-e": "start + last picture, hedgehog ex4 (`image`, `last_image`)"}  # fmt: skip


def cut(text, a, b):
    """text without the part from marker a to marker b (and the blank line after it)"""
    if a in text and b in text:
        i, j = text.index(a), text.index(b) + len(b)
        return text[:i] + text[j:].lstrip("\n")
    return text


def records(path):
    rows = ["| clip | request | seed | size | frames | fps | bytes | sha256 (first 12) | service's own run, s | created to completed, s | our submit to the final state, s |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    rs = sorted(json.load(open(path)), key=lambda r: (["mos-t", "ex4s-t", "ex4s-a", "ex4s-e"].index(r["clip"][7:].rsplit("-s", 1)[0]), r["clip"]))
    for r in rs:
        mode = r["clip"][7:].rsplit("-s", 1)[0]
        rows.append(f"| {r['clip']} | {REQ[mode]}{', the same request again' if r.get('repeat') else ''} | {r['seed']} | {r['size']} | {r['frames']} | "
                    f"{r['fps'].split('/')[0]} | {r['bytes']} | {r['sha256'][:12]} | {r['service_run_s']} | {r['service_created_to_completed_s']} | {r['our_wall_submit_to_final_s']} |")  # fmt: skip
    run = [r["service_run_s"] for r in rs]
    cc = [r["service_created_to_completed_s"] for r in rs]
    ow = [r["our_wall_submit_to_final_s"] for r in rs]
    return rows, f"{min(run):.0f}-{max(run):.0f} s of its own run a clip (created to completed {min(cc):.1f}-{max(cc):.1f} s; {min(ow):.1f}-{max(ow):.1f} s from our submit to the final state)"


def main():
    table, body, jpath, rec, under, state = sys.argv[1:7]
    eqblock = open(sys.argv[7]).read().rstrip() if len(sys.argv) > 7 and os.path.exists(sys.argv[7]) else ""
    text = open(table).read()
    if not os.path.exists(KEEP):
        shutil.copyfile(table, KEEP)
    text = cut(cut(text, S0, S1), L0, L1)
    assert HEAD in text and BEFORE in text, "the section head or the place before the serving figures is gone"
    rrows, secs = records(rec)
    sec = [S0, open(under).read().rstrip().replace("@DELIVERY@", secs), "", "Console's clips as the service returned them "
           "(the seconds are another deployment's delivery time: not like for like with our device seconds, and no part of any reading):", ""]  # fmt: skip
    sec += rrows + ["", open(body).read().rstrip(), ""] + ([eqblock, ""] if eqblock else []) + [S1, "", ""]
    i = text.index(BEFORE)
    text = text[:i] + "\n".join(sec) + text[i:]
    i = text.index(HEAD) + len(HEAD)
    text = text[:i] + "\n\n" + L0 + "\n" + open(state).read().strip() + "\n" + L1 + "\n" + "\n" + text[i:].lstrip("\n")
    tmp = table + ".t1745.tmp"
    open(tmp, "w").write(text)
    os.replace(tmp, table)
    print("lines", text.count("\n"), "section", len(sec), "rows in json", len(json.load(open(jpath))["rows"]))


if __name__ == "__main__":
    main()
