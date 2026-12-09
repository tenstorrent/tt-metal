#!/usr/bin/env python3
"""verdict1574.py (no arguments): task 1574's verdict per cell, CPU only, from the tables the other readers wrote.
Writes <out>/VERDICT-1574.txt and prints it. Per cell (text: ON = 2c, head H1; first keyframe: ON = 2f, head H2),
PASS or MISS for each line of /home/smarton/fasth3/private/flash/RULE-port-add-1574.txt:
  GAIN LINE and the valid arm      <out>/TIME-1574.json  (time1574.py)
  PICTURE LINES, bgstab, audio     <out>/QUAL-1574.json  (qual1574.sh)
  VBench three-seed means          <out>/vb1574/<clip>.log, the `VB {...}` line fasth3-score leaves (a clip that is
                                   byte for byte another's reads its twin's log); none: "VBench: not scored yet"
  TOLERATED MISS / BEYOND THE SPREAD   as RULE-port-add-1526 writes them: the spread of a line is |mean OFF - mean
                                   DENSE2| of its measure; a miss is how far the arm is outside the line as written
  UNCHANGED                        BYTES-1574.txt (bytes1574.py): the `unchanged at H1` / `unchanged at H2` lines
and one last line per cell: `text: LAND H1` or `text: NO LANDING (<lines missed>)`; `first keyframe: ...` with H2.
Not read here: line 9, no new artifact by eye (the pairs under <out>/pairs1574/), and the look a miss beyond the
spread needs before a push: a script cannot give them, the verdict says so.
Exit: 0 both cells land; 1 a cell does not; 3 a table is not there.
  harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1574/verdict1574.py
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib1574 as L  # noqa: E402

OUT = []
NEVER = ("bgstab", "noise", "bucket")   # lines no spread tolerates


def say(s=""):
    OUT.append(s)


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def real(name):
    """The clip whose VBench log is this clip's: itself, or the twin qual1574.sh found (same frames and audio)."""
    seen = set()
    while name not in seen:
        seen.add(name)
        try:
            name = ((L.WORK / "same" / (name + ".txt")).read_text().split() or [name])[0]
        except OSError:
            break
    return name


def vb(name):
    """{dimension: score} of one clip from fasth3-score's log, or None."""
    v = None
    try:
        for x in (L.VBDIR / (real(name) + ".log")).read_text(errors="replace").splitlines():
            if x.startswith("VB "):
                v = json.loads(x[3:])
    except (OSError, ValueError):
        return None
    return v if isinstance(v, dict) and all(isinstance(v.get(d), (int, float)) for d in L.DIMS) else None


def tolerance(miss_by, spread):
    """(counts as missed, words) for a line missed by miss_by, the OFF-against-DENSE2 spread of its measure given."""
    if spread is None:
        return True, "DENSE2 not measured on this line: every miss is a MISS"
    if miss_by is None:
        return True, "no miss size"
    if miss_by <= spread + 1e-12:
        return False, "TOLERATED: misses by %.4g, spread |OFF - DENSE2| %.4g" % (miss_by, spread)
    if miss_by <= 3 * spread + 1e-12:
        return True, ("BEYOND THE SPREAD, within 3 times: misses by %.4g, spread %.4g (a push only after the look "
                      "shows nothing and the background does not swim; told as a miss)" % (miss_by, spread))
    return True, "BEYOND 3 TIMES THE SPREAD: misses by %.4g, spread %.4g" % (miss_by, spread)


def num(v):
    return "-" if v is None else "%.4g" % v


def picture(c, key, qual, missed):
    """The picture, bgstab and audio lines of one arm; names of the lines that count as missed go to `missed`."""
    arm = ((qual or {}).get(c) or {}).get(key)
    if not arm or not arm.get("rows"):
        say("  PICTURE LINES: MISS, no rows for this arm in QUAL-1574.json (qual1574.sh has not measured it)")
        missed.append("picture rows not measured")
        return
    srows = (((qual or {}).get(c) or {}).get("s") or {}).get("rows") or {}
    for rid, r in arm["rows"].items():
        v, name = r.get("verdict"), r.get("name", rid)
        nums = " SAME bytes as OFF" if r.get("arm") is None else " arm %s, OFF %s" % (num(r["arm"]), num(r.get("off")))
        if rid in ("noise", "bucket"):
            good = v == "HOLD" and r.get("seeds") == len(L.SEEDS)
            word = "PASS" if good else "MISS (run the arm again)" if v != "HOLD" else "MISS, not every seed"
            say("  VALID ARM %-36s %s%s" % (name + ":", word,
                                           "" if r.get("seeds") == len(L.SEEDS) else " (%s of %d seeds)" % (
                                               r.get("seeds"), len(L.SEEDS))))
            missed += [] if good else [rid + " not valid"]
        elif rid == "bgstab":
            word = {"HOLD": "PASS", "MISS": "MISS: the cell swims, no spread tolerates it"}.get(v, "UNREAD: not held")
            say("  BGSTAB ratio_own, every seed <= 1.10:      %s (largest %s; %s of %d seeds valid)%s" % (
                word, num(r.get("arm")), r.get("seeds"), len(L.SEEDS), " [%s]" % r["why"] if r.get("why") else ""))
            missed += [] if v == "HOLD" else ["bgstab" if v == "MISS" else "bgstab unread"]
        elif v == "n/a":
            if rid == "pulse" and "still pixels" in (r.get("why") or ""):
                say("  LINE %-41s n/a, not counted: %s" % (name + ":", r["why"]))
            else:
                say("  LINE %-41s MISS, not read: %s" % (name + ":", r.get("why")))
                missed.append(rid + " not read")
        elif v == "HOLD":
            full = r.get("seeds") == len(L.SEEDS)
            say("  LINE %-41s %s%s (%s)" % (name + ":", "PASS" if full else "MISS, only %s of %d seeds:" % (
                r.get("seeds"), len(L.SEEDS)), nums, r.get("thr")))
            missed += [] if full else [rid + " incomplete"]
        else:
            s = srows.get(rid) or {}
            spread = None
            if s.get("seeds") == len(L.SEEDS) and s.get("arm") is not None and s.get("off") is not None:
                spread = abs(s["off"] - s["arm"])
            elif s.get("seeds") == len(L.SEEDS) and s.get("verdict") == "HOLD":
                spread = 0.0  # every DENSE2 clip is OFF's byte for byte
            bad, words = tolerance(r.get("miss_by"), spread)
            say("  LINE %-41s MISS%s (%s). %s" % (name + ":", nums, r.get("thr"), words))
            missed += [rid + (" [within 3x spread]" if "within 3 times" in words else "")] if bad else []


def vbench(c, key, missed):
    tok = L.CELLS[c]["token"]
    got = {}
    for k in ("off", key, "s"):
        rows = [vb(L.clip_name(L.arm(c, k)[2], tok, s)) for s in L.SEEDS]
        got[k] = None if None in rows else {d: sum(r[d] for r in rows) / len(rows) for d in L.DIMS}
    arm, off = L.arm(c, key)[2], L.arm(c, "off")[2]
    same = all(real(L.clip_name(arm, tok, s)) == L.clip_name(off, tok, s) for s in L.SEEDS)
    if same:
        say("  VBENCH: PASS, the arm's clips are OFF's byte for byte (nothing to score)")
        return
    if got["off"] is None or got[key] is None:
        say("  VBench: not scored yet (%s for fasth3-score --list; logs in %s)" % (L.VBLIST, L.VBDIR))
        missed.append("VBench not scored")
        return
    for d in L.DIMS:
        diff = got[key][d] - got["off"][d]
        nums = "arm %.4f, OFF %.4f (%+.4f)" % (got[key][d], got["off"][d], diff)
        if diff >= -1e-12:
            say("  VBENCH %-39s PASS %s" % (d + ":", nums))
            continue
        bad, words = tolerance(-diff, abs(got["off"][d] - got["s"][d]) if got["s"] else None)
        say("  VBENCH %-39s MISS %s. %s" % (d + ":", nums, words))
        missed += [d + (" [within 3x spread]" if "within 3 times" in words else "")] if bad else []


def unchanged(head, missed):
    """The byte table's lines for this head: every `unchanged at <head>` line SAME."""
    paths = [os.environ.get("T1574_BYTES"), L.OUT / "BYTES-1574.txt", L.ROOT / "BYTES-1574.txt"]
    path = next((Path(p) for p in paths if p and Path(p).is_file()), None)
    if path is None:
        say("  UNCHANGED: MISS, no BYTES-1574.txt (bytes1574.py writes it)")
        missed.append("unchanged not read")
        return
    rows = [x for x in path.read_text().splitlines() if x.startswith("unchanged at %s:" % head)]
    diff = [x for x in rows if ": SAME" not in x]
    if rows and not diff:
        say("  UNCHANGED at %s: PASS, %d of %d lines SAME (%s)" % (head, len(rows), len(rows), path))
    else:
        say("  UNCHANGED at %s: MISS, %d of %d lines SAME (%s)%s" % (
            head, len(rows) - len(diff), len(rows), path, "".join("\n    " + x[:200] for x in diff[:6])))
        missed.append("unchanged" if rows else "unchanged not read")
    pre = {"H1": "2c against 2b:", "H2": "2f against 2e:"}[head]
    rows = [x for x in path.read_text().splitlines() if x.startswith(pre)]
    if rows:
        same = sum(": SAME" in x for x in rows)
        say("  PREDICTION %s %d of %d SAME (posted; decides nothing)" % (pre, same, len(rows)))


def main():
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    tim, qual = jload(L.OUT / "TIME-1574.json"), jload(L.OUT / "QUAL-1574.json")
    say("VERDICT-1574 (task 1574): each cell alone, by %s. Written %s by tt-project/t1574/verdict1574.py."
        % (L.RULE, time.strftime("%Y-%m-%d %H:%M %Z")))
    say("From %s/: TIME-1574.json %s, QUAL-1574.json %s. PASS = the line holds as written; a TOLERATED miss does not "
        "stop a landing." % (L.OUT, "read" if tim else "NOT THERE", "read" if qual else "NOT THERE"))
    say("Not read by a script: line 9 (no new artifact by eye) and the rule's last picture line (a number is quoted "
        "only after the difference videos and the 2x crops agree with it): the pairs under %s." % L.PAIRS)
    final, land = [], True
    for c, cell in L.CELLS.items():
        missed, head = [], cell["head"]
        on, off, sp = L.arm(c, "on"), L.arm(c, "off"), L.arm(c, "s")
        say()
        say("== %s CELL: ON = %s %s (%s) against OFF = %s %s; spread arm DENSE2 = %s" % (
            cell["name"].upper(), on[0], on[2], head, off[0], off[2], sp[2]))
        t = ((tim or {}).get(c) or {})
        for key in ("on", "ld"):
            a, o = t.get(key), t.get("off")
            tag = L.arm(c, key)[0]
            if not a or a.get("gain") is None or not o:
                words = "MISS, no timed clips read (time1574.py)"
            else:
                words = "%s: %s mean %.3f s, OFF %.3f s: %.3f s under (line %.2f s; OFF max - min %.3f s)%s" % (
                    "PASS" if a["pass"] else "MISS", tag, a["mean"], o["mean"], a["gain"], cell["line"], o["spread"],
                    "" if a["pass"] or not (a.get("why") or o.get("why")) else " [%s]" % "; ".join(
                        x for x in (a.get("why"), o.get("why") and "OFF " + o["why"]) if x))
            if key == "on":
                say("  GAIN LINE: " + words)
                missed += [] if a and a.get("pass") else ["gain line"]
            else:
                say("  beside, %s (the driver's own rung; decides nothing): gain %s" % (tag, words))
        picture(c, "on", qual, missed)
        vbench(c, "on", missed)
        unchanged(head, missed)
        say("  BY EYE (line 9): not read here; look at the pairs before a landing is told.")
        ld_missed = []
        n = len(OUT)
        picture(c, "ld", qual, ld_missed)
        del OUT[n:]
        say("  beside, %s picture lines (decide nothing): %s" % (
            L.arm(c, "ld")[0], "all hold or tolerated" if not ld_missed else "missed: " + ", ".join(ld_missed)))
        final.append("%s: LAND %s" % (cell["name"], head) if not missed
                     else "%s: NO LANDING (%s)" % (cell["name"], ", ".join(missed)))
        land = land and not missed
    say()
    for x in final:
        say(x)
    text = "\n".join(OUT) + "\n"
    L.write(L.OUT / "VERDICT-1574.txt", text)
    sys.stdout.write(text)
    return 3 if not tim or not qual else 0 if land else 1


if __name__ == "__main__":
    sys.exit(main())
