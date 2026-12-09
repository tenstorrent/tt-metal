#!/usr/bin/env python3
"""time1574.py (no arguments): task 1574's timing read, CPU only, from the clip records the driver kept.
Writes <out>/TIME-1574.txt (and TIME-1574.json, which verdict1574.py reads) and prints the table.

Per cell (text, first keyframe) and arm, per seed and the 3-seed mean: seconds a call (call_s), the six forwards
(step_t differences, the first from denoising:start), set-up (the first forward minus one steady forward, the
median of forwards 2..6), text encode, picture encode and audio where the marks hold them, decode with its device
time and joining apart (the decode profile lines of run.log, as harness/bin/fasth3_ab.py reads them), the residue
(call_s minus text encode, picture encode, the six forwards, audio and decode: the parts add up to the call),
host load1 and memory. A clip whose token starts with w is untimed: printed, left out of every mean.
Validity per clip: the arm's bucket (json `bucket` and `buckets_seen`), and noise_sha256 equal to OFF's clip of the
same seed. Then the GAIN LINE of RULE-port-add-1574.txt per cell (PASS / MISS) and the gap to the author's table.
Exit: 0 every arm complete and valid; 3 a timed clip is not there; 4 an arm is not valid (run it again).
Labels, root and output: lib1574.py's environment (T1574_ROOT, T1574_OUT, T1574_OFF, ...).
  harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1574/time1574.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/harness/bin")
import fasth3_ab  # noqa: E402
import lib1574 as L  # noqa: E402
import re  # noqa: E402

PACKED = re.compile(r"packed sequence (\d+) -> bucket (\d+)")
CLIP = re.compile(r"T1205 clip (\S+):")
NAN = float("nan")
COLS = ["call", "text enc", "pic enc", "set-up", "f1", "f2", "f3", "f4", "f5", "f6", "steady", "audio", "decode",
        "dec dev", "dec join", "residue", "load1", "free GB", "avail GB"]
LOGS = {}


def decode_lines(label):
    """{clip name: the decode profile lines of run.log printed for it} (the last render of a clip wins)."""
    if label not in LOGS:
        out, buf = {}, []
        path = L.CLIPS / label / "run.log"
        for line in path.read_text(errors="replace").splitlines() if path.exists() else []:
            if PACKED.search(line):
                buf = []
                continue
            m = CLIP.search(line)
            if m:
                out[m.group(1)] = buf
                buf = []
            elif fasth3_ab.keep(line):
                buf.append(line)
        LOGS[label] = out
    return LOGS[label]


def parts(label, name, j):
    """One clip's row: the columns of COLS. The residue closes the sum, so the parts add up to call_s."""
    m = j.get("marks") or {}
    sec = {k[:-6]: m[k[:-6] + ":end"] - m[k] for k in m if k.endswith(":start") and k[:-6] + ":end" in m}
    st = j.get("step_t") or []
    fw = [b - a for a, b in zip([m.get("denoising:start", NAN)] + st, st)]
    fw += [NAN] * (6 - len(fw))
    steady = statistics.median(fw[1:6]) if len(st) >= 2 else NAN
    dec = sec.get("vae", sec.get("decode", NAN))
    phase = {}
    for x in filter(None, map(fasth3_ab.PHASE.search, decode_lines(label).get(name, []))):
        phase[x.group(1)] = phase.get(x.group(1), 0.0) + float(x.group(2))
    host = j.get("host") or {}
    r = {"call": float(j["call_s"]), "text enc": sec.get("encoder", NAN), "pic enc": sec.get("vae_encode", 0.0),
         "set-up": fw[0] - steady, "steady": steady, "audio": sec.get("audio", 0.0), "decode": dec,
         "dec dev": phase.get("device (dispatch)", NAN), "dec join": phase.get("blend", NAN),
         "load1": host.get("load1", NAN), "free GB": host.get("mem_free_mb", NAN) / 1024,
         "avail GB": host.get("mem_available_mb", NAN) / 1024}
    r.update({"f%d" % (i + 1): fw[i] for i in range(6)})
    r["residue"] = r["call"] - r["text enc"] - r["pic enc"] - sum(fw[:6]) - r["audio"] - dec
    return r


def valid(j, bucket, off):
    """'' when the clip ran in the arm's bucket from OFF's start noise of the same seed, else what is wrong."""
    why = []
    seen = j.get("buckets_seen") or [j.get("bucket")]
    if j.get("bucket") != bucket or set(seen) != {bucket}:
        why.append("bucket %s (seen %s), not %s" % (j.get("bucket"), seen, bucket))
    if j.get("noise_error"):
        why.append("noise record error")
    if off is not None:
        a, b = j.get("noise_sha256") or {}, off.get("noise_sha256") or {}
        if not a or a != b or not all(a.values()):
            why.append("noise_sha256 not OFF's")
    return "; ".join(why)


def fmt(v, nd=2):
    return "-" if v != v else "%.*f" % (nd, v)


def row(tag, name, kind, r, bucket, noise, ok):
    nd = {"load1": 1, "free GB": 0, "avail GB": 0}
    cells = "".join("%9s" % fmt(r.get(c, NAN), nd.get(c, 2)) for c in COLS)
    return "%-7s %-44s %-8s%s %7s  %-9s %s" % (tag, name, kind, cells, bucket, noise, ok)


def main():
    out, res, rc = [], {}, 0
    out.append("TIME-1574 (task 1574): HyperFlow Flash 10 s, 6 forwards; seconds a call and its parts. Written %s by "
               "tt-project/t1574/time1574.py." % time.strftime("%Y-%m-%d %H:%M %Z"))
    out.append("Rule: %s (GAIN LINE). Clips: %s/<label>/. Seeds %s." % (L.RULE, L.CLIPS, L.SEEDS))
    out.append("f1 holds the set-up (set-up = f1 - steady, steady = median of f2..f6). call = text enc + pic enc + "
               "f1..f6 + audio + decode + residue.")
    out.append("dec dev / dec join: the decode's device time and joining, parts of `decode` (run.log's profile lines;"
               " - = no such line for the clip).")
    out.append("An untimed clip (token w*, the first of its kind in the job) is printed and left out of every mean.")
    for cell, c in L.CELLS.items():
        tok, stat = c["token"], {}
        off_label = L.arm(cell, "off")[2]
        off = L.timed(off_label, tok)
        out += ["", "== %s cell (%s-s%s); OFF is %s" % (c["name"].upper(), tok, "/".join(map(str, L.SEEDS)), off_label)]
        out.append("%-7s %-44s %-8s%s %7s  %-9s %s" % ("arm", "clip", "kind", "".join("%9s" % x for x in COLS),
                                                      "bucket", "noise", "valid"))
        for tag, key, label, bucket in c["arms"] + c["beside"]:
            out.append("-- %s %s (%s; bucket %s)" % (tag, label, L.WHAT[key], bucket))
            for name, j in L.warm(label, tok):
                bad = valid(j, bucket, None)
                out.append(row(tag, name, "untimed", parts(label, name, j), j.get("bucket"), "", bad or "ok"))
            got, rows, bad_all = L.timed(label, tok), [], []
            for s in L.SEEDS:
                name = L.clip_name(label, tok, s)
                if s not in got:
                    out.append("%-7s %-44s no clip kept" % (tag, name))
                    continue
                j = got[s]
                bad = valid(j, bucket, off.get(s) if key != "off" else None)
                if key != "off" and s not in off:
                    bad = (bad + "; " if bad else "") + "no OFF clip of this seed"
                r = parts(label, name, j)
                rows.append(r)
                bad_all += ["s%d: %s" % (s, bad)] if bad else []
                noise = str((j.get("noise_sha256") or {}).get("video"))[:8]
                out.append(row(tag, name, "timed", r, j.get("bucket"), noise, bad or "ok"))
            if rows:
                mean = {k: statistics.mean(r[k] for r in rows) for k in COLS}
                out.append(row(tag, "MEAN of %d timed clip(s)" % len(rows), "", mean, "", "", ""))
            calls = [r["call"] for r in rows]
            why = "; ".join(bad_all) or ("%d of %d timed clips" % (len(rows), len(L.SEEDS)) if len(rows) < 3 else "")
            stat[key] = dict(tag=tag, label=label, n=len(rows), valid=not bad_all, why=why,
                             mean=statistics.mean(calls) if calls else None,
                             spread=max(calls) - min(calls) if calls else None, calls=calls)
            if key in ("off", "ld", "on", "s"):
                rc = max(rc, 4) if bad_all else rc or (3 if len(rows) < len(L.SEEDS) else 0)
        a = stat["off"]
        out.append("")
        out.append("GAIN LINE, %s: mean call of the arm's 3 timed clips at least %.2f s under OFF's, and that "
                   "difference larger than max - min of OFF's 3 timed calls." % (c["name"], c["line"]))
        for key in ("ld", "on", "s"):
            s = stat[key]
            head = "GAIN %s %s %s:" % (cell, s["tag"], s["label"])
            note = " (the spread arm: decides nothing)" if key == "s" else ""
            if s["mean"] is None or a["mean"] is None:
                s["pass"], s["gain"] = False, None
                out.append("%s no timed clip of the arm or of OFF: MISS%s" % (head, note))
                continue
            d = a["mean"] - s["mean"]
            full = s["n"] == 3 and a["n"] == 3 and s["valid"] and a["valid"]
            s["gain"], s["pass"] = d, bool(full and d >= c["line"] and d > a["spread"])
            bad = "" if full else " [NOT the rule's line: %s]" % "; ".join(
                x for x in (s["why"] and "arm " + s["why"], a["why"] and "OFF " + a["why"]) if x)
            out.append("%s mean %.3f s against OFF %.3f s: %.3f s under; line %.2f s; OFF max - min %.3f s: %s%s%s"
                       % (head, s["mean"], a["mean"], d, c["line"], a["spread"], "PASS" if s["pass"] else "MISS",
                          bad, note))
        gaps = ["%s %.2f s (%+.2f s)" % (stat[k]["tag"], stat[k]["mean"], stat[k]["mean"] - c["author"])
                for k in ("off", "ld", "on", "s") if stat[k]["mean"] is not None]
        out.append("GAP %s: the author's table %.2f s a call; mean call and the gap to it: %s"
                   % (cell, c["author"], "; ".join(gaps) or "no timed clip"))
        res[cell] = stat
    text = "\n".join(out) + "\n"
    L.write(L.OUT / "TIME-1574.txt", text)
    L.write(L.OUT / "TIME-1574.json", json.dumps(res, indent=1) + "\n")
    sys.stdout.write(text)
    return rc


if __name__ == "__main__":
    sys.exit(main())
