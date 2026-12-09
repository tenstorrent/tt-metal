#!/usr/bin/env python3
"""time1573.py: task 1573's timing read of the four arms (CPU only, reads the clip records the driver kept).

  time1573.py first            the seed-44 timed call of 1b and of 1a: prints "<1b s> <1a s>" (exit 1: not both kept;
                               exit 4: one of the two ran another bucket than its own, the line says which)
  time1573.py report           checks (bucket, start noise), the table per arm and clip, fasth3_ab.py's table of the
                               steady clips with fasth3-reconcile on 1b and 1c against 1a, and the rule's gain lines
exit of report: 0, 4 an arm ran another bucket than its own (the measurement is invalid), 5 the arms did not start
from the same noise, 3 a clip record is missing.

The records are the driver's <root>/out/<label>/<label>-<token>.json; the decode's device and joining time come from
the decode profile lines of <root>/out/<label>/run.log. Each clip is turned into one record of
tt-project/harness/bin/fasth3_ab.py (wall_s, sections_s, step_end_s, log) and split by that file's own split().
Root: T1526_ROOT (default /home/smarton/fasth3/data/t1573). For a dry run on kept clips:
  T1573_ARMS=1a:flashoff-mo:111616,1b:flashon-mo:109568 T1573_TOKEN=mos-n362-f6-t time1573.py report
"""
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

BIN = Path("/home/smarton/fasth3/tt-metal/tt-project/harness/bin")
sys.path.insert(0, str(BIN))
import fasth3_ab  # noqa: E402

ROOT = Path(os.environ.get("T1526_ROOT", "/home/smarton/fasth3/data/t1573"))
POST = Path(os.environ.get("T1573_POST", str(ROOT / "post-1573")))
TOKEN = os.environ.get("T1573_TOKEN", "ex4s-n362-f6-a")
SEEDS = [int(s) for s in os.environ.get("T1573_SEEDS", "44,42,43").split(",")]
ARMS = [
    tuple(a.split(":"))
    for a in os.environ.get(
        "T1573_ARMS", "1a:flashoff-f1a:111616,1b:flashld-f1b:111360,1c:flashon-f1c:111360,1d:flashld-f1d:111872"
    ).split(",")
]
WHAT = {"1a": "rung 111616, floor off", "1b": "rung 111360, floor off", "1c": "the head as it is", "1d": "rung 111872, floor off (spread arm)"}
GAIN_S = 0.30  # RULE-port-add-1573, GAIN LINE
PACKED = re.compile(r"packed sequence (\d+) -> bucket (\d+)")
CLIP = re.compile(r"T1205 clip (\S+):")


def log_lines(label):
    """{clip name: the decode profile lines printed for it}, and the buckets the log names."""
    out, buf, buckets = {}, [], []
    path = ROOT / "out" / label / "run.log"
    if not path.exists():
        return out, buckets
    for line in path.read_text(errors="replace").splitlines():
        m = PACKED.search(line)
        if m:
            buf = []
            buckets.append(int(m.group(2)))
            continue
        m = CLIP.search(line)
        if m:
            out[m.group(1)] = buf
            buf = []
        elif fasth3_ab.keep(line):
            buf.append(line)
    return out, buckets


def record(label, name, lines):
    path = ROOT / "out" / label / (name + ".json")
    if not path.exists():
        return None
    j = json.loads(path.read_text())
    m = j["marks"]
    sec = {k[:-6]: m[k[:-6] + ":end"] - m[k] for k in m if k.endswith(":start") and k[:-6] + ":end" in m}
    host = j.get("host") or {}
    return dict(
        arm=label,
        seed=j["seed"],
        kind="warm" if j.get("warm_up_clip") else "timed",
        wall_s=j["call_s"],
        sections_s=sec,
        step_end_s=[t - m["denoising:start"] for t in j["step_t"]],
        log=lines.get(name, []),
        load1=round(host.get("load1", 0.0), 1),
        mem_avail_gb=round(host.get("mem_available_mb", 0) / 1024, 1),
        mem_free_gb=round(host.get("mem_free_mb", 0) / 1024, 1),
        job=j.get("job"),
        clip=name,
        bucket=j.get("bucket"),
        buckets_seen=j.get("buckets_seen"),
        noise=j.get("noise_sha256") or {},
        noise_error=j.get("noise_error"),
    )


def arm_records(label):
    """The arm's clips in the plan's order: the untimed clip, then the timed seeds."""
    lines, buckets = log_lines(label)
    names = ["%s-w%s-s%d" % (label, TOKEN, SEEDS[0])] + ["%s-%s-s%d" % (label, TOKEN, s) for s in SEEDS]
    return [r for r in (record(label, n, lines) for n in names) if r], buckets


def timed(recs):
    return [r for r in recs if r["kind"] == "timed"]


def first():
    got = {}
    for key, label, bucket in ARMS[:2]:
        recs, _b = arm_records(label)
        mine = [r for r in timed(recs) if r["seed"] == SEEDS[0]]
        if not mine:
            return 1
        seen = sorted(set(mine[0]["buckets_seen"] or [mine[0]["bucket"]]))
        if seen != [int(bucket)]:
            print("%s (%s) ran bucket %s on seed %d, not %s" % (key, label, seen, SEEDS[0], bucket))
            return 4
        got[key] = mine[0]["wall_s"]
    print("%.2f %.2f" % (got[ARMS[1][0]], got[ARMS[0][0]]))
    return 0


def run(cmd, stdin=None):
    p = subprocess.run(cmd, input=stdin, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def report():
    rc = 0
    allrecs, by = [], {}
    print("TIMING-1573: HyperFlow Flash, 15 s, first keyframe (%s), seeds %s; root %s" % (TOKEN, SEEDS, ROOT))
    print()
    print("CHECKS (each arm's bucket, the same start noise a seed in every arm)")
    for key, label, bucket in ARMS:
        recs, buckets = arm_records(label)
        by[key] = recs
        allrecs += recs
        n = len(timed(recs))
        seen = sorted({b for r in recs for b in (r["buckets_seen"] or [r["bucket"]])})
        ok = bool(recs) and seen == [int(bucket)] and set(buckets) <= {int(bucket)}
        print(
            "CHECK %s %s (%s): %d timed clip(s) of %d, %d untimed; bucket in the records %s, in run.log %s; wanted %s: %s"
            % (key, label, WHAT.get(key, ""), n, len(SEEDS), len(recs) - n, seen, sorted(set(buckets)), bucket,
               "ok" if ok else ("WRONG BUCKET: the arm is INVALID" if recs else "no clip record"))
        )
        if recs and not ok:
            rc = 4
        if n < len(SEEDS):
            rc = rc or 3
        for r in recs:
            if r["noise_error"]:
                print("CHECK %s %s: start-noise record error: %s" % (key, r["clip"], r["noise_error"]))
                rc = rc or 5
        jobs = sorted({str(r["job"]) for r in recs})
        if len(jobs) > 1:
            print(
                "CHECK %s %s: its clips come from %d jobs (%s): the arm was resumed, and the first clip of a later job "
                "had no untimed clip before it in its process: that clip's time is NOT comparable (see the job column)"
                % (key, label, len(jobs), ", ".join(jobs))
            )
    for seed in SEEDS:
        shas = {}
        for key, _label, _b in ARMS:
            for r in timed(by[key]):
                if r["seed"] == seed:
                    shas[key] = (r["noise"].get("video", "?")[:12], r["noise"].get("audio", "?")[:12])
        same = len(set(shas.values())) == 1
        print(
            "CHECK noise seed %d: %s: %s"
            % (seed, " ".join("%s video %s audio %s" % (k, v[0], v[1]) for k, v in shas.items()) or "no clip",
               "the same in %d arm(s)" % len(shas) if same else "NOT THE SAME: the picture rows are INVALID")
        )
        if shas and not same:
            rc = rc if rc == 4 else 5
    print()
    print("PER CLIP (seconds; f1 is the first forward with its set-up, set-up = f1 minus the steady forward, the median of f2..f6)")
    print("| arm | clip | kind | call | text encode | picture encode | set-up | f1 | f2 | f3 | f4 | f5 | f6 | steady forward | forwards | decode | decode device | decode joining | load | available GB | free GB | job |")
    print("|" + "---|" * 22)
    for key, label, _b in ARMS:
        for r in by[key]:
            try:
                parts = fasth3_ab.split(r)
            except (KeyError, IndexError, statistics.StatisticsError) as e:
                print("| %s | %s | %s | %.2f | record cannot be split: %r |" % (key, r["clip"], r["kind"], r["wall_s"], e))
                continue
            se = r["step_end_s"]
            fw = [se[0]] + [se[i] - se[i - 1] for i in range(1, len(se))]
            fw += [float("nan")] * (6 - len(fw))
            print(
                "| %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %s | %s | %s | %s |"
                % (key, r["clip"], "untimed" if r["kind"] == "warm" else "timed", r["wall_s"],
                   r["sections_s"].get("encoder", float("nan")), r["sections_s"].get("vae_encode", float("nan")),
                   parts["set-up"], " | ".join("%.2f" % f for f in fw[:6]), statistics.median(fw[1:6]), parts["forwards"],
                   r["sections_s"]["vae"], parts["decode device"], parts["decode joining"],
                   r["load1"], r["mem_avail_gb"], r["mem_free_gb"], r["job"])
            )
    print()
    print("PER ARM, the timed clips (seconds a call)")
    print("| arm | label | clips | mean call | min | max | max - min | mean forwards | mean steady forward | against 1a |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    stat = {}
    for key, label, _b in ARMS:
        rs = timed(by[key])
        if not rs:
            print("| %s | %s | 0 | - | - | - | - | - | - | - |" % (key, label))
            continue
        calls = [r["wall_s"] for r in rs]
        fwd = [fasth3_ab.split(r)["forwards"] for r in rs]
        one = [statistics.median([r["step_end_s"][i] - r["step_end_s"][i - 1] for i in range(1, len(r["step_end_s"]))]) for r in rs]
        stat[key] = dict(n=len(calls), mean=statistics.mean(calls), spread=max(calls) - min(calls))
        base = stat.get(ARMS[0][0])
        print(
            "| %s | %s | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s |"
            % (key, label, len(calls), stat[key]["mean"], min(calls), max(calls), stat[key]["spread"],
               statistics.mean(fwd), statistics.mean(one), "%+.2f" % (stat[key]["mean"] - base["mean"]) if base and key != ARMS[0][0] else "-")
        )
    POST.mkdir(parents=True, exist_ok=True)
    ab = POST / "ab-1573.jsonl"
    keys = ("arm", "seed", "kind", "wall_s", "sections_s", "step_end_s", "log", "load1", "mem_avail_gb", "mem_free_gb", "job")
    ab.write_text("".join(json.dumps({k: r[k] for k in keys}) + "\n" for r in allrecs))
    print()
    print("STEADY CLIPS (fasth3_ab.py table %s; it leaves out a process's first two clips, so seed %d is not in it)" % (ab, SEEDS[0]))
    print(run([sys.executable, "-I", str(BIN / "fasth3_ab.py"), "table", str(ab)])[1])
    base = ARMS[0][1]
    for key, label, _b in ARMS[1:3]:
        c, out = run([sys.executable, "-I", str(BIN / "fasth3_ab.py"), "table", str(ab), "--reconcile", base, label, "forwards"])
        if c != 0:
            print("RECONCILE %s against %s: no steady clip in both arms (%s)" % (key, ARMS[0][0], out.splitlines()[-1] if out else "no output"))
            continue
        c, line = run([sys.executable, "-I", str(BIN / "fasth3-reconcile")], stdin=out)
        print("RECONCILE %s against %s (forwards): %s" % (key, ARMS[0][0], "the forwards explain the clip change within 0.1 s" if c == 0 and not line else line or "exit %d" % c))
    print()
    print("GAIN LINES (the rule: the mean call of the arm's 3 timed clips at least %.2f s under 1a's, and that difference larger than max minus min of 1a's 3 timed calls)" % GAIN_S)
    a = stat.get(ARMS[0][0])
    for key, label, _b in ARMS[1:]:
        s = stat.get(key)
        if not a or not s:
            print("GAIN %s: no timed clips to compare" % key)
            continue
        d = a["mean"] - s["mean"]
        gains = d >= GAIN_S and d > a["spread"]
        short = "" if a["n"] == len(SEEDS) == s["n"] == 3 else " (NOT the rule's line: %d and %d timed clips, not 3 and 3)" % (s["n"], a["n"])
        note = " (the spread arm: decides nothing)" if key == "1d" else ""
        print(
            "GAIN %s %s: mean %.2f s against 1a %.2f s: %.2f s under; line %.2f s and 1a's max - min %.2f s: %s%s%s"
            % (key, label, s["mean"], a["mean"], d, GAIN_S, a["spread"], "GAINS" if gains else "NO GAIN", short, note)
        )
    return rc


if __name__ == "__main__":
    if sys.argv[1:] == ["first"]:
        sys.exit(first())
    if sys.argv[1:] == ["report"]:
        sys.exit(report())
    sys.exit(__doc__.strip())
