#!/usr/bin/env python3
# Task 1949: python3 time1949.py <job folder> <out dir> [<quiet rows log>]
# The table of the one-pass voice job: arms p1 (plain first + last, folder plain), v1 (voice, encoder split off,
# folder voice) and v18 (voice, encoder split on, folder voice8). Per arm over the timed clips of a plan letter
# (a: new pictures + new voice, b: new pictures + the job's voice again): wall and the stage split, the rows packed
# and padded, the sound decode with its trace state, host load and AICLK. Then voice
# minus plain, on minus off with the clip hashes, and the project's table and reconcile (fasth3_ab.py,
# fasth3-reconcile). One forward is the mean step of the clip, so set-up + forwards + denoise other is the denoise
# section exactly and the stages add up to the wall with "other" as the named residue.
# The headers take the box and the ladder from the load rows and the forward count from the timed clips' step ends.
# With a quiet rows log (a broker box's QUIET lines, one per job) the table and the note say per job whether its
# window was clean (a job with no line there says so); without one, a 1-minute load over 8 marks the box as not quiet.
# Writes time.md and note.txt (the ROWS note's text) in <out dir>.
import json
import re
import subprocess
import sys
from pathlib import Path

BIN = Path("/home/smarton/fasth3/tt-metal/tt-project/harness/bin")
REF = re.compile(r"ref2va: reference encode ([\d.]+) s")
QUIET = re.compile(
    r"QUIET tag=t1949-(\S+) .*?load_start=([\d.]+) load_end=([\d.]+) .*?clips=(\d+) clean_clips=(\d+) "
    r".*?window=(\S+ \S+) .*?clean: (\w+)"
)
BOXES = {"bh-glx-803-c21u08": "yyz2-c21u08", "g15blx04": "blx04"}  # the load row's host name: the box's alias
TREE = "c43101b15110"  # the tree both job scripts pin (run1949.sh, c21/job1949c.sh)
ARMS = {
    "p1": "plain first + last",
    "p1s": "plain first + last, short prompt",
    "v1": "voice, encoder split off",
    "v18": "voice, encoder split on",
}
FOLDERS = ("plain", "voice8", "voice")
LETTERS = {"a": "new pictures + new voice", "b": "new pictures + the job's voice again"}
STAGES = (
    "text encode",
    "picture/voice encode",
    "set-up",
    "forwards",
    "denoise other",
    "picture decode",
    "sound decode",
    "other",
)
CHANGED = "encoder,vae_encode,audio,set-up,forwards"  # the parts a voice reference can move
LINE = 0.5  # the order's line for a new voice: gap to the plain twin in seconds


def read(folder):
    rows = []
    for name in FOLDERS:
        f = Path(folder) / name / "rows.jsonl"
        for line in f.read_text().splitlines() if f.exists() else []:
            try:
                rows.append({**json.loads(line), "folder": name})
            except ValueError:
                pass
    return rows


def split(r):
    sec, end = r["sections_s"], r["step_end_s"]
    n = len(end)
    one = (end[-1] - end[0]) / (n - 1) if n > 1 else 0.0
    out = {
        "wall": r["wall_s"],
        "text encode": sec.get("encoder", 0.0),
        "picture/voice encode": sec.get("vae_encode", 0.0),
        "set-up": (end[0] - one) if end else 0.0,
        "forwards": one * n,
        "denoise other": sec.get("denoising", 0.0) - (end[-1] if end else 0.0),
        "picture decode": sec.get("vae", 0.0),
        "sound decode": sec.get("audio", 0.0),
    }
    out["other"] = out["wall"] - sum(out[k] for k in STAGES[:-1])
    out["one forward"] = one
    ref = [float(m.group(1)) for _, x in r["lines"] for m in [REF.search(x)] if m]
    out["reference encode"] = ref[0] if ref else 0.0
    out["export"] = r.get("export_s") or 0.0
    return out


def record(r, job):
    return {
        "arm": r["arm"],
        "seed": r["seed"],
        "kind": "timed" if r["timed"] else "warm",
        "job": job,
        "pid": r["pid"],
        "wall_s": r["wall_s"],
        "sections_s": {k: r["sections_s"].get(k, 0.0) for k in ("encoder", "vae_encode", "denoising", "audio", "vae")},
        "step_end_s": r["step_end_s"],
        "stage_steps": [len(r["step_end_s"])],
        "log": [x for _, x in r["lines"]],
        "load1": r["before"]["load1"],
        "mem_avail_gb": r["before"]["mem_avail_gb"],
    }


def avg(xs):
    return sum(xs) / len(xs) if xs else 0.0


def served(ladder):
    """Serving's ladder (drive1949.py _serve_ladder): every multiple of 2048 rows between its ends is a rung."""
    return bool(ladder) and set(range(2048 * -(-ladder[0] // 2048), min(131072, ladder[-1]) + 1, 2048)) <= set(ladder)


def quiet_rows(folder, log):
    """The QUIET line of each job behind this folder's process folders (a pair folder links to two jobs)."""
    jobs = {}
    for name in FOLDERS:
        p = Path(folder) / name
        if p.exists():
            jobs.setdefault(p.resolve().parent.name, []).append(name)
    found = {}
    for line in Path(log).read_text(errors="replace").splitlines() if log else []:
        m = QUIET.search(line)
        if m and m.group(1) in jobs:
            found[m.group(1)] = m.groups()[1:]
    return [(job, jobs[job], found.get(job)) for job in jobs] if log else []


def main(folder, out, log=None):
    out, rows = Path(out), read(folder)
    out.mkdir(parents=True, exist_ok=True)
    job = Path(folder).name
    clips = [r for r in rows if r.get("kind") == "clip"]
    timed = [r for r in clips if r["timed"]]
    loads = [r for r in rows if r.get("kind") == "load"]
    run = "%s, one pass %s forwards" % (
        "/".join(sorted({BOXES.get(r.get("box"), str(r.get("box"))) for r in loads})) or "box unknown",
        "/".join(str(n) for n in sorted({len(r["step_end_s"]) for r in timed})) or "?",
    )
    text = ["job folder %s, %s, 10 s 1344x768, ErosMax fast, tree %s" % (job, run, TREE)]
    for r in rows:
        if r.get("kind") == "load":
            ladder = r.get("ladder")
            text.append(
                "load %s: encoder time split %s (key %s), sound trace %s, ladder %s, load %s s"
                % (
                    r["folder"],
                    r.get("audio_t_shard"),
                    r.get("audio_t_shard_key"),
                    "on" if r.get("trace_audio") else "OFF",
                    (
                        "serving's, %d rungs, a rung every 2048 rows" % len(ladder)
                        if served(ladder)
                        else "NOT serving's (%s)" % ladder
                    ),
                    r.get("load_s"),
                )
            )
        elif r.get("kind") in ("cut", "stopped", "failed"):
            text.append("%s %s: %s" % (r["folder"], r["kind"], json.dumps({k: r[k] for k in r if k != "folder"})[:300]))
    quiet = quiet_rows(folder, log)
    for name, procs, row in quiet:
        if not row:
            text.append("QUIET %s (%s): no row in the log" % (name, " + ".join(procs)))
            continue
        start, end, n, clean, window, verdict = row
        text.append(
            "QUIET %s (%s): clean %s, %s of %s clips clean, load1 %s at the start and %s at the end, window %s"
            % (name, " + ".join(procs), verdict, clean, n, start, end, window)
        )
    text.append("")
    text.append("clip | plan | wall | rows packed/padded | sound decode s (traced)")
    for r in clips:
        d = r.get("audio_decode") or []
        text.append(
            "%s-s%d | %s | %.2f | %s | %s"
            % (
                r["arm"],
                r["seed"],
                r["plan"],
                r["wall_s"],
                "/".join(str(x) for x in r["seq"]) if r.get("seq") else "?",
                ", ".join("%.2f (%s)" % (x["decode_s"], "traced" if x["traced"] else "untraced") for x in d) or "-",
            )
        )
    recs = out / "recs.jsonl"
    recs.write_text("".join(json.dumps(record(r, job)) + "\n" for r in clips))
    note = [
        "ROWS t1949 %s (%s, %s, served-length prompt unless a row says short):"
        % (
            job,
            run,
            (
                "every arm on serving's 2048-row ladder"
                if loads and all(served(r.get("ladder")) for r in loads)
                else "NOT every arm on serving's 2048-row ladder"
            ),
        )
    ]
    for letter, what in LETTERS.items():
        mean, count, seqs = {}, {}, {}
        for arm in ARMS:
            got = [r for r in clips if r["arm"] == arm and r["plan"] == letter and r["timed"]]
            if not got:
                continue
            parts = [split(r) for r in got]
            mean[arm] = {k: avg([p[k] for p in parts]) for k in parts[0]}
            count[arm] = len(got)
            seqs[arm] = sorted({"/".join(str(x) for x in r["seq"]) for r in got if r.get("seq")})
        if not mean:
            continue
        text += ["", "## %s (%s)" % (letter, what)]
        text.append(
            "arm | clips | rows packed/padded | wall | "
            + " | ".join(STAGES)
            + " | one forward | reference encode | export"
        )
        for arm, m in mean.items():
            text.append(
                "%s | %d | %s | %.2f | " % (arm, count[arm], ",".join(seqs[arm]) or "?", m["wall"])
                + " | ".join("%.2f" % m[k] for k in STAGES)
                + " | %.3f | %.2f | %.2f" % (m["one forward"], m["reference encode"], m["export"])
            )
        for a, b in (("v1", "p1"), ("v18", "p1"), ("v18", "v1"), ("p1", "p1s")):
            if a in mean and b in mean:
                text.append(
                    "%s minus %s: wall %+.2f = " % (a, b, mean[a]["wall"] - mean[b]["wall"])
                    + ", ".join("%s %+.2f" % (k, mean[a][k] - mean[b][k]) for k in STAGES)
                    + " (one forward %+.3f, padded %s against %s)"
                    % (mean[a]["one forward"] - mean[b]["one forward"], ",".join(seqs[a]), ",".join(seqs[b]))
                )
        if "p1" in mean:
            for v in ("v1", "v18"):
                if v == "v1" and "p1s" in mean:
                    gap = mean["p1"]["wall"] - mean["p1s"]["wall"]
                    note.append(
                        "%s, plain with the served-length prompt %.2f s (%d clips, padded %s) against the short prompt %.2f s (%d, padded %s): %+.2f s, one forward %+.3f s"
                        % (
                            letter,
                            mean["p1"]["wall"],
                            count["p1"],
                            ",".join(seqs["p1"]),
                            mean["p1s"]["wall"],
                            count["p1s"],
                            ",".join(seqs["p1s"]),
                            gap,
                            mean["p1"]["one forward"] - mean["p1s"]["one forward"],
                        )
                    )
                if v in mean:
                    gap = mean[v]["wall"] - mean["p1"]["wall"]
                    note.append(
                        "%s, %s: %.2f s (%d clips, padded %s) against plain %.2f s (%d, padded %s): %+.2f s%s"
                        % (
                            letter,
                            ARMS[v],
                            mean[v]["wall"],
                            count[v],
                            ",".join(seqs[v]),
                            mean["p1"]["wall"],
                            count["p1"],
                            ",".join(seqs["p1"]),
                            gap,
                            (
                                (", %s the %.1f s line" % ("under" if gap < LINE else "over", LINE))
                                if letter == "a"
                                else ""
                            ),
                        )
                    )
        if letter == "a" and "v18" in mean and "p1" in mean:
            d = {k: mean["v18"][k] - mean["p1"][k] for k in STAGES}
            top = sorted(d, key=lambda k: -abs(d[k]))[:4]
            note.append("split on minus plain by stage: " + ", ".join("%s %+.2f" % (k, d[k]) for k in top))
    # on against off: the same seed's picture hash, every clip of both voice processes
    pairs = {}
    for r in clips:
        if r["arm"] in ("v1", "v18"):
            pairs.setdefault((r["plan"], r["seed"]), {})[r["arm"]] = r["sha"]
    both = [v for v in pairs.values() if len(v) == 2]
    same = sum(v["v1"] == v["v18"] for v in both)
    text += ["", "picture hashes, split on against off: %d of %d clips byte-identical" % (same, len(both))]
    if both:
        note.append("pictures on against off: %d of %d clips byte-identical" % (same, len(both)))
    if timed:
        load = [r["before"]["load1"] for r in timed]
        clk = [x for r in timed for x in (r["before"].get("aiclk") or [])]
        miss = sum(sum(int(v) for v in (r.get("misses") or {}).values() if isinstance(v, (int, float))) for r in timed)
        dec = {}
        for r in timed:
            for x in r.get("audio_decode") or []:
                dec.setdefault(r["arm"], []).append((x["decode_s"], x["traced"]))
        host = "host load1 %.1f-%.1f, AICLK %s, program cache misses on timed clips %d" % (
            min(load),
            max(load),
            "%d-%d" % (min(clk), max(clk)) if clk else "?",
            miss,
        )
        text += ["", host]
        if quiet:  # the box's own verdict per job, not the load rule
            for name, procs, row in quiet:
                if not row:
                    host += "; QUIET %s: no row" % name
                    continue
                start, end, n, clean, window, verdict = row
                host += "; QUIET %s clean: %s (%s of %s clips, load1 %s to %s)" % (name, verdict, clean, n, start, end)
            if any(q[2] and q[2][5] != "yes" for q in quiet) or (max(load) > 8 and not all(q[2] for q in quiet)):
                host += " (box not quiet)"
        elif max(load) > 8:
            host += " (box not quiet)"
        note.append(host)
        for arm, xs in dec.items():
            line = "sound decode %s: %.2f s mean, traced flag %s" % (
                arm,
                avg([x[0] for x in xs]),
                sorted({x[1] for x in xs}),
            )
            text.append(line)
            note.append(line)
    ab = [sys.executable, str(BIN / "fasth3_ab.py"), "table", str(recs)]
    try:
        text += ["", subprocess.run(ab, capture_output=True, text=True, timeout=120).stdout.strip()]
        for v in [a for a in ("v1", "v18") if any(r["arm"] == a for r in clips)]:
            doc = subprocess.run(
                ab + ["--reconcile", "p1", v, CHANGED], capture_output=True, text=True, timeout=120
            ).stdout
            res = subprocess.run(
                [str(BIN / "fasth3-reconcile")], input=doc, capture_output=True, text=True, timeout=120
            )
            said = (res.stdout.strip() or res.stderr.strip())[:400]
            text.append("reconcile p1 -> %s over %s: %s (exit %d)" % (v, CHANGED, said, res.returncode))
    except (OSError, subprocess.SubprocessError) as exc:
        text.append("fasth3_ab table failed: %s" % exc)
    note.append(
        "These seconds count only with the speaker rows (similarity to the sent voice 0.30 or more): they follow."
    )
    note.append("Table: %s" % (out / "time.md"))
    (out / "note.txt").write_text("\n".join(note) + "\n")
    (out / "time.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
