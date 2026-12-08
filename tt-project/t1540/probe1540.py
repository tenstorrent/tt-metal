#!/usr/bin/env python3
"""probe1540.py <data root> <chain state file|-> <label> [<label> ...]: the timing lines of chain1540.sh's PROBE.txt.

CPU only; reads what the jobs left under <data root>/out/<label> (results.jsonl, setup.jsonl, run.log, run.last.log),
the chain's state file (key <label>.<n>: `end <job> <status> <exit>`) and the broker's log of each job.
Per arm: job id and exit status, the SDPA pairs the driver read back from the built program configs, the mean call
seconds over the timed clips (rows with warm_up_clip false: task 1510's statistic), seconds per forward from the step
end times, and for an arm that failed its first error line and the last 20 lines of its log.
"""
import glob
import json
import re
import statistics
import sys
from pathlib import Path

ERR = re.compile(
    r"TT_FATAL|TT_THROW|TT_ASSERT|Traceback|\w*Error\b|\bFATAL\b|\| ERROR|\| CRITICAL|[Oo]ut of [Mm]emory|FAILED|"
    r"T1205_INPUT|T1205_PYTEST_FAIL|T1205 stopped|T1540:|Timeout \(>|Segmentation|core dumped|Killed|CANCELLED|PREEMPTED|[Pp]reempted"
)
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def lines(path):
    try:
        return [ANSI.sub("", l.rstrip("\n")) for l in open(path, errors="replace")]
    except OSError:
        return []


def rows(path):
    out = []
    for l in lines(path):
        try:
            out.append(json.loads(l))
        except ValueError:
            pass
    return out


def jobs_of(state, label):
    """[(key, job id, status, exit)] of the label's steps, the last line of a key wins."""
    last = {}
    for l in lines(state) if state != "-" else []:
        f = l.split("\t")
        if len(f) >= 2 and f[0].rsplit(".", 1)[0] == label:
            last[f[0]] = f[1:]
    out = []
    for key, f in last.items():
        if f[0] == "end" and len(f) >= 4:
            out.append((key, f[1], f[2], f[3]))
        else:
            out.append((key, f[1] if len(f) > 1 else "-", f[0], "-"))
    return out


def broker_log(job):
    found = sorted(glob.glob(f"/var/log/tt-device-broker/*_{job}.log"))
    return found[-1] if found else None


def mean(xs):
    return statistics.mean(xs) if xs else float("nan")


def arm(root, state, label):
    out = [f"arm {label}"]
    o = Path(root) / "out" / label
    res = rows(o / "results.jsonl")
    timed = [r for r in res if not r.get("warm_up_clip")]
    warm = [r for r in res if r.get("warm_up_clip")]
    jobs = jobs_of(state, label)
    if not jobs and res:  # no state file: the job ids the rows carry, exit status not known
        jobs = [(label, j, "unknown", "-") for j in sorted({str(r.get("job")) for r in res})]
    ok = bool(jobs) and jobs[-1][3] == "0" and bool(timed)
    for key, job, status, code in jobs:
        wall = [l.split(":", 1)[1].strip() for l in lines(broker_log(job) or "") if l.startswith("RUNTIME:")]
        out.append(
            f"  {key}: job {job}, status {status}, exit {code}, device wall {wall[-1] if wall else 'not in the log'}"
        )
    if not jobs:
        out.append("  no job recorded for this arm")
    asked = sorted({str(r.get("q_chunks")) for r in res})
    out.append(f"  asked (T1510_Q, length:Q:K): {', '.join(asked) if asked else 'no row'}")
    seen = sorted({tuple(c) for r in res for c in r.get("sdpa_configs") or []})
    for s, ring, win, q, k in seen:
        out.append(f"  SDPA config built: {s} rows a device, ring {ring}, windowed {win}: Q {q}, K {k}")
    said = [l[l.index("T1540 SDPA config") :] for l in lines(o / "run.log") if "T1540 SDPA config" in l]
    out.append(f"  log lines 'T1540 SDPA config' in run.log: {len(said)}" + (f"; last: {said[-1]}" if said else ""))
    if timed:
        calls = [r["call_s"] for r in timed]
        first, later, pre, den, aud, dec = [], [], [], [], [], []
        for r in timed:
            t, m = r.get("step_t") or [], r.get("marks") or {}
            if t and "denoising:start" in m:
                first.append(t[0] - m["denoising:start"])
                pre.append(m["denoising:start"])
            later += [b - a for a, b in zip(t, t[1:])]
            for part, name in ((den, "denoising"), (aud, "audio"), (dec, "vae")):
                if f"{name}:start" in m and f"{name}:end" in m:
                    part.append(m[f"{name}:end"] - m[f"{name}:start"])
        out.append(
            f"  timed clips {len(timed)} (seeds {', '.join(str(r.get('seed')) for r in timed)}): call s "
            f"{', '.join('%.3f' % c for c in calls)}; mean call {mean(calls):.3f} s"
        )
        out.append(
            f"  forwards a call {timed[0].get('events_denoise')}: first {mean(first):.3f} s, later {mean(later):.3f} s each"
            f" (mean of {len(later)}; min {min(later, default=float('nan')):.3f}, max {max(later, default=float('nan')):.3f})"
        )
        out.append(
            f"  parts of a call: before denoise {mean(pre):.3f} s, denoise {mean(den):.3f} s, audio {mean(aud):.3f} s,"
            f" decode {mean(dec):.3f} s; export (outside the call) {mean([r['export_s'] for r in timed if 'export_s' in r]):.3f} s"
        )
    else:
        out.append("  no timed clip kept")
    loads = [r["load_s"] for r in rows(o / "setup.jsonl") if "load_s" in r]
    out.append(
        f"  model load s: {', '.join('%.1f' % x for x in loads) or 'none'}; warm clip call s: "
        f"{', '.join('%.1f' % r['call_s'] for r in warm) or 'none'}"
    )
    if not ok:
        stopped = lines(o / "stopped")
        if stopped:
            out.append(f"  stopped: {' '.join(stopped)[:300]}")
        log = lines(o / "run.last.log")
        src = str(o / "run.last.log")
        if not log and jobs and broker_log(jobs[-1][1]):
            src = broker_log(jobs[-1][1])
            log = lines(src)
        err = next((l for l in log if ERR.search(l)), None)
        out.append(f"  FAILED or not complete. first error line ({src}): {err[:400] if err else 'none found'}")
        out.append("  last 20 log lines:")
        out += ["    " + l[:300] for l in log[-20:]] or ["    (no log)"]
    return out


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__.strip())
    for label in sys.argv[3:]:
        print("\n".join(arm(sys.argv[1], sys.argv[2], label)))
