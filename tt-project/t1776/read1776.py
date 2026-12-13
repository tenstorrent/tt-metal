"""read1776.py <out dir>...: the rows of task 1776's jobs from their own records (no device, no numpy).

Each <out dir> is one label's folder (.../audio-traces/out/<label>/ with results.jsonl and setup.jsonl). Printed:
  per label, per clip in the order made: token, frames, pid, audio decode s (the driver's audio:start/audio:end
    marks), call s, the stage split, load1, the audio traces (live/held), hold MB, DRAM MB, trace MB, RSS MB;
  L1 per label: the clips whose length the same process made before and whose length is not the previous clip's:
    how many decode the sound in under 0.2 s, min/median/max;
  L2 per label: the device DRAM after the load, the step at each first clip of a length, the end of the plan, RSS;
  L3: each token that two labels have: is the noise, frame 0, all frames, the sound the same (sha256); and in one
    label the repeats of a token (same length, seed, mode = same noise): the arm's own run-to-run;
  L4 per label: the steady clips (same length as the previous clip of the process): call s and the stage split.
hold MB is the sum of the tracers' capture_hold_bytes: DRAM bytes a bank that each capture holds (the largest of the
chips); 0 when the hold is off or the build has no ttnn.trace_capture_hold_bytes. DRAM MB and trace MB are bytes
allocated a bank (ttnn.get_memory_view); "-" where the record has no such read (its error text is in the record).
"""
import json
import re
import statistics
import sys
from pathlib import Path

TOKEN = re.compile(r"(w?[hlx]?(?:ex4|mo|sc1|vo)s-n(\d+)-f\d-[eatv]-s\d+)(?:-r\d)?$")
STAGES = ("encoder", "vae_encode", "denoising", "audio", "vae")
LIMIT = 0.2
MB = 1024 * 1024


def rows_of(d):
    """The clip records of one label in the order made (a clip recorded twice: its last record), and the loads."""
    clips, loads = {}, []
    f = d / "results.jsonl"
    for line in f.read_text().splitlines() if f.is_file() else []:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        m = TOKEN.search(str(r.get("clip") or ""))
        if not m or not isinstance(r.get("marks"), dict):
            continue
        r["_token"], r["_base"] = m.group(0), m.group(1)
        r["_frames"] = int(r.get("frames") or m.group(2))
        clips.pop(r["clip"], None)
        clips[r["clip"]] = r
    f = d / "setup.jsonl"
    for line in f.read_text().splitlines() if f.is_file() else []:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("kind") == "load":
            loads.append(r)
    out, by_proc = list(clips.values()), {}
    for r in out:
        proc = (r.get("pid"), r.get("process_start"))
        before = r.get("lengths_before")
        if before is None:  # a record without the list: the clips of the same process before it in the file
            before = list(by_proc.get(proc, []))
        by_proc.setdefault(proc, []).append(r["_frames"])
        r["_seen"], r["_prev"] = r["_frames"] in before, before[-1] if before else None
    return out, loads


def stage(r, s):
    m = r["marks"]
    return round(m[f"{s}:end"] - m[f"{s}:start"], 3) if f"{s}:end" in m and f"{s}:start" in m else None


class M(float):
    """A count of MB: printed with one decimal."""


def mem(x, kind):
    v = (x.get(f"device_{kind}") or {}).get("total_bytes_allocated_per_bank")
    return None if v is None else M(v / MB)


def step(a, b):
    return None if a is None or b is None else M(a - b)


def traces(r):
    t = r.get("audio_traces")
    if t is None:
        return None, None
    return f"{sum(1 for x in t if x.get('live'))}/{len(t)}", M(sum(x.get("capture_hold_bytes", 0) for x in t) / MB)


def show(v):
    return "-" if v is None else f"{v:.1f}" if isinstance(v, M) else f"{v:.3f}" if isinstance(v, float) else str(v)


def table(head, rows):
    rows = [[show(v) for v in r] for r in rows]
    wide = [max(len(str(x[i])) for x in [head] + rows) for i in range(len(head))]
    for r in [head] + rows:
        print("  " + "  ".join(str(v).ljust(w) for v, w in zip(r, wide)).rstrip())


def spread(v):
    return f"min {min(v):.3f}  median {statistics.median(v):.3f}  max {max(v):.3f}" if v else "no such clip"


def same(a, b, key):
    return "n/a" if a.get(key) is None or b.get(key) is None else "same" if a[key] == b[key] else "DIFFERS"


labels = {}
for arg in sys.argv[1:]:
    d = Path(arg)
    labels[d.name] = rows_of(d)
if not labels:
    sys.exit("read1776.py <out dir>...")

for label, (clips, loads) in labels.items():
    print(f"== {label}: {len(clips)} clips, {len({r.get('pid') for r in clips})} process(es)")
    for s in loads:
        m = s.get("mem1776") or {}
        print(f"  load: pid {show(m.get('pid'))}  tree {s.get('tree')}  load_s {show(s.get('load_s'))}  DRAM MB {show(mem(m, 'dram'))}"
              f"  trace MB {show(mem(m, 'trace'))}  RSS MB {show(m.get('rss_mb'))}")  # fmt: skip
    body = []
    for r in clips:
        live, hold = traces(r)
        body.append([r["_token"], r["_frames"], r.get("pid"), stage(r, "audio"), r.get("call_s")]
                    + [stage(r, s) for s in STAGES]
                    + [M((r.get("host") or {}).get("load1", 0.0)), live, hold, mem(r, "dram"), mem(r, "trace"), r.get("rss_mb")])  # fmt: skip
    table(["clip", "frames", "pid", "audio_decode_s", "call_s", *STAGES, "load1", "traces live/held", "hold MB",
           "DRAM MB", "trace MB", "RSS MB"], body)  # fmt: skip

print(
    f"\nL1: audio decode s of a clip whose length its process made before and is not the previous clip's (limit {LIMIT} s)"
)
for label, (clips, _) in labels.items():
    v = [stage(r, "audio") for r in clips if r["_seen"] and r["_prev"] != r["_frames"]]
    v = [x for x in v if x is not None]
    first = [x for x in (stage(r, "audio") for r in clips if not r["_seen"]) if x is not None]
    print(
        f"  {label}: {sum(1 for x in v if x < LIMIT)} of {len(v)} under {LIMIT} s; {spread(v)}; each: {' '.join(f'{x:.3f}' for x in v)}"
    )
    print(f"  {label}: first clip of a length in its process ({len(first)}): {spread(first)}")

print("\nL2: memory (MB a bank on the device; RSS of the process)")
for label, (clips, loads) in labels.items():
    at_load = {(s.get("mem1776") or {}).get("pid"): s.get("mem1776") or {} for s in loads}
    last = {}
    for r in clips:
        pid = r.get("pid")
        prev = last.get(pid, at_load.get(pid, {}))
        if not r["_seen"]:
            a, b = mem(r, "dram"), mem(prev, "dram")
            ta, tb = mem(r, "trace"), mem(prev, "trace")
            print(f"  {label}: first {r['_frames']} (pid {show(pid)}): DRAM {show(a)} step {show(step(a, b))}"
                  f"  trace {show(ta)} step {show(step(ta, tb))}  hold MB {show(traces(r)[1])}")  # fmt: skip
        last[pid] = r
    for pid, r in last.items():
        a, b = mem(r, "dram"), mem(at_load.get(pid, {}), "dram")
        print(f"  {label}: end (pid {show(pid)}): DRAM {show(a)}, since the load {show(step(a, b))}; trace {show(mem(r, 'trace'))};"
              f" traces live/held {show(traces(r)[0])}, hold MB {show(traces(r)[1])}; RSS {show(r.get('rss_mb'))}, peak {show(r.get('rss_peak_mb'))}")  # fmt: skip

print("\nL3: the same token in two labels (sha256 of the noise, frame 0, all frames, the sound)")
KEYS = ("noise_sha256", "frame0_sha256", "frames_sha256", "audio_sha256")
names = list(labels)
for i, a in enumerate(names):
    for b in names[i + 1 :]:
        ra, rb = ({r["_token"]: r for r in labels[x][0]} for x in (a, b))
        both = [t for t in ra if t in rb]
        if not both:
            continue
        body = [[t] + [same(ra[t], rb[t], k) for k in KEYS] for t in both]
        ok = sum(1 for r in body if r[2:] == ["same"] * 3)
        print(f"  {a} against {b}: {ok} of {len(both)} tokens the same in frame 0, all frames and the sound")
        table(["token", "noise", "frame0", "frames", "audio"], body)
print("L3: the repeats of a token in one label (the arm's own run-to-run)")
for label, (clips, _) in labels.items():
    groups = {}
    for r in clips:
        groups.setdefault(r["_base"], []).append(r)
    body = [
        [base, len(g)] + [f"{len({str(r.get(k)) for r in g})} distinct" for k in KEYS]
        for base, g in groups.items()
        if len(g) > 1
    ]
    ok = sum(1 for r in body if r[3:] == ["1 distinct"] * 3)
    print(f"  {label}: {ok} of {len(body)} repeated tokens the same in every repeat")
    if body:
        table(["token", "clips", "noise", "frame0", "frames", "audio"], body)

print("\nL4: steady clips (the length of the previous clip of the process)")
for label, (clips, _) in labels.items():
    steady = [r for r in clips if r["_seen"] and r["_prev"] == r["_frames"]]
    if not steady:
        print(f"  {label}: no such clip")
        continue
    print(f"  {label}: call_s {spread([r['call_s'] for r in steady if r.get('call_s') is not None])}")
    table(
        ["clip", "frames", "call_s", *STAGES],
        [[r["_token"], r["_frames"], r.get("call_s")] + [stage(r, s) for s in STAGES] for r in steady],
    )
