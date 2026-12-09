"""t1633: the seconds gate of RULE-add-1633.txt from the lane records alone, base label against arm label.

Usage: python3 -I gate1633.py <root>/out <base label> <arm label>
Per arm: the three timed clips (the warm-up clip left out), their call seconds, the steady forward (median step gap), the
set-up (first step's end minus one steady forward), the host's 1-minute load, the job each clip ran in and the pins the
driver logged. Last line: `GATE pass` when the arm's mean call is 0.10 s or more under the base's, else `GATE miss`.
"""
import json
import statistics
import sys
from pathlib import Path

root, labels = Path(sys.argv[1]), sys.argv[2:4]
rows = {}
for label in labels:
    last = {}
    for line in open(root / label / "results.jsonl"):
        r = json.loads(line)
        if "call_s" in r and not r.get("warm_up_clip"):
            last[r["clip"]] = r
    rs = list(last.values())
    if not rs:
        print(f"GATE miss: no timed clip of {label}")
        sys.exit(0)
    fw = [statistics.median(b - a for a, b in zip(r["step_t"], r["step_t"][1:])) for r in rs]
    den = [r["marks"].get("denoising:end", 0.0) - r["marks"].get("denoising:start", 0.0) for r in rs]
    rows[label] = dict(
        n=len(rs),
        call=statistics.mean(r["call_s"] for r in rs),
        forward=statistics.mean(fw),
        denoise=statistics.mean(den),
        load=[round(r["host"]["load1"], 1) for r in rs],
        jobs=sorted({str(r.get("job")) for r in rs}),
    )
    print(
        f"{label}: n={len(rs)} mean call {rows[label]['call']:.3f} s, steady forward {rows[label]['forward'] * 1000:.1f} ms,"
        f" denoise {rows[label]['denoise']:.3f} s, load1 {rows[label]['load']}, jobs {rows[label]['jobs']},"
        f" mode key {rs[-1].get('agmm_mode_env')!r}"
    )
    for r in rs:
        print(f"  {r['clip']} call {r['call_s']:.3f} s seed {r.get('seed')} noise {str(r.get('noise_sha256'))[:12]}")
    pins = rs[-1].get("pins") or {}
    for k in sorted(pins):
        print(f"  pins {k}: {json.dumps(pins[k], sort_keys=True)[:300]}")
b, a = rows[labels[0]], rows[labels[1]]
same_job = {j.rsplit("-", 1)[0] for j in b["jobs"]} == {j.rsplit("-", 1)[0] for j in a["jobs"]}
d, df = b["call"] - a["call"], (b["forward"] - a["forward"]) * 1000
print(f"saving: {d:+.3f} s a clip, {df:+.1f} ms a steady forward; both arms in one job: {same_job}")
ok = d >= 0.10 and b["n"] == 3 and a["n"] == 3
print(
    f"GATE {'pass' if ok else 'miss'}: base {b['call']:.3f} s, arm {a['call']:.3f} s, saved {d:+.3f} s (line: 0.10 s)"
)
