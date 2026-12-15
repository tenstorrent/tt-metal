"""t1925 seconds read-out: one line a timed clip and one a arm from a timing job's rows (time1925.py) and job.log lines.
usage: tread.py <rows file> <tag> <pass> [clip sha] [sound sha]   last line: VERDICT ok | again | unequal"""
import json
import re
import statistics
import sys

path, tag, npass = sys.argv[1:4]
want = tuple(sys.argv[4:6]) if len(sys.argv) >= 6 else None
clips, stops, miss, adaln, rc, quiet, arm_now, pipe = {}, set(), {}, {}, {}, [], None, {}
for line in open(path, errors="replace"):
    line = line.strip()
    if line.startswith("{"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        a = r.get("arm_job")
        if r.get("kind") == "clip":
            clips.setdefault(a, []).append(r)
        elif r.get("kind") == "warm_stop":
            stops.add(a)
        elif r.get("kind") == "pipeline":
            pipe[a] = r
        continue
    m = re.match(r"=== arm (\w+) rc (\d+)", line)
    if m:
        arm_now, rc[m.group(1)] = m.group(1), m.group(2)
    m = re.match(r"JIT cache stats (\w+): (\d+)/(\d+) hits", line)
    if m:
        miss[m.group(1)] = miss.get(m.group(1), 0) + int(m.group(3)) - int(m.group(2))
    if "adaLN tables" in line and arm_now:
        adaln[arm_now] = re.sub(r"^.*adaLN tables", "adaLN tables", line)[:80]
    if line.startswith("QUIET ") or "t1925-" in line:
        quiet.append(line[:200])

verdict, med = "ok", {}
for a in ("tip", "tab"):
    timed = [c for c in clips.get(a, []) if c.get("role") == "timed"]
    shas = {(c["sha"], c["sound_sha"]) for c in clips.get(a, [])}
    for c in timed:
        sec = c.get("sections_s", {})
        steps = c.get("step_end_s", [])
        per = [round(steps[0], 3)] + [round(y - x, 3) for x, y in zip(steps, steps[1:])] if steps else []
        print(
            f"TIMED {tag} p{npass} {a} n{c['n']} wall_s {c['wall_s']} steps {per} prep_s {round(sum(c.get('prep_s', [])), 3)} "
            f"sections {sec} load1 {c.get('load1')} aiclk {c.get('aiclk')} load_end {c.get('load_end')}"
        )
    walls = [c["wall_s"] for c in timed]
    med[a] = statistics.median(walls) if walls else None
    m = miss.get(a)
    state = "stopped itself" if a in stops else f"rc {rc.get(a, '-')}"
    print(
        f"ARM {tag} p{npass} {a} {state} timed {len(walls)} median_s {med[a]} walls {walls} kernels compiled "
        f"{'?' if m is None else m} fsdp {pipe.get(a, {}).get('dit_fsdp')} shas {sorted(shas)} | {adaln.get(a, 'no adaLN tables line')}"
    )
    if len(shas) > 1 or (want and shas and shas != {want}):
        verdict = "unequal"
    elif verdict == "ok" and (a in stops or len(walls) < 3 or m != 0):
        verdict = "again"
both = {(c["sha"], c["sound_sha"]) for a in ("tip", "tab") for c in clips.get(a, [])}
if len(both) > 1:
    verdict = "unequal"
if med.get("tip") and med.get("tab"):
    print(
        f"PAIR {tag} p{npass} tab - tip {med['tab'] - med['tip']:+.3f} s a clip (medians {med['tab']} against {med['tip']})"
    )
for q in quiet[-6:]:
    print("Q " + q)
print(f"VERDICT {verdict}")
