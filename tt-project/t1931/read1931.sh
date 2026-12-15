#!/bin/bash
# t1931: the read of job two (broker job 494) from the local copy the watcher made in fetch-two.
# Model-free, read-only, no ssh, short output: the job's code and log, which stage rows each arm has, and for
# each pair of arms how many rows are equal by sha256 and the first row that differs, in call order.
# usage: read1931.sh [folder]
F=${1:-/home/smarton/fasth3/tt-metal/tt-project/t1931/fetch-two}
cd "$F" || exit 2
echo "== DONE"; head -n 2 DONE 2> /dev/null || echo "no DONE file"
echo "== rc file: $(cat rc-two.txt 2> /dev/null || echo missing)"
echo "== broker status"; sed -n '/^STATUS-BEGIN/,/^STATUS-END/p' manifest.txt | sed '1d;$d' | cut -c1-200
echo "== out dir: $(sed -n '/^LS-BEGIN/,/^LS-END/p' manifest.txt | grep -c '\.npy') npy files; markers and clips:"
sed -n '/^LS-BEGIN/,/^LS-END/p' manifest.txt | grep -E "done-|failed-|warmstop-|stop|frames-|sound-" | awk '{print $5, $6, $7, $8, $9}' | head -n 20
echo "== job log: job1931b lines and arm ends"; grep -n -E "^job1931b|^=== arm" job.log | cut -c1-260 | tail -n 24
echo "== job log: first error line"; grep -n -m 1 -E "error|Error|FAILED|Traceback|refus" job.log | cut -c1-300
echo "== job log: last 20 lines"; tail -n 20 job.log | cut -c1-300
echo "== rows.jsonl"
python3 - <<'EOF'
import json
from collections import Counter

last, clip, other = {}, {}, {}
for line in open("rows.jsonl"):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    arm = r.get("arm")
    if r.get("kind") == "t1931":  # the last try of an arm wins, in its own call order
        last.pop((arm, r["name"]), None)
        last[(arm, r["name"])] = r
    elif r.get("kind") == "clip":
        clip[arm] = r
    else:
        other.setdefault(arm, []).append(r)


def fam(n):
    return ".".join(n.split("#")[0].split(".")[:2])


arms = list(dict.fromkeys(a for a, _ in last))
for a in arms:
    c = Counter(fam(n) for (x, n) in last if x == a)
    k = clip.get(a, {})
    print(f"arm {a}: {sum(c.values())} rows: " + ", ".join(f"{f} {n}" for f, n in c.items()))
    print(
        f"  clip: frames {str(k.get('sha'))[:12]} sound {str(k.get('sound_sha'))[:12]} wall {k.get('wall_s')} s"
        f" steps {k.get('steps')} split {k.get('encoder_t_sharded')}"
    )
    for r in other.get(a, [])[:6]:
        print("  other row: " + json.dumps({x: y for x, y in r.items() if x not in ("arm",)})[:300])
want = ["enc.audio", "enc.out", "lowres.in", "lowres.out", "handoff.in", "upscale", "handoff.out", "refine.out"]
for a in arms:
    have = {fam(n) for (x, n) in last if x == a}
    miss = [w for w in want if not any(h == w or h.startswith(w + ".") or h.split(".")[0] == w for h in have)]
    print(f"arm {a}: stage rows missing: {miss or 'none'}")
for a, b in (("off", "on"), ("off", "off2"), ("on", "off2")):
    if a not in arms or b not in arms:
        print(f"{a} against {b}: not both there")
        continue
    names = [n for (x, n) in last if x == a]
    per, first = {}, None
    for n in names:
        rb = last.get((b, n))
        e = per.setdefault(fam(n), [0, 0, 0])
        e[1] += 1
        if rb is None:
            e[2] += 1
        elif rb["sha"] == last[(a, n)]["sha"]:
            e[0] += 1
        elif first is None:
            first = n
    eq = sum(e[0] for e in per.values())
    print(f"{a} against {b}: {eq} of {len(names)} equal; first that differs: {first}")
    print("  " + "; ".join(f"{f} {e[0]}/{e[1]}" + (f" ({e[2]} only in {a})" if e[2] else "") for f, e in per.items()))
EOF
for p in off-on off-off2 on-off2; do
  echo "== compare on the box, $p: $(grep -c '| equal ' cmp-$p.txt 2> /dev/null) equal rows; the other lines:"
  grep -v "| equal " cmp-$p.txt 2> /dev/null | cut -c1-420 | head -n 30
done
echo "== excerpts of the arms' own logs: $(ls excerpt-*.txt 2> /dev/null | tr '\n' ' ')"
