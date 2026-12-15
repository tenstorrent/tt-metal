"""t1925: judge one pass of a cell. usage: judge.py <rows file> <tag> <pass> <clip sha|-> <sound sha|-> <arms sent>

An arm is proven by a pass in which it ran to its clip, compiled no kernel (JIT cache stats: every program a hit) and gave
the listed hashes. Prints CLIP / WARM lines, `LEFT <arms still to prove, or ->` and `VERDICT ok|unequal`.
"""
import json
import re
import sys

path, tag, npass, want, wantsound, arms = sys.argv[1:7]
clips, stops, misses, adaln = {}, {}, {}, {}
arm_now = None
for line in open(path, errors="replace"):
    line = line.strip()
    m = re.match(r"=== arm (\w+) rc", line)
    if m:
        arm_now = m.group(1)
    m = re.match(r"JIT cache stats (\w+): (\d+)/(\d+) hits", line)
    if m:
        misses[m.group(1)] = misses.get(m.group(1), 0) + int(m.group(3)) - int(m.group(2))
    if "adaLN tables" in line and arm_now and arm_now not in adaln:
        adaln[arm_now] = re.sub(r"^.*adaLN tables", "adaLN tables", line)[:90]
    if not line.startswith("{"):
        continue
    try:
        row = json.loads(line)
    except ValueError:
        continue
    if row.get("kind") == "clip":
        clips[row.get("arm")] = row
    elif row.get("kind") == "warm_stop":
        stops[row.get("arm")] = row
left, unequal = [], False
for arm in arms.split(","):
    miss = misses.get(arm)
    if arm in stops or arm not in clips:
        why = f"stopped itself after {stops[arm].get('after_s')} s" if arm in stops else "did not run"
        print(f"WARM {tag} p{npass} arm {arm} {why}, kernels compiled {miss}")
        left.append(arm)
        continue
    c = clips[arm]
    equal = want == "-" or (c["sha"] == want and c["sound_sha"] == wantsound)
    unequal = unequal or not equal
    word = ("RAN" if want == "-" else "EQUAL") if equal else "UNEQUAL"
    print(
        f"CLIP {tag} p{npass} arm {arm} sha {c['sha']} sound {c['sound_sha']} wall_s {c.get('wall_s')} "
        f"kernels compiled {miss} {word} | {adaln.get(arm, 'no adaLN line')}"
    )
    if miss != 0:
        left.append(arm)
print("LEFT " + (",".join(left) or "-"))
print("VERDICT " + ("unequal" if unequal else "ok"))
