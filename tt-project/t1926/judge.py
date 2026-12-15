"""t1926: judge one pass of a cell from its rows file. usage: judge.py <rows file> <cell> <pass> <clip sha> <sound sha> <arms sent>

Arms `lazy` and `first` run with MINIMAX_H3_AUDIO_T_SHARD=0, `lazyd` and `firstd` with the key unset (the preset's
default), `enctest` is the tree's own device test. A clip arm is proven by a pass in which it gave its clip with the
expected hashes and the expected split and compiled no kernel (the arms T1926_ANYCOMP names: whatever they compiled,
see chain.sh); `enctest` by its `1 passed`. Prints one line an arm,
`LEFT <arms still to prove or ->` and `VERDICT ok|unequal|wrongsplit|testnotpassed`.
"""

import hashlib
import json
import os
import re
import statistics
import sys
from pathlib import Path

path, cell, npass, want, want_sound, sent = sys.argv[1:7]
rc, secs, misses, tf, passed, perf, clips, stops, tries, quiet = {}, {}, {}, {}, set(), {}, {}, {}, {}, []
arm = None
for line in open(path, errors="replace"):
    line = line.strip()
    if line.startswith("{"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        a = row.get("arm")
        if row.get("kind") == "clip":
            clips[a] = row
        elif row.get("kind") == "warm_stop":
            stops[a] = row
        elif row.get("kind") == "try":
            tries.setdefault(a, []).append(row)
        continue
    m = re.match(r"=== arm (\w+) rc (\d+) after (\d+) s", line)
    if m:
        arm = m.group(1)
        rc[arm], secs[arm] = int(m.group(2)), int(m.group(3))
        continue
    m = re.search(r"JIT cache stats (\w+): (\d+)/(\d+) hits", line)
    if m:
        misses[m.group(1)] = misses.get(m.group(1), 0) + int(m.group(3)) - int(m.group(2))
        continue
    if line.startswith("QUIET "):
        quiet.append(line)
    if arm is None:
        continue
    m = re.search(r"building the audio encoder.*t_factor=(\d+)", line)
    if m:
        tf.setdefault(arm, []).append(int(m.group(1)))
    if re.search(r"\b1 passed", line):
        passed.add(arm)
    m = re.search(r"PERF audio_encode pipeline build (\w+): (.*)", line)
    if m:
        perf.setdefault(arm, []).append(f"{m.group(1)} {m.group(2)[:60]}")

verdict, left = "ok", []
for a in sent.split(","):
    head = f"{cell} p{npass} arm {a}"
    comp = misses.get(a, "?")
    if a == "enctest":
        ok = rc.get(a) == 0 and a in passed
        left += [] if ok else [a]
        stopped = "arm enctest stopped itself" in Path(sys.argv[1]).read_text(errors="replace")
        state = "1 passed" if ok else ("stopped itself or did not run" if rc.get(a, 0) == 0 else f"rc {rc[a]}")
        if not ok and a in rc and not stopped:  # it ran to its end and did not pass (a skip too): no further pass helps
            verdict, state = "testnotpassed", state + ", ran to its end without `1 passed`"
        print(f"TEST {head} {state} after {secs.get(a, '?')} s, kernels compiled {comp} | {'; '.join(perf.get(a, []))}")
        continue
    if a not in clips:
        why = f"stopped itself after {stops[a].get('after_s')} s" if a in stops else "did not run"
        print(f"WARM {head} {why}, kernels compiled {comp}")
        left.append(a)
        continue
    c, on = clips[a], a.endswith("d")
    equal = c.get("sha") == want and c.get("sound_sha") == want_sound
    split = c.get("encoder_t_sharded") is on and tf.get(a) and set(tf[a]) == {8 if on else 1}
    if not equal:
        verdict = "unequal"
    elif not split:
        verdict = "wrongsplit"
    if comp != 0 and a not in os.environ.get("T1926_ANYCOMP", "").split(","):
        left.append(a)
    print(
        f"CLIP {head} split {'on' if on else 'off (key 0)'} sha {c.get('sha')} sound {c.get('sound_sha')} "
        f"{'EQUAL' if equal else 'UNEQUAL'} encoder_t_sharded {c.get('encoder_t_sharded')} t_factor {tf.get(a)} "
        f"{'as expected' if split else 'NOT AS EXPECTED'} wall_s {c.get('wall_s')} arm_s {secs.get(a, '?')} kernels compiled {comp}"
    )
    t = tries.get(a)
    if t:
        enc = [r["encode_s"] for r in t]
        lat = hashlib.sha256(",".join(str(r.get("lat_sha")) for r in t).encode()).hexdigest()[:12]
        med = statistics.median(enc[1:]) if len(enc) > 1 else enc[0]
        print(
            f"TRY {head} new-voice encode_s {enc} median after the first {med:.3f} load_s {[r['load_s'] for r in t]} lat {lat}"
        )
for q in quiet:
    print(q[:400])
print("LEFT " + (",".join(left) or "-"))
print("VERDICT " + verdict)
