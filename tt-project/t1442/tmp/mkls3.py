#!/usr/bin/env python3
"""mkls3.py: one-off editor (task 1442, 17:05 PST 12-07): makes postd1442.sh from postc1442.sh and gives l3rule1442.sh,
l3rule1442.py and table3_1442.py the env ARM3 (default L3 = unchanged output) so arm Ls3 is read by the same steps
with L3 beside it. Each replacement must be found exactly the stated number of times; files change by rename."""
import os
import sys

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def edit(src, dst, reps):
    s = open(f"{D}/{src}").read()
    for old, new, n in reps:
        assert s.count(old) == n, (src, old, s.count(old))
        s = s.replace(old, new)
    tmp = f"{D}/{dst}.tmp-mk"
    open(tmp, "w").write(s)
    os.chmod(tmp, os.stat(f"{D}/{src}").st_mode)
    os.rename(tmp, f"{D}/{dst}")


edit("postc1442.sh", "postd1442.sh", [
    ("# postc1442.sh: rows and looks of arm L3", "# postd1442.sh: postc1442.sh for arm $ARM3 (Ls3: L3 with the attention matmul at hifi2; order of 16:55 PST 12-07),\n# L3 beside it in every panel and table. Made by tmp/mkls3.py.\n# postc1442.sh: rows and looks of arm L3", 1),
    ("set -u\n", "set -u\nA3=${ARM3:?arm label, e.g. Ls3}; [ \"$A3\" != L3 ] || { echo 'L3 is postc1442.sh'; exit 2; }; PF=c$A3\n", 1),
    ("n=L3-ex4fl-10-f3-eu-s$s; j=$DD/out/L3/$n.json", "n=$A3-ex4fl-10-f3-eu-s$s; j=$DD/out/$A3/$n.json", 1),
    ('grep -qs "\\"arm\\": \\"L3\\", \\"seed\\": $s,"', 'grep -qs "\\"arm\\": \\"$A3\\", \\"seed\\": $s,"', 1),
    ('"L3:$s:$c"', '"$A3:$s:$c"', 1),
    ('rm -f "$DD"/out/L3/*-w.yuv', 'rm -f "$DD"/out/$A3/*-w.yuv', 1),
    ('log "no L3 clip yet"', 'log "no $A3 clip yet"', 1),
    ("n=L3-ex4fl-10-f3-eu-s$s; S=srv", "n=$A3-ex4fl-10-f3-eu-s$s; L3=L3-ex4fl-10-f3-eu-s$s; S=srv", 1),
    ("P=$R/pulse/c3-s$s", "P=$R/pulse/$PF-s$s", 1),
    ('echo "$n|L3, 3 forwards|3|$R/clips/$n-raw.mp4"; }', 'echo "$L3|L3, 3 forwards|3|$R/clips/$L3-raw.mp4"; echo "$n|$A3, 3 forwards|3|$R/clips/$n-raw.mp4"; }', 1),
    ("pulse-c3-s$s.log", "pulse-$PF-s$s.log", 2),
    ('"L 4 forwards=$R/clips/$L4-raw.mp4" "L3 3 forwards=$R/clips/$n-raw.mp4")', '"L3 3 forwards=$R/clips/$L3-raw.mp4" "$A3 3 forwards=$R/clips/$n-raw.mp4")', 1),
    ("crops/c3-s$s-$wn.jpg", "crops/$PF-s$s-$wn.jpg", 2),
    ("crops/c3-eyes-move-s$s.jpg", "crops/$PF-eyes-move-s$s.jpg", 2),
    ('"L=$R/clips/$L4-raw.mp4" "L3=$R/clips/$n-raw.mp4"', '"L3=$R/clips/$L3-raw.mp4" "$A3=$R/clips/$n-raw.mp4"', 1),
    ("look/c3-s$s-diffmean.jpg", "look/$PF-s$s-diffmean.jpg", 2),
    ('"$R/clips/$L4-diff.mp4" "$R/clips/$n-diff.mp4"', '"$R/clips/$L3-diff.mp4" "$R/clips/$n-diff.mp4"', 1),
    ('series+=("L3 s$s=$R/clips/L3-ex4fl-10-f3-eu-s$s-raw.mp4")', 'series+=("$A3 s$s=$R/clips/$A3-ex4fl-10-f3-eu-s$s-raw.mp4")', 1),
    ("o=$R/headturn/series3.txt", "o=$R/headturn/series-$A3.txt", 1),
    ('"$R/headturn/series.txt" "$o" > "$R/headturn/dip3.txt"', '"$R/headturn/series.txt" "$R/headturn/series3.txt" "$o" > "$R/headturn/dip-$A3.txt"', 1),
    ('"$PY" -I -B "$D/table3_1442.py" > "$R/ROWS-L3.txt.tmp" 2>> "$R/log/postc.log" && mv "$R/ROWS-L3.txt.tmp" "$R/ROWS-L3.txt"',
     'ARM3=$A3 "$PY" -I -B "$D/table3_1442.py" > "$R/ROWS-$A3.txt.tmp" 2>> "$R/log/postc.log" && mv "$R/ROWS-$A3.txt.tmp" "$R/ROWS-$A3.txt"', 1),
    ("log \"L3 seeds '$have': rows in $R/ROWS-L3.txt, crops $R/crops/c3-s<seed>-{sign,leaves,fur,eyes}.jpg and c3-eyes-move-s<seed>.jpg, diff mean $R/look/c3-s<seed>-diffmean.jpg\"",
     "log \"$A3 seeds '$have': rows in $R/ROWS-$A3.txt, crops $R/crops/$PF-s<seed>-{sign,leaves,fur,eyes}.jpg and $PF-eyes-move-s<seed>.jpg, diff mean $R/look/$PF-s<seed>-diffmean.jpg\"", 1),
])
edit("l3rule1442.sh", "l3rule1442.sh", [
    ("set -u\n", "set -u\nA3=${ARM3:-L3}   # Ls3 (order of 16:55 PST 12-07): the same rows for L3 with the attention matmul at hifi2\n", 1),
    ("n=L3-ex4fl-10-f3-eu-s$seed", "n=$A3-ex4fl-10-f3-eu-s$seed", 1),
    ('log "FAILED crisp L3"', 'log "FAILED crisp $A3"', 1),
    ('"$PY" -I "$T/t1442/l3rule1442.py" > "$R/ROWS-L3-rule.txt.tmp" 2>> "$R/log/l3rule.log" && mv "$R/ROWS-L3-rule.txt.tmp" "$R/ROWS-L3-rule.txt"',
     'ARM3=$A3 "$PY" -I "$T/t1442/l3rule1442.py" > "$R/ROWS-$A3-rule.txt.tmp" 2>> "$R/log/l3rule.log" && mv "$R/ROWS-$A3-rule.txt.tmp" "$R/ROWS-$A3-rule.txt"', 1),
    ('touch "$R/log/l3rule.done"', 'touch "$R/log/$( [ "$A3" = L3 ] && echo l3rule || echo rule-$A3 ).done"', 1),
])
edit("l3rule1442.py", "l3rule1442.py", [
    ('ARMS = {"S": ("srv", 4), "L": ("L", 4), "L3": ("L3", 3)}\n',
     'ARMS = {"S": ("srv", 4), "L": ("L", 4), "L3": ("L3", 3)}\nARM = os.environ.get("ARM3", "L3")   # Ls3: L3 with the attention matmul at hifi2, L3 and L beside it\nif ARM != "L3":\n    ARMS[ARM] = (ARM, 3)\n', 1),
    ('    print("arm L3 (v1n + LightX2V x1.0, 3 forwards, four speed defaults on), seeds 44, 42, 43, by RULE.txt\'s own measures;")\n    print("arm L (4 forwards) beside it. R2, R6, R7 and R8 are not in this table (ROWS-L3.txt, the crops and the diff videos).")\n    for arm in ("L3", "L"):',
     '    if ARM == "L3":\n        print("arm L3 (v1n + LightX2V x1.0, 3 forwards, four speed defaults on), seeds 44, 42, 43, by RULE.txt\'s own measures;")\n        print("arm L (4 forwards) beside it. R2, R6, R7 and R8 are not in this table (ROWS-L3.txt, the crops and the diff videos).")\n    else:\n        print(f"arm {ARM} (L3 with only MINIMAX_H3_SDPA_MM_FIDELITY=hifi2: v1n + LightX2V x1.0, 3 forwards), seeds 44, 42, 43, by RULE.txt\'s")\n        print(f"own measures, each against S; arms L3 and L beside it. R2, R6, R7 and R8: ROWS-{ARM}.txt, the crops and the diff videos.")\n    for arm in (("L3", "L") if ARM == "L3" else (ARM, "L3", "L")):', 1),
    ('            print(f"  {arm:<3}{rule:<3}{mark:<9}', '            print(f"  {arm:<4}{rule:<3}{mark:<9}', 1),
])
edit("table3_1442.py", "table3_1442.py", [
    ('S_CLEAN = 10.18', 'ARM = os.environ.get("ARM3", "L3")   # Ls3 (order of 16:55 PST 12-07): L3 with the attention matmul at hifi2\nPF = "c3" if ARM == "L3" else "c" + ARM\nif ARM != "L3":\n    ARMS.append((ARM, ARM + "-ex4fl-10-f3-eu-s{}", R, "L3 with only MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 (arm Ls\'s attention matmul)"))\nS_CLEAN = 10.18', 1),
    ('open(f"{R}/headturn/dip3.txt")', 'open(f"{R}/headturn/dip3.txt" if ARM == "L3" else f"{R}/headturn/dip-{ARM}.txt")', 1),
    ('    print("Arm L3: ErosMax 50-step file + LightX2V x1.0 at 3 Euler forwards (arm L\'s load and switches), hedgehog ex4 first+last,")',
     '    print(f"Arm {ARM}: ErosMax 50-step file + LightX2V x1.0 at 3 Euler forwards (arm L\'s load and switches"\n          + ("" if ARM == "L3" else ", attention matmul at hifi2") + "), hedgehog ex4 first+last,")', 1),
    ('print(f"  {a:3} {t}")', 'print(f"  {a:4} {t}")', 1),
    ('jsonl(f"{R}/pulse/c3-s{seed}-rows.jsonl"', 'jsonl(f"{R}/pulse/{PF}-s{seed}-rows.jsonl"', 1),
    ('for a in ("S", "F", "50", "L", "Lo", "L3"):', 'for a in ("S", "F", "50", "L", "Lo", "L3") + (() if ARM == "L3" else (ARM,)):', 1),
    ('print("\\ndevice seconds of each timed L3 clip', 'print(f"\\ndevice seconds of each timed {ARM} clip', 1),
    ('t = timing("L3", 3, seed)', 't = timing(ARM, 3, seed)', 1),
    ('        c3 = best["clean"]\n        print(f"  gap: L3 without stalls',
     '        c3 = best["clean"]\n        t3 = [t for t in (timing("L3", 3, s) for s in SEEDS) if t] if ARM != "L3" else []\n        if t3:\n            b3 = min(t3, key=lambda t: t["stall"])\n            print(f"  against L3 (least-stalled clip {b3[\'clean\']:.2f} s, steady forward {b3[\'med\']:.3f} s, job of 15:1x PST): whole clip {c3 - b3[\'clean\']:+.2f} s,"\n                  f" forward {best[\'med\'] - b3[\'med\']:+.3f} s x 3 = {3 * (best[\'med\'] - b3[\'med\']):+.2f} s; S in the coordinator\'s order: 9.75 s ({c3 - 9.75:+.2f} s)")\n        print(f"  gap: {ARM} without stalls', 1),
])
print("ok")
