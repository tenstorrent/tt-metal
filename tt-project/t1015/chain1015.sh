#!/bin/bash
# t1015: size, plan, coded plan check, apply, verify, size again, ledger entry. No deletes.
# Safe to run again: apply skips what linked.jsonl names; a finished run (out/summary.json) is not redone.
set -eo pipefail
cd /home/smarton/fasth3/tt-metal
T=tt-project/t1015; O=$T/out; C=tt-project/harness/bin/fasth3-cpu; D=/home/smarton/fasth3/data
mkdir -p $O
[ -s $O/summary.json ] && { echo "already finished"; exit 0; }
size() { echo "$(timeout 120 du -sxBG $D 2>/dev/null | cut -f1) $(timeout 120 du -sxBM $D 2>/dev/null | cut -f1) $(date '+%H:%M PST %m-%d')"; }
[ -s $O/before.txt ] || TZ=America/Los_Angeles size > $O/before.txt
echo "before: $(cat $O/before.txt)"
[ -s $O/dit/plan.done ] || { $C python3 $T/run1015.py plan dit_cache $O/dit; date > $O/dit/plan.done; }
[ -s $O/jit/plan.done ] || { T1010_MIN_SIZE=4096 $C python3 $T/run1015.py plan 'jit*' $O/jit; date > $O/jit/plan.done; }
python3 $T/run1015.py check $O/dit $O/jit > $O/check.json || { echo "plan refused: see $O/check.json"; head -c 1500 $O/check.json; exit 3; }
$C python3 $T/run1015.py apply $O/dit > $O/apply-dit.txt; cat $O/apply-dit.txt
$C python3 $T/run1015.py apply $O/jit > $O/apply-jit.txt; cat $O/apply-jit.txt
$C python3 $T/run1015.py verify $O/dit $O/jit > $O/verify.json
cat $O/verify.json
TZ=America/Los_Angeles size > $O/after.txt
echo "after: $(cat $O/after.txt)"
set +e; tt-project/harness/bin/fasth3-blx04-disk > $O/disk-check.txt 2>&1; echo $? > $O/disk-check.rc; set -e
python3 - $O <<'PY'
import json, sys
o = sys.argv[1]
b, a = open(o + "/before.txt").read().split(None, 2), open(o + "/after.txt").read().split(None, 2)
c, v = json.load(open(o + "/check.json")), json.load(open(o + "/verify.json"))
mg = lambda s: round(int(s.rstrip("M")) / 1024, 2)
json.dump({"before_check_G": b[0], "before_G": mg(b[1]), "before_at": b[2].strip(), "after_check_G": a[0], "after_G": mg(a[1]),
           "after_at": a[2].strip(), "freed_G": round(mg(b[1]) - mg(a[1]), 2), "apply": [open(o + "/apply-dit.txt").read().strip(), open(o + "/apply-jit.txt").read().strip()], "verify": v, "plan": c,
           "disk_check_rc": int(open(o + "/disk-check.rc").read())}, open(o + "/summary.tmp", "w"), indent=1)
PY
N=$(python3 -c "import json;print(json.load(open('$O/summary.tmp'))['verify']['linked_paths'])")
G=$(python3 -c "import json;s=json.load(open('$O/summary.tmp'));print(s['before_G'],'G ->',s['after_G'],'G')")
ttp machines change add blx04 "t1015: in /home/smarton/fasth3/data, $N byte-identical kernel-cache and converted-weight files in the folders of finished tasks (t974, t990, t1003 and what task 1010 covered) were replaced by hard links with t1010's dedupe.py (size and sha256 compared; nothing deleted; $G), to keep the folder under the 800 G submit limit" --undo "none: lossless hard links" --expires 2d > $O/change.txt 2>&1 || { cat $O/change.txt; exit 5; }
cat $O/change.txt
ttp machines change list blx04 > $O/changes.txt 2>&1 || true
grep -F 't1015:' $O/changes.txt | grep -oE '^#[0-9]+' | sort -u > $O/change.id || true
mv $O/summary.tmp $O/summary.json
