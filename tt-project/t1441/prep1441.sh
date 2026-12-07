#!/bin/bash
# Task 1441: stage what the device job reads, on CPU, before the job (a short copy of task 1418's prep1418.sh).
#   own tree copy of ltx-rt f0920c13c067 (git archive), a reflink copy of task 1418's compiled-kernel cache, and
#   cases.json with case ex1 (the text as written, task 1418's entry unchanged) and case ex1p (arm a of
#   control2/RULE.txt: the two placement sentences rewritten to the start picture, nothing else changed).
#   Task 1418's weights cache and pictures are read in place by run1441.sh. Nothing outside
#   /home/smarton/fasth3/data/t1441 is written.
set -eu
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse ${1:-f0920c13c0670a170ab52df4b971500092d69205})
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; S=$D/t1418; R=$D/t1441; T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/jit
[ -d $T ] || { rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T; }
[ "$(cat $T/COMMIT)" = "$SHA" ]
diff -rq $S/tree-${SHA:0:12} $T > /dev/null || { echo "T1441_INPUT the tree copy differs from task 1418's"; exit 2; }
[ -e $R/jit/.from-t1418 ] || { cp -a -n --reflink=auto $S/jit/. $R/jit/; touch $R/jit/.from-t1418; }
[ "$(sha256sum < $S/frames/ex1-first.png | cut -d' ' -f1)" = 6b25d566dfb606bb57253282015c1f5a2a4c0d4e61b4b1269b323d0f143eaa74 ] \
  || { echo "T1441_INPUT picture ex1-first is not task 1418's"; exit 2; }
python3 - $S/cases.json $R/cases.json <<'PY'
import hashlib, json, os, sys
src, dst = sys.argv[1:3]
ex1 = json.load(open(src))["ex1"]
t = ex1["video_prompt"]
assert hashlib.sha256(t.encode()).hexdigest() == ex1["sha256"] == "7a25fef858eaf8e67f9085dc8a64e916bb953b6fb1ff6f26e23b97ab0596e46e"
CHANGES = [
    ("In the foreground, standing on the grey pavement, is a cheerful 3D animated owl mascot",
     "In the middle distance, small in the frame, standing on the grey pavement right in front of the store's sliding "
     "glass entrance doors, is a cheerful 3D animated owl mascot"),
    ("Parked directly behind and slightly to the right of the owl is a white 5-door FreshMart delivery hatchback car",
     "Parked right beside the owl, to its right and just as small in the frame, directly in front of the entrance "
     "doors, is a white 5-door FreshMart delivery hatchback car"),
]
p = t
for old, new in CHANGES:
    assert p.count(old) == 1, old
    p = p.replace(old, new)
out = {"ex1": ex1,
       "ex1p": {"video_prompt": p, "chars": len(p), "sha256": hashlib.sha256(p.encode()).hexdigest(),
                "from": "ex1", "changes": [{"was": a, "now": b} for a, b in CHANGES]}}
s = json.dumps(out, indent=1, ensure_ascii=False) + "\n"
if os.path.exists(dst):
    assert open(dst).read() == s, "cases.json exists and differs: never rewritten"
else:
    open(dst + ".tmp", "w").write(s); os.replace(dst + ".tmp", dst)
print("T1441 cases", {k: (v["chars"], v["sha256"][:12]) for k, v in out.items()})
PY
echo "T1441 prep ok: tree ${SHA:0:12}, jit $(ls $R/jit | grep -c .) entries, cases $(sha256sum < $R/cases.json | cut -c1-12)"
