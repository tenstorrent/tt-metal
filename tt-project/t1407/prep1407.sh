#!/bin/bash
# Task 1407: stage what the device jobs read, on CPU, before any job (no merge and no conversion in a job).
#   tree copy of ltx-rt f0920c13c067, the served Mystic cache and compiled kernels (task 1402's copies), the hedgehog
#   start picture (case ex4) and the two prompts (ex4 of task 1386's cases, the chat's alley text).
#   Reflink copies; nothing outside /home/smarton/fasth3/data/t1407 is written.
set -eu
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse ${1:-f0920c13c0670a170ab52df4b971500092d69205})
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1407; T=$R/tree-${SHA:0:12}
PY=$G/python_env/bin/python
mkdir -p $R/tmp $R/out $R/jit $R/frames
[ -d $T ] || { rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T; }
[ "$(cat $T/COMMIT)" = "$SHA" ]
[ -d $R/dit_cache ] || { rm -rf $R/dit_cache.new; cp -a --reflink=auto $D/t1402/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache; }
[ -e $R/jit/.from-t1402 ] || { cp -a -n --reflink=auto $D/t1402/jit/. $R/jit/; touch $R/jit/.from-t1402; }
for p in "ex4 $D/t1386/frames/ex4-first.png fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9"; do
  set -- $p
  [ -e $R/frames/$1-first.png ] || cp --reflink=auto $2 $R/frames/$1-first.png
  cmp $2 $R/frames/$1-first.png
  [ "$(sha256sum < $R/frames/$1-first.png | cut -d' ' -f1)" = "$3" ] || { echo "T1407_INPUT picture $1 is not the rule's"; exit 2; }
done
$PY -I - $D $R <<'PYEOF'
import hashlib, json, sys
from pathlib import Path

D, R = Path(sys.argv[1]), Path(sys.argv[2])
ex4 = json.loads((D / "t1386/cases.json").read_text())["ex4"]["video_prompt"]
alley = Path("/home/smarton/chat-run/hf/alley.txt").read_text()
want = {"ex4": (ex4, "f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085"),
        "alley": (alley, "e337ddf16f0e483b6d95dda599177de8e1da4488056eec2e111c193a34afd6e7")}
cases = {}
for case, (text, sha) in want.items():
    assert hashlib.sha256(text.encode()).hexdigest() == sha, f"T1407_INPUT the prompt of {case} is not the rule's"
    cases[case] = {"video_prompt": text, "chars": len(text), "sha256": sha}
out = R / "cases.json"
new = json.dumps(cases, indent=1, sort_keys=True) + "\n"
assert not out.exists() or out.read_text() == new, "T1407_INPUT cases.json differs from the staged prompts"
out.write_text(new)
print("T1407_PREP prompts", {k: v["chars"] for k, v in cases.items()})
PYEOF
BROKEN=$(find $R/dit_cache -maxdepth 4 -xtype l | head -3)
[ -z "$BROKEN" ] || { echo "T1407_INPUT broken link in the cache: $BROKEN"; exit 2; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "T1407_PREP ok tree $T ($(cat $T/COMMIT)) cache $R/dit_cache kernels $(ls $K 2>/dev/null | wc -l)"
