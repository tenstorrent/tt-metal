#!/bin/bash
# Task 1409: stage what the device jobs read, on CPU, before any job (no merge and no conversion in a job).
#   tree copy of the commit named (default: the ltx-rt tip 71afe9c2c8b1), the served Mystic cache and compiled kernels
#   (task 1407's copies), the start pictures (ex4 hedgehog, ex6 orbit) and the prompts (ex4, ex6, the chat's alley
#   text, this task's closer-face text).
#   Reflink copies; nothing outside /home/smarton/fasth3/data/t1409 is written.
set -eu
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse ${1:-71afe9c2c8b117ff101fdb7cd53a928335fcd8b8})
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1409; T=$R/tree-${SHA:0:12}
PY=$G/python_env/bin/python
mkdir -p $R/tmp $R/out $R/jit $R/frames
[ -d $T ] || { rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T; }
[ "$(cat $T/COMMIT)" = "$SHA" ]
[ -d $R/dit_cache ] || { rm -rf $R/dit_cache.new; cp -a --reflink=auto $D/t1407/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache; }
[ -e $R/jit/.from-t1407 ] || { cp -a -n --reflink=auto $D/t1407/jit/. $R/jit/; find $R/jit -name '*.lock' -delete; touch $R/jit/.from-t1407; }
for p in "ex4 $D/t1386/frames/ex4-first.png fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9" \
  "ex6 $D/t1402/frames/ex6-first.png 83e59e3561a1dcbfc236971ddc581728006682d990ebfd05063bca8e21bb695f"; do
  set -- $p
  [ -e $R/frames/$1-first.png ] || cp --reflink=auto $2 $R/frames/$1-first.png
  cmp $2 $R/frames/$1-first.png
  [ "$(sha256sum < $R/frames/$1-first.png | cut -d' ' -f1)" = "$3" ] || { echo "T1409_INPUT picture $1 is not the rule's"; exit 2; }
done
$PY -I - $D $R <<'PYEOF'
import hashlib, json, sys
from pathlib import Path

D, R = Path(sys.argv[1]), Path(sys.argv[2])
ex4 = json.loads((D / "t1386/cases.json").read_text())["ex4"]["video_prompt"]
alley = Path("/home/smarton/chat-run/hf/alley.txt").read_text()
ex6 = json.loads((D / "t1402/cases.json").read_text())["ex6"]["video_prompt"]
face = Path("/home/smarton/fasth3/private/mystic-h4x/face-prompt.txt").read_text()
want = {"ex4": (ex4, "f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085"),
        "alley": (alley, "e337ddf16f0e483b6d95dda599177de8e1da4488056eec2e111c193a34afd6e7"),
        "ex6": (ex6, "1be8335db9aa182812d2d071a59ce2116c12f182e017392fa06507c8f3ecbce5"),
        "face": (face, "3c905306fb9a4c64bedc474036ba0e670ea68d22c17b386c3cae9eab6a005d54")}
cases = {}
for case, (text, sha) in want.items():
    assert hashlib.sha256(text.encode()).hexdigest() == sha, f"T1409_INPUT the prompt of {case} is not the rule's"
    cases[case] = {"video_prompt": text, "chars": len(text), "sha256": sha}
out = R / "cases.json"
new = json.dumps(cases, indent=1, sort_keys=True) + "\n"
assert not out.exists() or out.read_text() == new, "T1409_INPUT cases.json differs from the staged prompts"
out.write_text(new)
print("T1409_PREP prompts", {k: v["chars"] for k, v in cases.items()})
PYEOF
BROKEN=$(find $R/dit_cache -maxdepth 4 -xtype l | head -3)
[ -z "$BROKEN" ] || { echo "T1409_INPUT broken link in the cache: $BROKEN"; exit 2; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "T1409_PREP ok tree $T ($(cat $T/COMMIT)) cache $R/dit_cache kernels $(ls $K 2>/dev/null | wc -l)"
