#!/bin/bash
# Task 1418: stage what the device jobs read, on CPU, before any job (no merge and no conversion in a job).
#   tree copy of ltx-rt f0920c13c067, the served Mystic cache and compiled kernels (task 1407's copies), the cache
#   leaf of Mystic 0.75 (v1tm; a reflink copy of serving's leaf, which is only read), the hedgehog start and last
#   pictures (ex4) and its prompt (task 1386's cases) for the start-picture job (case ex4) and the first+last job
#   (case ex4fl). Reflink copies; nothing outside /home/smarton/fasth3/data/t1418 is written.
set -eu
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse ${1:-f0920c13c0670a170ab52df4b971500092d69205})
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1418; T=$R/tree-${SHA:0:12}
PY=$G/python_env/bin/python
mkdir -p $R/tmp $R/out $R/jit $R/frames
[ -d $T ] || { rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T; }
[ "$(cat $T/COMMIT)" = "$SHA" ]
[ -d $R/dit_cache ] || { rm -rf $R/dit_cache.new; cp -a --reflink=auto $D/t1407/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache; }
V=comfy_pruned_v1tm_$(stat -Lc %s /home/sulphur/models/v1/v1tm.safetensors)_resident_adaln
[ -d $R/dit_cache/minimax-h3/$V ] || { rm -rf $R/dit_cache/minimax-h3/$V.new
  cp -a --reflink=always /home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/$V $R/dit_cache/minimax-h3/$V.new
  find $R/dit_cache/minimax-h3/$V.new -name '*.lock' -delete; mv $R/dit_cache/minimax-h3/$V.new $R/dit_cache/minimax-h3/$V; }
[ -s $R/dit_cache/minimax-h3/$V/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ]
[ -e $R/jit/.from-t1407 ] || { cp -a -n --reflink=auto $D/t1407/jit/. $R/jit/; touch $R/jit/.from-t1407; }
for p in "first fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9" "last b7ceefb82f790081cc00572c36b60cd274b034db8b5a6bef3ae2a62183aa927e"; do
  set -- $p
  [ -e $R/frames/ex4-$1.png ] || cp --reflink=auto $D/t1386/frames/ex4-$1.png $R/frames/ex4-$1.png
  cmp $D/t1386/frames/ex4-$1.png $R/frames/ex4-$1.png
  [ "$(sha256sum < $R/frames/ex4-$1.png | cut -d' ' -f1)" = "$2" ] || { echo "T1418_INPUT picture ex4-$1 is not the rule's"; exit 2; }
done
# control scenes (RULE-1418-ADDENDUM-CONTROL): the owl ex1 (task 1386's staged picture) and the orbit scene ex6 (task 1409's)
for p in "ex1 t1386 6b25d566dfb606bb57253282015c1f5a2a4c0d4e61b4b1269b323d0f143eaa74" "ex6 t1409 83e59e3561a1dcbfc236971ddc581728006682d990ebfd05063bca8e21bb695f"; do
  set -- $p
  [ -e $R/frames/$1-first.png ] || cp --reflink=auto $D/$2/frames/$1-first.png $R/frames/$1-first.png
  cmp $D/$2/frames/$1-first.png $R/frames/$1-first.png
  [ "$(sha256sum < $R/frames/$1-first.png | cut -d' ' -f1)" = "$3" ] || { echo "T1418_INPUT picture $1-first is not the rule's"; exit 2; }
done
$PY -I - $D $R <<'PYEOF'
import hashlib, json, sys
from pathlib import Path

D, R = Path(sys.argv[1]), Path(sys.argv[2])
ex4 = json.loads((D / "t1386/cases.json").read_text())["ex4"]["video_prompt"]
# the first+last request's prompt is the one in Chili's own record of that request (the relayer's pinned set, read
# only): the staged prompt with ", with only the faintest, slowest sideways drift to the right" after the first shot
fl = json.loads(Path("/home/smarton/chat-run/cb/b5/chilil-s44.job.json").read_text())["config"]["prompt"]
want = {"ex4": (ex4, "f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085"),
        "ex4fl": (fl, "56e2aa09410d94e8ef8cff425b518a0d09258dd565e6ea287c85d0782a2f628e")}
cases = {}
for case, (text, sha) in want.items():
    assert hashlib.sha256(text.encode()).hexdigest() == sha, f"T1418_INPUT the prompt of {case} is not the rule's"
    cases[case] = {"video_prompt": text, "chars": len(text), "sha256": sha}
# prompt arms (RULE-1418-ADDENDUM-PROMPTARMS): the text alone differs; ex4nc is task 1117's clause cut, ex4st adds one
# still-camera sentence after the second sentence, ex4ncst has both, ex4fs is ex4's text on the first+last job
CLAUSE = " that highlights the lush potted green plants on the metal shelving in the softly blurred background"
SHOT = "The camera frames a steady, well-lit medium shot of a wooden display counter."
STILL = (" The camera is locked off on a tripod and stays completely still, so the framing and the whole background stay"
         " the same from the first frame to the last.")
assert ex4.count(CLAUSE) == 1 and ex4.count(SHOT) == 1
nc = ex4.replace(CLAUSE, "")
assert nc == json.loads((D / "t1117/cases.json").read_text())["ex4nc"]["video_prompt"]
assert hashlib.sha256(nc.encode()).hexdigest() == "9c05b2fabf1edc47cc799063a430afbe5514fb426caedb660917c32644005f67"
for case, text in (("ex4nc", nc), ("ex4st", ex4.replace(SHOT, SHOT + STILL)), ("ex4ncst", nc.replace(SHOT, SHOT + STILL)), ("ex4fs", ex4)):
    cases[case] = {"video_prompt": text, "chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()}
# locked-camera arms (RULE-1418-ADDENDUM-LOCKED): Chili's pinned text with its drift sentence replaced by the chat
# agent's locked-off sentences (its own file, read only); ex4lk on the first+last job, ex4lks the same text on the
# start-picture job, ex4lkn that text with the plant-shelving clause cut, on the start-picture job
DRIFT = ("The camera frames a steady, well-lit medium shot of a wooden display counter, with only the faintest, slowest"
         " sideways drift to the right.")
LOCK = ("The camera is locked off on a tripod and frames a steady, well-lit medium shot of a wooden display counter."
        " The camera does not move at all: no drift, no pan, no zoom.")
assert fl.count(DRIFT) == 1 and fl.count(CLAUSE) == 1
lk = fl.replace(DRIFT, LOCK)
assert lk == Path("/home/smarton/chat-run/cb/chstill/prompt-locked.txt").read_text(), "T1418_INPUT the locked text is not the chat agent's"
assert hashlib.sha256(lk.encode()).hexdigest() == "7162a78b172307a2c5df9614ad5ada65de2992e0769c731bc81127dca82ced49"
lkn = lk.replace(CLAUSE, "")
assert hashlib.sha256(lkn.encode()).hexdigest() == "b01311727757f75f7fd5f2d4cb97d9161ede0c6ab98953fa15720cb5f91753ee"
for case, text in (("ex4lk", lk), ("ex4lks", lk), ("ex4lkn", lkn)):
    cases[case] = {"video_prompt": text, "chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()}
# control scenes (RULE-1418-ADDENDUM-CONTROL): their own staged texts, unchanged
for case, src, sha in (("ex1", "t1117", "7a25fef858eaf8e67f9085dc8a64e916bb953b6fb1ff6f26e23b97ab0596e46e"),
                       ("ex6", "t1409", "1be8335db9aa182812d2d071a59ce2116c12f182e017392fa06507c8f3ecbce5")):
    text = json.loads((D / src / "cases.json").read_text())[case]["video_prompt"]
    assert hashlib.sha256(text.encode()).hexdigest() == sha, f"T1418_INPUT the prompt of {case} is not the rule's"
    cases[case] = {"video_prompt": text, "chars": len(text), "sha256": sha}
out = R / "cases.json"
new = json.dumps(cases, indent=1, sort_keys=True) + "\n"
# a staged case never changes; a later rule addendum may add cases
have = json.loads(out.read_text()) if out.exists() else {}
assert all(cases.get(k) == v for k, v in have.items()), "T1418_INPUT cases.json differs from the staged prompts"
tmp = out.with_suffix(".json.tmp")
tmp.write_text(new)
tmp.replace(out)
print("T1418_PREP prompts", {k: v["chars"] for k, v in cases.items()})
PYEOF
BROKEN=$(find $R/dit_cache -maxdepth 4 -xtype l | head -3)
[ -z "$BROKEN" ] || { echo "T1418_INPUT broken link in the cache: $BROKEN"; exit 2; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "T1418_PREP ok tree $T ($(cat $T/COMMIT)) cache $R/dit_cache kernels $(ls $K 2>/dev/null | wc -l)"
