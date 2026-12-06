#!/bin/bash
# Task 1402: stage what the two device jobs read, on CPU, before any job (no merge and no conversion in a job).
#   tree copy of ltx-rt 4357e651603e, the served Mystic cache (task 1400's copy), the cache of the full-file folder
#   v1nm025 with its LightX2V 1.0 leaf (task 1386's, read by blx04 job 175), compiled kernels of both, the two start
#   pictures and the two prompts. Reflink copies; nothing outside /home/smarton/fasth3/data/t1402 is written.
set -eu
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse ${1:-4357e651603ed59f4ca6ff6b0b06889b5209ca1d})
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1402; T=$R/tree-${SHA:0:12}
PY=$G/python_env/bin/python
LX=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
mkdir -p $R/tmp $R/out $R/jit $R/frames
[ -d $T ] || { rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T; }
[ "$(cat $T/COMMIT)" = "$SHA" ]
[ -d $R/dit_cache ] || { rm -rf $R/dit_cache.new; cp -a --reflink=auto $D/t1400/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache; }
[ -d $R/dit_cache-v1nm025 ] || { N=$R/dit_cache-v1nm025.new; rm -rf $N; mkdir -p $N/minimax-h3
  for d in $D/t1386/dit_cache-v1nm025/minimax-h3/*; do
    case $(basename $d) in transformer_*) [ "$(basename $d)" = $LX ] || continue ;; esac
    cp -a --reflink=auto $d $N/minimax-h3/
  done
  find $N -name '*.lock' -delete; mv $N $R/dit_cache-v1nm025; }
[ -s $R/dit_cache-v1nm025/minimax-h3/$LX/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ]
[ "$(ls $R/dit_cache-v1nm025/minimax-h3/$LX/TP4_0_SP8_1_mesh4x8_bf16 | wc -l)" = \
  "$(ls $D/t1386/dit_cache-v1nm025/minimax-h3/$LX/TP4_0_SP8_1_mesh4x8_bf16 | wc -l)" ]
[ -e $R/jit/.from-t1400-t1386 ] || { cp -a -n --reflink=auto $D/t1400/jit/. $R/jit/
  cp -a -n --reflink=auto $D/t1386/jit/. $R/jit/; touch $R/jit/.from-t1400-t1386; }
for p in "ex6 $D/t1351/frames/ex6-first.png 83e59e3561a1dcbfc236971ddc581728006682d990ebfd05063bca8e21bb695f" \
         "ex1 $D/t1386/frames/ex1-first.png 6b25d566dfb606bb57253282015c1f5a2a4c0d4e61b4b1269b323d0f143eaa74"; do
  set -- $p
  [ -e $R/frames/$1-first.png ] || cp --reflink=auto $2 $R/frames/$1-first.png
  cmp $2 $R/frames/$1-first.png
  [ "$(sha256sum < $R/frames/$1-first.png | cut -d' ' -f1)" = "$3" ] || { echo "T1402_INPUT picture $1 is not the rule's"; exit 2; }
done
$PY -I - $D $R <<'PYEOF'
import hashlib, json, sys
from pathlib import Path

D, R = Path(sys.argv[1]), Path(sys.argv[2])
want = {"ex6": (D / "t1351/casesf.json", "1be8335db9aa182812d2d071a59ce2116c12f182e017392fa06507c8f3ecbce5"),
        "ex1": (D / "t1385/cases.json", "7a25fef858eaf8e67f9085dc8a64e916bb953b6fb1ff6f26e23b97ab0596e46e")}
cases = {}
for case, (src, sha) in want.items():
    text = json.loads(src.read_text())[case]["video_prompt"]
    assert hashlib.sha256(text.encode()).hexdigest() == sha, f"T1402_INPUT the prompt of {case} is not the rule's"
    cases[case] = {"video_prompt": text, "chars": len(text), "sha256": sha}
out = R / "cases.json"
new = json.dumps(cases, indent=1, sort_keys=True) + "\n"
assert not out.exists() or out.read_text() == new, "T1402_INPUT cases.json differs from the staged prompts"
out.write_text(new)
print("T1402_PREP prompts", {k: v["chars"] for k, v in cases.items()})
PYEOF
for c in $R/dit_cache $R/dit_cache-v1nm025; do
  BROKEN=$(find $c -maxdepth 4 -xtype l | head -3)
  [ -z "$BROKEN" ] || { echo "T1402_INPUT broken link in the cache: $BROKEN"; exit 2; }
done
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "T1402_PREP ok tree $T ($(cat $T/COMMIT)) caches $R/dit_cache $R/dit_cache-v1nm025 kernels $(ls $K 2>/dev/null | wc -l)"
