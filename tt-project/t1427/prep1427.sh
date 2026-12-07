#!/bin/bash
# prep1427.sh: stage task #1427's data folder (CPU only, reflink copies; run through harness/bin/fasth3-cpu).
# The tree copy of the ltx-rt tip 74d30a3909cd, task 1380's weights cache (the v1t leaf serving's load uses),
# task 1422's kernel cache (compiled on the same tree and build) and cases.json: hh = the hedgehog ex4 prompt of
# task 1422's cases.json, mo = the tracking-shot prompt (track3) of task 1022's cases.json, both byte for byte.
# Safe to run again: it skips what is there.
set -eo pipefail
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse 74d30a3909cd)
G=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data; R=$D/t1427; T=$R/tree-${SHA:0:12}
mkdir -p $R/tmp $R/out $R/jit
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
if [ ! -d $R/dit_cache ]; then
  rm -rf $R/dit_cache.new; cp -a --reflink=auto $D/t1380/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete; mv $R/dit_cache.new $R/dit_cache
fi
[ -e $R/jit/.from-t1422 ] || { cp -a -n --reflink=auto $D/t1422/jit/. $R/jit/ 2>/dev/null || true; rm -f $R/jit/.from-t1380; touch $R/jit/.from-t1422; }
if [ ! -e $R/cases.json ]; then
  python3 -I - $D/t1422/cases.json $G/tt-project/t1022/cases.json $R/cases.json.new <<'PY'
import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
def find(node, want):
    # the entry of the case named `want`: a dict keyed by case, or a list of entries with an "ex" field
    if isinstance(node, dict):
        if want in node and isinstance(node[want], dict):
            return node[want]
        if node.get("ex") == want:
            return node
        node = list(node.values())
    if isinstance(node, list):
        for x in node:
            r = find(x, want) if isinstance(x, (dict, list)) else None
            if r:
                return r
    return None
hh = find(a, "ex4"); mo = find(b, "track3")
def text(e):
    return e.get("video_prompt") or e["prompt"]
out = {"hh": {"video_prompt": text(hh), "from": "task 1422 cases.json ex4"},
       "mo": {"video_prompt": text(mo), "from": "task 1022 cases.json track3"}}
assert out["hh"]["video_prompt"].startswith("A bright, high-quality 3D animated commercial shot"), out["hh"]["video_prompt"][:60]
assert out["mo"]["video_prompt"].startswith("A smooth sideways tracking shot"), out["mo"]["video_prompt"][:60]
json.dump(out, open(sys.argv[3], "w"), indent=1)
PY
  mv $R/cases.json.new $R/cases.json
fi
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
K=$R/jit/tt-metal-cache13535927564808533182/kernels
echo "prep1427 ok: tree $(cat $T/COMMIT), kernel names $(ls $K | wc -l), ring_joint_sdpa variants $(ls $K/ring_joint_sdpa | wc -l), leaves $(ls $R/dit_cache/minimax-h3 | wc -l), prompts $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: len(v['video_prompt']) for k, v in d.items()})" $R/cases.json)"
