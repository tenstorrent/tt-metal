#!/bin/bash
# Task 2069, the mechanical rest of step 4: check the key-unset proof of the batch job on the fixed tree, the reviewed
# land head and the ltx-rt tip, then start the push. Pushes nothing unless every check holds.
#   bash tt-project/t2069/push.sh <run dir that holds ponytail.json for the land head>
set -u
Q=/home/smarton/fasth3/data/t2069
LAND=$Q/land
HEAD_WANT=188786f21201704edc73c55e1ca0b83191eecf9f  # c10a46571ead (reviewed, models = the proved tree) rebased onto 294cf432c9e8
BASE_WANT=294cf432c9e8
TREE_WANT=f57b88dd8e49
RUN=${1:?the run dir with ponytail.json}
no() { echo "push2069: $*: nothing pushed"; exit 3; }
[ "$(cut -c1-12 $Q/tree-$TREE_WANT/TREE_COMMIT)" = $TREE_WANT ] || no "staged tree is not $TREE_WANT"
pid() { git -C $Q/land show $1 | git patch-id --stable | cut -d" " -f1; }
[ "$(pid HEAD)" = "$(pid c10a46571ead)" ] || no "the land head is not the patch of c10a46571ead (its models equal tree $TREE_WANT)"
python3 - $Q/out/batch1 $TREE_WANT <<'PY' || no "the key-unset proof of the batch job does not hold"
import json, sys
from pathlib import Path

out, tree = Path(sys.argv[1]), sys.argv[2]
want = "3531904d5342147f01480f0e9645190002cecb8957edfaeaedf2c6264303eed4"  # control frames, job 442
rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]
batch = {r["arm"]: r for r in rows if r.get("row") == "batch"}
ok = set(batch) >= {"control", "full"} and batch["control"]["first_request_frames_sha256"] == want
setup = (out / "setup.jsonl").read_text()
ok = ok and tree in setup
for arm, r in sorted(batch.items()):
    print("push2069:", arm, "first request frames", r["first_request_frames_sha256"][:16],
          "same as the single clip:", r["first_request_same_frames_as_single_clip"])
print("push2069: key-unset clip on tree", tree, "has the control's frames:", ok)
sys.exit(0 if ok else 1)
PY
[ "$(git -C $LAND rev-parse HEAD)" = $HEAD_WANT ] || no "land head is not $HEAD_WANT"
git -C $LAND fetch -q origin ltx-rt || no "fetch failed"
[ "$(git -C $LAND rev-parse --short=12 origin/ltx-rt)" = $BASE_WANT ] || no "ltx-rt moved from $BASE_WANT (rebase, re-review)"
python3 -c "
import json, sys
d = json.load(open('$RUN/ponytail.json'))
sys.exit(0 if d.get('verdict') == 'pass' and d.get('head') == '$HEAD_WANT' else 1)" || no "no review pass for $HEAD_WANT in $RUN"
cd $LAND && ttp push --detach
