#!/bin/bash
# t1408: removes harness/checks/h3-host-tests.sh.bak-1408, the old script kept as the quick undo, once a landing
# on ltx-rt has passed h3-host-tests.sh as it is now. The undo is then a revert in the harness repo.
# `probe`: exit 0 and that push's name once such a push is on record, 1 before.
# `run`: removes the copy, commits that in the harness repo and writes the hand-off (result.json beside this
# script) to $TTP_RESULT. Safe to run twice: a copy already gone is only reported.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$(cd "$(dirname "$0")" && pwd); H=$P/harness
BAK=checks/h3-host-tests.sh.bak-1408
FIX=6bb0d259   # the harness commit that gave h3-host-tests.sh its present form
since=$(git -C $H log -1 --format=%ct $FIX) || exit 2
# A landing that started after $FIX, ran a test only h3-host-tests.sh runs, and was pushed (so every check passed).
push=$(python3 - $P/state/pushes "$since" <<'EOF'
import glob, json, os, sys
for path in sorted(glob.glob(sys.argv[1] + "/*.json"), key=os.path.getmtime, reverse=True):
    if os.path.getmtime(path) < float(sys.argv[2]):
        break
    try:
        d = json.load(open(path))
        ran = "test_decode_order_minimax_h3.py::" in open(d["log"], errors="replace").read()
    except (OSError, ValueError, KeyError):
        continue
    if d.get("status") == "pushed" and d.get("target") == "origin/ltx-rt" and d.get("started", 0) > float(sys.argv[2]) and ran:
        print(d["id"])
        break
EOF
) || exit 2
if [ -z "$push" ]; then echo "[t1408] no landing on ltx-rt has run h3-host-tests.sh since harness commit $FIX"; exit 1; fi
echo "[t1408] landing $push passed h3-host-tests.sh"
case ${1:-} in
probe) exit 0 ;;
run)
    out=${TTP_RESULT:?}; [ -r $D/result.json ] || { echo "[t1408] no $D/result.json"; exit 3; }
    if git -C $H cat-file -e HEAD:$BAK 2>/dev/null; then
        git -C $H rm -q --ignore-unmatch $BAK && git -C $H commit -q -m "checks: drop h3-host-tests.sh.bak-1408

The landing $push passed h3-host-tests.sh as it is since $FIX, so the kept copy of the old script goes.
Undo of the thread setting: git revert $FIX 1de3994e." -- $BAK || { echo "[t1408] removing $BAK failed"; exit 3; }
    fi
    commit=$(git -C $H log -1 --format=%h -- $BAK)
    sed -e "s/@PUSH@/$push/g" -e "s/@COMMIT@/$commit/g" $D/result.json > "$out.tmp" && mv "$out.tmp" "$out" || exit 3
    echo "[t1408] $BAK removed in harness commit $commit; hand-off written to $out" ;;
*) echo "usage: $0 probe|run"; exit 2 ;;
esac
