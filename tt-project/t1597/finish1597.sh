#!/bin/bash
# FastH3 task 1597: the step after the wait on the tip chain (on_pass_cmd of run 6172's hand-off), model-free.
#   finish1597.sh [rc file]   runs tipdone1597.sh (TIP.txt, READY put again, its commit and note). On TIP_EQUAL with READY
#                             put again and no tracked t1597 file uncommitted it fills @TIP@ in $D/final.json (written by
#                             $D/handoff.py) and writes that done hand-off into $TTP_RESULT: exit 0. Anything else: it
#                             prints the verdict and the chain log's tail and exits 3, so a run wakes and judges it.
#                             Safe to run twice (the note of tipdone1597.sh is then sent twice).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1597
RC=${1:-$P/state/runs/6172/chain1597t.rc}
out=$($P/t1597/tipdone1597.sh $RC 2>&1); rc=$?; v=$(printf '%s\n' "$out" | tail -n 1 | cut -c1-300)
wake() { echo "finish1597: $1"; echo "verdict: $v"; tail -n 20 ${RC%.rc}.log 2> /dev/null | cut -c1-240; exit 3; }
[ $rc = 0 ] || wake "tipdone1597.sh rc=$rc"
case "$v" in *"not put again"*) wake "READY was not put again";; TIP_EQUAL*) ;; *) wake "the tip check did not end as TIP_EQUAL";; esac
n=$(cd $P/.. && tt-project/harness/bin/tp-commit --check 2> /dev/null | grep -c t1597)
[ "$n" = 0 ] || wake "$n tracked t1597 file(s) not committed"
[ -n "${TTP_RESULT:-}" ] && [ -s $D/final.json ] && [ -s $D/TIP.txt ] || wake "no TTP_RESULT, final.json or TIP.txt"
python3 - $D/final.json $D/TIP.txt "$TTP_RESULT" <<'EOF' || wake "the done hand-off could not be written"
import json, os, sys
tmpl, tip, out = sys.argv[1:4]
d = json.load(open(tmpl))
t = " ".join(" ".join(open(tip).read().split("\n")[:2]).split()).replace("BYTES_EQUAL", "bytes equal")
def fill(x):
    if isinstance(x, str): return x.replace("@TIP@", t)
    if isinstance(x, list): return [fill(i) for i in x]
    if isinstance(x, dict): return {k: fill(i) for k, i in x.items()}
    return x
d = fill(d)
assert "@TIP@" not in json.dumps(d) and d["status"] == "done"
json.dump(d, open(out + ".new", "w"), indent=1); os.replace(out + ".new", out)
EOF
echo "finish1597: done hand-off written ($v)"; exit 0
