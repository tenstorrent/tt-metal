#!/bin/bash
# t1818: posts the FIRST note of an arm once its job is over and its rows are here. The chain (send1818.sh) was already
# running with a wrong figure for arm (a) in its own FIRST text (91.8 to 95.1; by the rule's measure arm (a)'s middles
# are 67.5, 83.2, 78.7: out/twolevel-lx/read/rows.md), so its notes are held back by the FIRST-<arm>.noted files and
# this posts them. Ends when both are posted or the chain is over.
# Use: first1818.sh <the chain's rc file>
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1818; TTP=$P/harness/bin/ttp
OUT=/home/smarton/fasth3/data/ref-cells-base/out/carry-lx; RC=${1:?rc file}
LUMA="luma lines are read on raw clips; the serving host corrects them for users"
armname() { [ "$1" = e ] && echo "the ref2v 8-step adapter at 8 forwards" || echo "the ref2v 4-step adapter at strength 0.7, 4 forwards"; }
mid() {
  python3 - "$OUT/$1/results.jsonl" <<'PY'
import json, sys
out = {}
try:
    for line in open(sys.argv[1]):
        r = json.loads(line)
        if r.get("kind") == "clip" and r.get("level"):
            lv = r["level"]
            out[int(r["seed"])] = f"s{r['seed']} {sum(lv[60:181]) / 121:.1f}"
except OSError:
    pass
print(", ".join(out[s] for s in sorted(out)))
PY
}
post() {
  m=$(mid $1); [ -n "$m" ] || m="no clip"
  $TTP note "FIRST lightx2v level-carry: arm $1 ($(armname $1)) middles $m against the picture's 128.5 (arm (a), same measure: s42 67.5, s43 83.2, s44 78.7); $LUMA" > /dev/null 2>&1
  echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') arm $1: $m" | tee $C/FIRST-$1.posted
}
END=$(($(date +%s) + 7200))
while [ "$(date +%s)" -lt $END ]; do
  for a in w e; do
    [ ! -e $C/FIRST-$a.posted ] || continue
    { [ -e $OUT/st-$a/done ] || [ -e $OUT/st-$a/failed ]; } && post $a
  done
  { [ -e $C/FIRST-w.posted ] && [ -e $C/FIRST-e.posted ]; } && exit 0
  [ ! -s $RC ] || break
  sleep 30 & wait $!
done
for a in w e; do [ -e $C/FIRST-$a.posted ] || { [ -n "$(mid $a)" ] && post $a; }; done
exit 0
