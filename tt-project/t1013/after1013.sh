#!/bin/bash
# t1013: the device run of the default path on the landing head, started without a model run once the 20-seed chain and
# the scoring loop ended clean, for the cells that pass the numbers part of the rule (mean VBench imaging delta over a
# cell's pairs above -0.010; the look at the worst three pairs still decides, in the wake):
#   image and text pass: part hb on the head with both cells; image alone: part hi on the image-only head;
#   text alone or none: nothing (the wake makes that head).
# Each part is one chain of 600 s broker jobs (chain1013e.sh): arm `default` sets no switch, `off` MINIMAX_H3_STEP_CACHE=0.
#   after1013.sh <chain rc file> <scoring rc file> <image-only head> <both-cells head>
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1013; R=/home/smarton/fasth3/data/t1013
RC1=${1:?chain rc}; RC2=${2:?scoring rc}; HI=${3:?image-only head}; HB=${4:?both-cells head}
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" | tee -a $D/after1013.log; }
while :; do rc=0; $P/harness/bin/ttp detach --check $RC1 $RC2 > /dev/null 2>&1 || rc=$?; [ $rc = 1 ] || break; sleep 120; done
[ $rc = 0 ] || { say "chain or scoring did not end clean (check rc $rc): no head run"; exit 0; }
mkdir -p $R/after
$P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/report1013.py --out $R/after --no-media \
  > $R/after/report.log 2>&1 || { say "report1013.py failed ($R/after/report.log): no head run"; exit 3; }
pick=$(python3 - $R/after/numbers.json <<'PY'
import json, sys
n = json.load(open(sys.argv[1]))
def passes(cell):
    s = n.get(cell) or {}
    return s.get("pairs", 0) >= 18 and s["imaging"]["mean_delta"] > -0.010
image, text = passes("imageA") and passes("imageB"), passes("text")
print("hb" if image and text else "hi" if image else "ht" if text else "none")
PY
) || { say "numbers.json not readable: no head run"; exit 3; }
say "mean imaging deltas: $(python3 -c "import json; n = json.load(open('$R/after/numbers.json')); print({c: round(s['imaging']['mean_delta'], 4) for c, s in n.items()})") -> $pick"
case $pick in
  hb) bash $D/chain1013e.sh $HB 243 hb; rc=$? ;;
  hi) bash $D/chain1013e.sh $HI 243 hi; rc=$? ;;
  *) say "no head run ($pick)"; exit 0 ;;
esac
say "head run $pick ended rc $rc ($R/e2e/$pick)"; exit $rc
