#!/usr/bin/env bash
# sweep77.sh <tag> <side> <chunk>: the 77 off!=0 row_runs production ids in chunks -> results/sweep_<tag>_<side>.json
# Variant env (G6_SHIFT_MODE, G6_MERGE_GAP, ...) and BENCH_OP_MODULE pass through.
set -u
ROOT=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
D=$ROOT/generated/meta/g6_slice/bench/p1
OUT=$ROOT/ttnn/ttnn/operations/g6_slice/perf_experiments/shift_runs/results
tag=$1; side=$2; n=${3:-20}
IDS="1390 1738 1739 1740 1741 1742 1743 1744 1175 1176 1177 1178 1179 1180 1181 1182 1183 1184 1185 1186 1187 1188 1189 191 193 194 195 196 197 198 199 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 225 226 227 228 229 230 231 233 234 235 1459 1439 1540 1879 1946 1512 1568 1897 815 1855 1392 1746 1618 735 1191 966 587"
echo $IDS | tr ' ' '\n' > /tmp/sr77_${tag}_${side}
split -l $n -d /tmp/sr77_${tag}_${side} /tmp/sr77c_${tag}_${side}_
for c in /tmp/sr77c_${tag}_${side}_*; do
  k=$(basename $c | sed "s/.*_//")
  $D/sweep.sh shift_runs_${tag}_$k $side $(paste -sd, $c) | tail -1
done
python3 - $tag $side $D $OUT <<'PY'
import json, glob, sys
tag, side, D, OUT = sys.argv[1:5]
out = {}
for p in sorted(glob.glob(f"{D}/sweep_shift_runs_{tag}_[0-9][0-9]_{side}.json")):
    out.update(json.load(open(p)))
json.dump(out, open(f"{OUT}/sweep_{tag}_{side}.json", "w"), indent=0)
bad = [k for k, v in out.items() if not v["ok"] or v["median"] is None]
print(side, tag, "cases", len(out), "bad", bad)
PY
rm -f /tmp/sr77c_${tag}_${side}_* /tmp/sr77_${tag}_${side}
