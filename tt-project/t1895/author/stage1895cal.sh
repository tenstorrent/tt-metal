#!/bin/bash
# stage1895cal.sh [proof]: on the project host, gives the author rows' rig (calib1895c.sh, final1895c.sh) its new home on
# yyz2-c21u08 (lane fasth3-c21u08) after the first rows box was lost (message id 6290, 2026-12-15). Idempotent, never
# writes over a file that is there:
#   1. the two pinned tools (acc1895author.py, acc1895v2.py) and the six frozen pair records (rows-v2) to $K, sha256 equal;
#   2. ex4-s45, the one case calibrated on the lost box: R copied in the box from its render folder to $K/author/ex4-s45/R
#      (R.sha256 checked, 243 frames), and the frozen calibration records from the project host beside it (SHA256 checked);
#   3. proof: one calibration run of ex4-s45 against the dense clip made again on this lane (only when remake/ex4.check
#      says all four clips equal the frozen ones), its rows (all but the `path` leaves, which name the lane folder) and bound fields compared with the frozen calib1.json:
#      rows/proof-c21u08/PROOF.txt ends with `PROOF1895C equal` or `PROOF1895C DIFFERS`.
# Host CPUs only, nice 19, 4 threads, under the box's cpu lock (waited for at most 280 s); no chip access, no token.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1895; D=/home/smarton/fasth3/data/t1895-author
A=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance; T=/mnt/raid/smarton/fasth3-t1895
KB=/mnt/raid/smarton/fasth3-c21u08; K=$KB/t1895; B=yyz2-c21u08; C=ex4-s45
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"; TTP=$R/tt-project/harness/bin/ttp
CASES="ex4-s45 ex4-s46 ex2-s45 ex2-s46 ex5-s45 ex5-s46"
say() { echo "[stage1895cal $(TZ=America/Los_Angeles date '+%H:%M:%S PST')] $*"; }
cpu() { timeout 280 $TTP lock --cpu $B -- "$@" || { say "no cpu lock on $B within 280 s: run without it, at nice 19"; "$@"; }; }

# 1. tools and pair records
W=$(mktemp -d); trap 'rm -rf $W' EXIT
mkdir -p $W/rows-v2; cp $X/acc1895author.py $X/acc1895v2.py $W/; for c in $CASES; do cp $A/rows-v2/$c.json $W/rows-v2/ || exit 6; done
[ "$(sha256sum < $W/acc1895author.py | cut -d' ' -f1)" = bd95271404477394c30982e3c2c4214f96e708b070a0c1dbdb67cda4a48d42f8 ] || { say "acc1895author.py is not the pinned tool"; exit 6; }
[ "$(sha256sum < $W/acc1895v2.py | cut -d' ' -f1)" = 7388edfc5ce68aae8021fd94de2f54aa15854255bce512ff9ac71580c6e68be8 ] || { say "acc1895v2.py is not the pinned tool"; exit 6; }
(cd $W && sha256sum acc1895author.py acc1895v2.py rows-v2/*.json > LIST)
tar -C $W -cf - acc1895author.py acc1895v2.py rows-v2 LIST | $SSH $B "mkdir -p $K/.cal && tar -C $K/.cal -xf - && cd $K/.cal && mkdir -p $K/rows-v2 &&
  for f in acc1895author.py acc1895v2.py rows-v2/*.json; do [ -e $K/\$f ] || cp -n \$f $K/\$f; done && cd $K && sha256sum -c --quiet .cal/LIST && rm -rf $K/.cal" ||
  { say "the tools or pair records on $B do not match"; exit 6; }
say "tools and the six pair records are on $B:$K, sha256 equal ($(sha256sum < $W/LIST | cut -c1-16))"

# 2. ex4-s45: R and the frozen calibration records
(cd $D/rows/$C && sha256sum -c --quiet SHA256) || { say "the frozen calibration records of $C here do not match their SHA256"; exit 6; }
cpu $SSH $B "set -e; S=$T/ref-$C; Q=$K/author/$C; mkdir -p \$Q/R; [ -s \$S/R.sha256 ]
  [ -e \$Q/R/COPIED ] || { nice -n 19 ionice -c3 tar -C \$S -cf - R.sha256 record.json authors-export.mp4 frames | tar -C \$Q/R -xf -; cd \$Q/R; nice -n 19 ionice -c3 sha256sum -c --quiet R.sha256; [ \"\$(ls frames/*.png | wc -l)\" = 243 ]; touch COPIED; }" < /dev/null ||
  { say "R of $C could not be copied in $B"; exit 6; }
tar -C $D/rows/$C -cf - calib1.json calib2.json calib3.json calib1.txt calib2.txt calib3.txt eps.json eps.txt SHA256 | $SSH $B "mkdir -p $K/author/$C/.in && cd $K/author/$C && tar -C .in -xf - &&
  for f in .in/*; do [ -e \${f#.in/} ] || cp -n \$f .; done && rm -rf .in && sha256sum -c --quiet SHA256" || { say "the frozen calibration records of $C on $B do not match"; exit 6; }
say "$C: R (243 frames, R.sha256 checked) and the frozen calibration records are on $B:$K/author/$C"

# 3. the proof
[ "${1:-}" = proof ] || exit 0
grep -q "^CHECK1895C ex4: all four clips equal" $A/remake/ex4.check 2>/dev/null || { say "no proof: remake/ex4.check does not say all four clips equal"; exit 5; }
P=$D/rows/proof-c21u08; mkdir -p $P; O=$K/out/t1895ex4-served; d=t1895ex4-served-ex4s-n243-f6-e-s45-d5; Q=$K/author/proof-$C
cpu $SSH $B "set -e; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4; mkdir -p $Q; cd $Q
  [ -e calib.json ] || nice -n 19 $KB/venv/bin/python -I $K/acc1895author.py calib $C $O/frames/$d.yuv $O/$d.mp4 $K/author/$C/R/frames $K/author/$C/R/authors-export.mp4 $Q/calib.json $K/rows-v2/$C.json > calib.txt 2>&1 || { tail -n 3 calib.txt; exit 6; }
  [ -s calib.json ]" < /dev/null > $P/run.txt 2>&1 || { say "the proof run failed: $(tail -n 3 $P/run.txt | tr '\n' ' ' | cut -c1-400)"; exit 6; }
$SSH $B "cat $Q/calib.json" < /dev/null > $P/.calib.json && [ -s $P/.calib.json ] && mv $P/.calib.json $P/calib.json || { say "the proof record could not be read from $B"; exit 6; }
python3 -I - $P/calib.json $D/rows/$C/calib1.json > $P/PROOF.txt <<'EOF'
import json, sys
n, f = (json.load(open(p)) for p in sys.argv[1:3])
keys = ("case", "mode", "tool_sha256", "acc1895v2_sha256", "decoder", "dependencies", "frames", "size", "rows")
def strip(x):  # the four `path` leaves name the lane folder: not a measured value
    if isinstance(x, dict): return {k: strip(v) for k, v in x.items() if k != "path"}
    return [strip(v) for v in x] if isinstance(x, list) else x
bad = [k for k in keys if strip(n.get(k)) != strip(f.get(k))]
print("proof of the rows rig on yyz2-c21u08: one calibration run of ex4-s45 (dense clip made again there, R copied there) against the frozen calib1.json")
for k in keys:
    print(f"  {k}: {'equal' if k not in bad else 'DIFFERS'}" + (" (every value; the path leaves, which name the lane folder, left out)" if k == "rows" else ""))
print("PROOF1895C equal" if not bad else "PROOF1895C DIFFERS: " + " ".join(bad))
EOF
tail -n 1 $P/PROOF.txt
grep -q '^PROOF1895C equal$' $P/PROOF.txt
