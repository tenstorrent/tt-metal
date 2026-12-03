#!/bin/bash
# after1187.sh measure|score <chain name>...: once each named chain of task #1187 has ended (its .done file), the
# host-CPU measures RULE.txt names, on what was rendered. Reads clips; renders nothing; no device.
#   measure  measure1187.py for seeds 44 and 42: the numbers, TABLE-s<seed>.txt, stills, temporal crops, pairs
#   score    the first pass beside the rule: VBench's three quick dimensions on every clip of this task
#            (fasth3-score on blx04's 4 places only: this task does not use exabox) and the background-stability
#            score of each arm against arm d of its seed, and of arm d against tt-metal main's clip on seed 44
#            (tt-project/t990/bgstab.py)
# Safe to rerun: sheets, tables and pairs are rewritten or kept, scored clips and pairs are skipped.
set -o pipefail
STAGE=$1; shift
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t1187
R=/home/smarton/fasth3/data/t1187; O=/home/smarton/fasth3/private/sulphur3/full-default
PY=$G/python_env/bin/python
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
for n in "$@"; do
  while [ ! -e $D/$n.done ]; do sleep 30; done
  echo "AFTER1187 chain $n ended rc $(cat $D/$n.done) $(now)"
done
mkdir -p $R/tmp $R/vb $R/bg $O/bg
cd $R/tmp || exit 3
FAIL=0
case $STAGE in
measure)
  for s in 44 42; do
    $P/harness/bin/fasth3-cpu $PY -I $D/measure1187.py $s numbers stills crops pairs || { echo "AFTER1187 measure seed $s failed"; FAIL=1; }
  done
  for o in o425 o426; do
    ttp obligation progress $o "task #1187: measures of the rendered arms by RULE.txt, $O/TABLE-s44.txt and TABLE-s42.txt, $(now)" || true
  done
  ;;
score)
  $PY -I - <<'PY' || FAIL=1
import json
from pathlib import Path

R, O = Path("/home/smarton/fasth3/data/t1187"), Path("/home/smarton/fasth3/private/sulphur3/full-default")
MAIN = "/home/smarton/fasth3/private/sulphur3/clips/s3h-ex4s-10-f49-e-s44.mp4"
rows = [json.loads(x) for x in (O / "clips" / "index.jsonl").read_text().splitlines() if x.strip()]
clips = {}
for r in rows:
    if Path(r["clip"]).exists():
        clips[(int(r["seed"]), r["name"].split("-")[-2])] = r
dims = "subject_consistency,background_consistency,imaging_quality"
vb = [f"{r['clip']} t1187-{r['name']} {dims} {R}/vb/{r['name']}.log" for r in clips.values()]
bg = []
for (seed, arm), r in sorted(clips.items()):
    if arm != "d" and (seed, "d") in clips:
        bg.append(f"s{seed}-{arm}-against-d {clips[(seed, 'd')]['clip']} {r['clip']}")
if (44, "d") in clips:
    bg.append(f"s44-d-against-main {MAIN} {clips[(44, 'd')]['clip']}")
for name, lines in (("vb/list.txt", vb), ("bg/pairs.txt", bg)):
    tmp = R / (name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(R / name)
print(f"AFTER1187 lists: {len(vb)} clips to score, {len(bg)} background pairs")
PY
  $P/harness/bin/fasth3-score --local --list $R/vb/list.txt || { echo "AFTER1187 VBench list failed"; FAIL=1; }
  $P/harness/bin/fasth3-cpu $PY -I $P/t990/bgstab.py --pairs $R/bg/pairs.txt --out $R/bg/rows.jsonl --viz $O/bg || { echo "AFTER1187 bgstab failed"; FAIL=1; }
  /usr/bin/grep -h '^VB ' $R/vb/*.log 2>/dev/null
  ;;
*) echo "usage: after1187.sh measure|score <chain name>..."; exit 2 ;;
esac
echo "AFTER1187 $STAGE done fail=$FAIL $(now)"
exit $FAIL
