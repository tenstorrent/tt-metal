#!/bin/bash
# t1108: the CPU side of one arm once its job ended (called by chain1108.sh, also by hand: a rerun skips what is there).
#   post1108.sh <commit> <m025|v1t|hf|lx>
# Per kept clip: the served stream export from the lossless frames into clips/, the background-kept measure on that
# export (bgkept.py of chat-run, read only, python -I from an empty folder), the strip at 0/25/50/75/100% under strips/,
# the seed sheets, and one `ttp note "result: ..."` per arm with the numbers BESIDE the strip paths (no look yet: the
# stills are read by the task's next run). All through fasth3-cpu.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1108
F=/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
SHA=${1:?commit}; L=${2:?label}; O=$R/out/${SHA:0:12}-$L; LOG=$D/post1108.$L.log
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
case $L in m025) NAME="Mystic 0.25, 8 forwards"; CELL=mystic8-main ;; v1t) NAME="10Eros-Max Turbo, 8 forwards"; CELL=turbo8-main ;;
  hf) NAME="HyperFlow, 8 forwards"; CELL=hyperflow-main ;; lx) NAME="LightX2V, 4 forwards"; CELL=lightx2v-main ;; *) echo "unknown label $L"; exit 2 ;; esac
{
echo "== post $L $(now)"
mkdir -p $F/clips $F/strips $R/tmp/empty || exit 3
$CPU $PY -I $D/post1108.py export $O $F || echo "post1108.sh: export of $L ended $?"
names=; for s in 42 43 44; do [ -e $F/clips/main-$L-ex4-s$s.mp4 ] && names="$names main-$L-ex4-s$s"; done
[ -n "$names" ] || { echo "post1108.sh: no clip of $L"; exit 4; }
clips=; for n in $names; do clips="$clips $F/clips/$n.mp4"; done
(cd $R/tmp/empty && $CPU $PY -I /home/smarton/chat-run/bgkept.py $clips) > $D/bgkept.$L.jsonl.tmp || echo "post1108.sh: bgkept of $L ended $?"
[ -s $D/bgkept.$L.jsonl.tmp ] && mv $D/bgkept.$L.jsonl.tmp $D/bgkept.$L.jsonl
cat $D/bgkept.$L.jsonl 2>/dev/null
$CPU $PY -I $D/post1108.py strips $F $names || echo "post1108.sh: strips of $L ended $?"
$CPU $PY -I $D/post1108.py sheet $F || echo "post1108.sh: sheet ended $?"
} >> $LOG 2>&1
rc=$?; [ $rc = 0 ] || { echo "post $L stopped rc=$rc" >> $LOG; exit $rc; }
T=$($PY -I - $D/bgkept.$L.jsonl <<'PYEOF'
import json, sys
out = []
try:
    for line in open(sys.argv[1]):
        r = json.loads(line)
        seed = r["clip"].rsplit("-s", 1)[1].split(".")[0]
        out.append(f"seed {seed}: kept_50 {r['kept_50']:.2f}, kept_100 {r['kept_100']:.2f}, kept_min {r['kept_min']:.2f} ({'under' if r['kept_min'] < 0.4 else 'not under'} 0.4)")
except OSError:
    pass
print("; ".join(out))
PYEOF
)
n=$(grep -c . $D/bgkept.$L.jsonl 2>/dev/null || true)
MSG="result: $CELL: $NAME on tt-metal main ${SHA:0:12}, case ex4 (hedgehog), start frame only, 10 s, 1344x768, main's own all-dense attention, NEW, ${n:-0} of 3 seeds: ${T:-no measure}. Measure only (bgkept.py; under about 0.4 = repainted by the relayer's line); the stills are beside it and not yet looked at: $F/strips/main-$L-ex4-s42.jpg (sheet of all arms: $F/strips/sheet-s42.jpg). Clips: $F/clips/. $(now)"
echo "$MSG" >> $LOG
if [ ! -e $D/post1108.$L.noted ] || [ "$(cat $D/post1108.$L.noted)" != "$n" ]; then
  # each arm's numbers to the user as its clips land (update of 15:55 PST 12-01); the rule's word needs the stills
  # look and follows from the task's next run
  ttp notify --severity normal "${MSG#result: } The rule's word (kept or repainted on main) needs the look at the stills and follows." >> $LOG 2>&1 && echo "$n" > $D/post1108.$L.notified
  ttp note "$MSG" >> $LOG 2>&1 && echo "$n" > $D/post1108.$L.noted
  ttp progress report result --key t1108-$L "t1108 $CELL: ${n:-0} of 3 clips measured, strips at $F/strips/ ($(now)): ${T:0:300}" >> $LOG 2>&1 || true
  ttp obligation progress o379 "t1108 (repainted background on tt-metal main ${SHA:0:12}): $CELL ${n:-0} of 3 start-frame clips rendered, exported and measured $(now): ${T:0:300}. Strips: $F/strips/" >> $LOG 2>&1 || true
fi
echo "$(now) $n" > $D/post1108.$L.posted
# pairs for the user's own look (served ltx-rt left, main right), where a served clip of the same request exists
bash $D/pairs1108.sh $L >> $LOG 2>&1 || true
