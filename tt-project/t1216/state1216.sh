#!/bin/bash
# state1216.sh <chain name> <label> <job id> <exit>: after a job of the chain ends, read D of the kept clips on the
# CPU (dstat1216.py through fasth3-cpu), copy the served exports and last frames to the result folder, rewrite its
# STATE.txt and post the D row as a note. chain1216.sh calls it; by hand: state1216.sh hfc hfhc - -
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1216
OUT=/home/smarton/fasth3/private/hyperflow-chain8
N=${1:?chain}; LABEL=${2:?label}; JOB=${3:--}; EXIT=${4:--}
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
cd /home/smarton/fasth3/tt-metal || exit 1
mkdir -p $OUT/clips
$P/harness/bin/fasth3-cpu python_env/bin/python $D/dstat1216.py $R/out/$LABEL --export-missing --json $OUT/d-rows.json > $OUT/d-rows.txt.tmp 2> $OUT/dstat.err
rc=$?; [ $rc = 0 ] && mv $OUT/d-rows.txt.tmp $OUT/d-rows.txt
for f in $R/out/$LABEL/*-k[1-8].served.mp4; do [ -f "$f" ] || continue
  k=${f%.served.mp4}; k=${k##*-k}; [ -f $OUT/clips/c$k.mp4 ] || cp "$f" $OUT/clips/c$k.mp4
  [ ! -f ${f%.served.mp4}.last.png ] || [ -f $OUT/clips/last$k.png ] || cp ${f%.served.mp4}.last.png $OUT/clips/last$k.png
done
kept=$(ls $R/out/$LABEL/*-k[1-8].json 2>/dev/null | grep -c . || true)
jobs=$(sort -u $D/$N.ran 2>/dev/null | tr '\n' ' ')
secs=0; for id in $jobs; do
  s=$(tt-device-mcp status 2>/dev/null | awk -v id="$id" '$3 == id { for (i = 4; i <= NF; i++) if ($i ~ /^[0-9.]+s$/) { sub(/s$/, "", $i); print $i; exit } }')
  secs=$(awk -v a="$secs" -v b="${s:-0}" 'BEGIN { printf "%.0f", a + b }'); done
if [ "$kept" -ge 8 ] || [ -f $R/out/$LABEL/done ]; then nxt="nothing queued: all clips of the plan are kept; the look (stills, page, flicker) is next, on the CPU"
elif [ "$EXIT" = 7 ]; then nxt="one more blx04 job is being queued for clips $((kept + 1))..8 (the queue decides when it starts; a job takes under 10 min on the device)"
else nxt="job exit $EXIT: see $D/$N.results"; fi
{
  echo "STATE of task #1216 (HyperFlow 8 on base H3, 8-clip start-frame chain on blx04), written $(now) $(TZ=America/Los_Angeles date +%F)"
  echo "after blx04 job $JOB (exit $EXIT): $kept of 8 clips kept. blx04 jobs so far: ${jobs:-none}(about $(awk -v s="$secs" 'BEGIN { printf "%.1f", s / 60 }') box-minutes; limits 6 jobs, 45 box-minutes)"
  echo
  if [ $rc = 0 ]; then cat $OUT/d-rows.txt; else echo "the D read failed (rc $rc): $(tail -2 $OUT/dstat.err)"; fi
  echo
  echo "What is queued: $nxt"
  echo "Settings: HyperFlow v1.0 merged leaf (9297f4505bfd), 8 forwards, video shift 12, audio shift 3, start frame only, 10 s, 1344x768,"
  echo "seeds 44 upward, ltx-rt 51a4e808fa4c; as serving sets for h3-hyperflow: H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0. Each next clip"
  echo "starts from the previous clip's last frame (242) decoded from its served export (frame-0 pin, x264 veryfast crf 17)."
  echo "Not yet done unless listed above: the look (stills of clips 1, 4, 8 beside the start picture), the page with difference videos,"
  echo "flicker in the two windows. The rule (RULE.txt) needs number and look to agree before a verdict is claimed."
  echo "Files: $OUT/clips/c<k>.mp4 (served exports), last<k>.png, d-rows.txt, d-rows.json, RULE.txt"
} > $OUT/STATE.txt.tmp && mv $OUT/STATE.txt.tmp $OUT/STATE.txt
row=$(grep -h '^D served (last' $OUT/d-rows.txt 2>/dev/null | head -1); rule=$(grep -h '^RULE over clips 1..4 on the served' $OUT/d-rows.txt 2>/dev/null | head -1)
[ $rc != 0 ] || ttp note "task #1216 HyperFlow 8 chain after blx04 job $JOB (exit $EXIT), $kept of 8 clips: ${row:-no row yet}. ${rule:+$rule. }LightX2V's row on the same chain: 1.40 2.02 2.61 3.31 3.84 4.52 4.67 5.24. The look is not read yet. $nxt" || true
exit 0
