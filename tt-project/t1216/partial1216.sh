#!/bin/bash
# partial1216.sh <label> <HH:MM:SS PST> [<HH:MM:SS PST> ...]: at each given time, while the chain's first job still
# renders (the hook has written no d-rows.txt yet), read D of the clips kept so far (dstat1216.py, no export made)
# and rewrite STATE.txt with that partial row, so the 03:00 PST answer has the rows in hand. Model-free; CPU only.
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1216
OUT=/home/smarton/fasth3/private/hyperflow-chain8
LABEL=${1:?label}; shift
cd /home/smarton/fasth3/tt-metal || exit 1
for t in "$@"; do
  w=$(( $(TZ=America/Los_Angeles date -d "$t" +%s) - $(date +%s) )); [ "$w" -le 0 ] || sleep "$w"
  [ ! -f $OUT/d-rows.txt ] || { echo "$t: the hook has written d-rows.txt; nothing to do"; exit 0; }
  kept=$(ls $R/out/$LABEL/*-k[1-8].json 2>/dev/null | grep -c . || true)
  q=$(tt-device-mcp status 2>/dev/null | awk '$3 == 396 { print $0; exit }' | sed 's/  */ /g' | cut -c1-90)
  if [ "$kept" -gt 0 ]; then
    $P/harness/bin/fasth3-cpu python_env/bin/python $D/dstat1216.py $R/out/$LABEL > $OUT/d-rows-partial.txt.tmp 2> $OUT/dstat-partial.err \
      && mv $OUT/d-rows-partial.txt.tmp $OUT/d-rows-partial.txt
  fi
  [ ! -f $OUT/d-rows.txt ] || exit 0
  now=$(TZ=America/Los_Angeles date '+%H:%M PST')
  {
    echo "STATE of task #1216 (HyperFlow 8 on base H3, 8-clip start-frame chain on blx04), written $now $(TZ=America/Los_Angeles date +%F)"
    echo "PARTIAL, read while blx04 job 396 still renders: $kept of 8 clips kept. Broker: ${q:-job 396 not listed}"
    echo
    if [ "$kept" -gt 0 ] && [ -f $OUT/d-rows-partial.txt ]; then cat $OUT/d-rows-partial.txt
      echo "(a clip's served read appears once the next clip has started from it; the lossless read is of the same last frame)"
    else echo "rows so far: none (no clip kept yet)"; fi
    echo
    echo "LightX2V as served on the same chain (the chat agent's read): 1.40 2.02 2.61 3.31 3.84 4.52 4.67 5.24"
    echo "What is queued: job 396 keeps as many of the 8 clips as fit in its 10 minutes; one more job follows for the rest."
    echo "Checked: the D script reads the chat's LightX2V clips 1, 4, 8 as 1.40, 3.31, 5.24 (the chat's figures)."
    echo "Settings: HyperFlow v1.0 merged leaf (9297f4505bfd), 8 forwards, video shift 12, audio shift 3, start frame only, 10 s, 1344x768,"
    echo "seeds 44 upward, ltx-rt 51a4e808fa4c; as serving sets for h3-hyperflow: H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0."
    echo "Not yet done: the look (stills of clips 1, 4, 8 beside the start picture), the page, flicker. No verdict before number and look agree (RULE.txt)."
  } > $OUT/STATE.txt.ptmp
  [ -f $OUT/d-rows.txt ] && rm -f $OUT/STATE.txt.ptmp || mv $OUT/STATE.txt.ptmp $OUT/STATE.txt
  echo "$t: wrote the partial state, $kept kept"
done
