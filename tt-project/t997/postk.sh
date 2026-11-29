#!/bin/bash
# postk.sh: the CPU steps of the t2va keyframe check (chain997k: t2va-mystic-<last|firstlast>-<10s|6s>-4, dense beside
# the default), safe to rerun. Files under /home/smarton/fasth3/data/t979/k/, pictures and the page in the sheet folder's
# keyframes/. Both modes first wait for chain997k.end (keepk.sh writes it once the chain's jobs are over; at most 12 h).
#   postk.sh look    clip table, background rows (bgstab.py, bg/<cell>.jsonl), first-pass PSNR and look images
#                    (frames979.py), the clips with the audio as served (audio979.py, best effort), report and page
#                    (reportk.py: post/report.txt), the header hash of the Mystic 0.25 test file once sulphur's copy
#                    is complete (post/v1tm025.digest, read-only); ends with post/look.done (its exit code)
#   postk.sh score   VBench of every clip in 2 of blx04's 4 scoring places (fasth3-score --py vbbatch979.py), the
#                    table post/vbsum.txt, report and page again; ends with post/score.done (lines left unscored)
# Launch: ttp detach postk --idle-ok "waits on chain997k" -- bash tt-project/t997/postk.sh look
#         ttp detach scorek --idle-ok "waits on chain997k, then on scoring places" -- bash tt-project/t997/postk.sh score
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t997; D9=$G/tt-project/t979; H=$G/tt-project/harness/bin
DATA=/home/smarton/fasth3/data/t979; K=$DATA/k; O=$DATA/out-land-2a13c065d651
S=/home/smarton/fasth3/private/sol-mystic-ref-sheet/keyframes; PY="$G/python_env/bin/python -I"
CELLS="t2va-mystic-last-10s-4 t2va-mystic-firstlast-10s-4 t2va-mystic-last-6s-4 t2va-mystic-firstlast-6s-4"
MODE=${1:?look or score}
say() { echo "[postk $MODE] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
mkdir -p $K/post $K/bg $K/vb $S/bg
END=$(($(date +%s) + 12 * 3600))
until [ -s $T/chain997k.end ]; do
  [ "$(date +%s)" -lt $END ] || { say "chain997k not over after 12 h"; exit 3; }
  sleep 30
done
say "chain997k ended $(cat $T/chain997k.end): $(tr '\n' ';' < $T/chain997k.results)"
[ -d $O ] || { say "no $O: the jobs wrote nothing"; exit 1; }
sleep 50 # frames979.py and vblist979.py take a clip once it is at rest for 45 s

if [ "$MODE" = look ]; then
  rc=0
  for c in $CELLS; do
    ls $O/$c/dense_s*.mp4 > /dev/null 2>&1 && ls $O/$c/default_s*.mp4 > /dev/null 2>&1 || { say "$c: no pair on disk"; continue; }
    mkdir -p $S/bg/$c
    $H/fasth3-cpu $G/python_env/bin/python $G/tt-project/t990/bgstab.py $O/$c $O/$c --dense-glob 'dense_s*.mp4' \
      --arm-glob 'default_s*.mp4' --cell $c --out $K/bg/$c.jsonl --viz $S/bg/$c > $K/bg/$c.log 2>&1 \
      || { rc=1; say "bgstab $c failed: $(tail -1 $K/bg/$c.log)"; }
  done
  say "background rows: $(cat $K/bg/*.jsonl 2> /dev/null | wc -l)"
  $PY $T/reportk.py > /dev/null 2> $K/post/report.err || { rc=1; say "report failed: $(tail -1 $K/post/report.err)"; }
  $H/fasth3-cpu $PY $T/cellsk.py frames979 > $K/post/frames.log 2>&1 || { rc=1; say "frames failed: $(tail -1 $K/post/frames.log)"; }
  $H/fasth3-cpu $PY $T/cellsk.py audio979 > $K/post/audio.log 2>&1 || say "audio (best effort) rc=$?: $(tail -1 $K/post/audio.log)"
  $PY $T/reportk.py > /dev/null 2> $K/post/report.err || { rc=1; say "report failed: $(tail -1 $K/post/report.err)"; }
  bash $T/digest025.sh > $K/post/digest025.log 2>&1 || say "Mystic 0.25 file: $(tail -1 $K/post/digest025.log)"
  echo $rc > $K/post/look.done
  say "look steps ended rc=$rc"
  exit $rc
fi

[ "$MODE" = score ] || { say "unknown mode"; exit 2; }
L=$K/vb/list.txt
$PY $T/cellsk.py vblist979 > $L; n=$(grep -c . $L)
say "$n line(s) to score"
stream() { # one scoring place: 4 clips a turn, the quick rows first; vbbatch979.py skips a held or scored log
  local i=0 l=$K/vb/list.$1.txt
  while [ $i -lt 40 ]; do
    $PY $T/cellsk.py vblist979 > $l.all
    [ "$(grep -c . $l.all)" -gt 0 ] || break
    if grep -v motion_smoothness $l.all > $l; then
      $H/fasth3-score --py $D9/vbbatch979.py $l --max 4 > $K/vb/stream$1.$i.log 2>&1
    else # only motion_smoothness rows are left: a slow batch, it gives way to quick clips of any list
      FASTH3_SCORE_SLOW=1 $H/fasth3-score --py $D9/vbbatch979.py $l.all --max 2 > $K/vb/stream$1.$i.log 2>&1
    fi
    grep -q ' [1-9][0-9]* clip(s) scored' $K/vb/stream$1.$i.log || sleep 60 # nothing scored: held by the other stream, or failed
    i=$((i + 1))
  done
}
if [ "$n" -gt 0 ]; then
  stream 1 & p1=$!
  sleep 20; stream 2 & p2=$!
  wait $p1 $p2
fi
$PY $T/cellsk.py vblist979 > $L; left=$(grep -c . $L)
$PY $T/cellsk.py vbsum979 > $K/post/vbsum.txt 2>&1 || say "vbsum rc=$?"
$PY $T/reportk.py > /dev/null 2> $K/post/report.err || say "report failed: $(tail -1 $K/post/report.err)"
echo $left > $K/post/score.done
say "scoring ended: $left line(s) left"
[ "$left" = 0 ]
