#!/bin/bash
# t1739 Flash chain (project host side, run detached): the stock Flash text row and the arm 'first forward dense,
# forwards 2-6 sparse, tau 1.25' (task 1736's sol5d1) on seeds 44 (twin), 45, 46, 47, both arms in ONE device job on
# yyz2-d35u02 from the same noise and prompt (order of 03:07 PST 12-13). Steps, each skipped once its marker is there:
#   1 device job(s) through sendfl1739.sh (lane lock, body at most 570 s; rc 7 = send again, only missing clips render)
#   2 fetch records and clips            3 seed-44 twin check of both arms against task 1736's records (else STOPPED)
#   4 task 1736's rows job in place on the lane (raw encode, first pass, background, pairs)
#   5 line C of both arms against TT Console's clip of the same seed (lineC1739.sh), labelled pairs, VBench list
# Markers under /home/smarton/fasth3/data/t1739/flash: JOB_DONE, FETCHED, TWIN_OK | STOPPED, ROWS_DONE | ROWS_FAILED,
# FAILED, DONE. No reset, no chip write. CPU work on blx04 only through fasth3-cpu; scoring only through fasth3-score.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1739/flash; K=/home/smarton/fasth3/data/t1739
S1736=/home/smarton/fasth3/data/flash-sol/out; CPU=$P/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
FL=mos-n243-f6-t; PLAN=w$FL-s44,$FL-s44,$FL-s45,$FL-s46,$FL-s47
mkdir -p $D/jobs $D/post $D/pairs $D/vb
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') flash1739: $*" | tee -a $D/chain.log; }
fail() { say "FAILED: $1"; { echo "$1"; [ -n "${2:-}" ] && [ -s "$2" ] && { echo "first error line: $(grep -m 1 -n -iE 'error|FAILED|Traceback|refus' "$2" | cut -c1-300)"; echo "last 20 lines:"; tail -n 20 "$2" | cut -c1-300; }; } > $D/FAILED; exit 1; }
rm -f $D/FAILED
# 1. the device job
if ! [ -e $D/JOB_DONE ]; then
  busy=0; again=0
  for tag in t39a t39b t39c t39d t39e t39f t39g t39h; do
    [ -e $D/jobs/$tag.out ] && continue
    bash $P/t1739/sendfl1739.sh $tag 570 stock=$PLAN sol5d1=$PLAN > $D/jobs/$tag.out 2>&1; rc=$?
    say "job $tag rc=$rc: $(tail -n 1 $D/jobs/$tag.out | cut -c1-200)"
    case $rc in
      0) echo $tag > $D/JOB_DONE; break ;;
      7) again=$((again + 1)); [ $again -le 3 ] || fail "job $tag: rc 7 four times" $D/jobs/$tag.log ;;
      75) busy=$((busy + 1)); [ $busy -le 5 ] || fail "the lane was busy or closed six times" $D/jobs/$tag.out; sleep 120 ;;
      *) fail "job $tag ended with rc $rc" $D/jobs/$tag.log ;;
    esac
  done
  [ -e $D/JOB_DONE ] || fail "no job ended with rc 0"
fi
# 2. fetch
if ! [ -e $D/FETCHED ]; then
  for try in 1 2 3; do
    bash $P/t1739/fetchfl1739.sh stock sol5d1 > $D/post/fetch-$try.out 2>&1
    n=$(ls $D/out/fl1739-{stock,sol5d1}/fl1739-*-$FL-s4[4-7].{json,mp4} 2> /dev/null | wc -l)
    say "fetch try $try: $n of 16 files"; [ $n = 16 ] && { touch $D/FETCHED; break; }; sleep 30
  done
  [ -e $D/FETCHED ] || fail "records or clips missing after three fetches" $D/post/fetch-3.out
fi
# 3. twin check by bytes at seed 44 (latent and frames sha256 of this job against task 1736's records of the same box)
if ! [ -e $D/TWIN_OK ]; then
  $PY -I - > $D/TWIN 2>&1 <<PYEOF
import json
ok = True
for arm in ("stock", "sol5d1"):
    a = json.load(open("$D/out/fl1739-%s/fl1739-%s-$FL-s44.json" % (arm, arm)))
    b = json.load(open("$S1736/fl1736-%s/fl1736-%s-$FL-s44.json" % (arm, arm)))
    same = a["latent_sha256"] == b["latent_sha256"] and a["frames_sha256"] == b["frames_sha256"]
    ok = ok and same
    print("%s %s s44: latent %s (on record %s), frames %s (on record %s), %.3f s (on record %.3f s)" % ("MATCH" if same else "DIFFERS", arm, a["latent_sha256"][:16], b["latent_sha256"][:16], a["frames_sha256"][:16], b["frames_sha256"][:16], a["call_s"], b["call_s"]))
raise SystemExit(0 if ok else 3)
PYEOF
  rc=$?; while read -r l; do say "twin: $l"; done < $D/TWIN
  [ $rc = 0 ] || { cp $D/TWIN $D/STOPPED; say "STOPPED: the seed-44 twin is not equal by bytes; no row counts"; exit 3; }
  touch $D/TWIN_OK
fi
# 4. the rows job of task 1736, in place on the lane (it takes the lane lock itself)
if ! [ -e $D/ROWS_DONE ]; then
  busy=0
  for try in 1 2 3 4 5 6 7 8; do
    ROWS1736_FF_MAX=210 ROWS1700_LANE=yyz2-d35u02 T1700_SEEDS="44 45 46 47" T1700_ROOT=$D bash $P/t1736/rows1736.sh fl1739-sol5d1 fl1739-stock $FL > $D/post/rows-$try.out 2>&1; rc=$?
    say "rows try $try rc=$rc: $(tail -n 1 $D/post/rows-$try.out | cut -c1-200)"
    case $rc in
      0) touch $D/ROWS_DONE; break ;;
      7) ;;
      75) busy=$((busy + 1)); [ $busy -le 4 ] || break; sleep 120 ;;
      *) break ;;
    esac
  done
  [ -e $D/ROWS_DONE ] || { tail -n 20 $D/post/rows-$try.out | cut -c1-300 > $D/ROWS_FAILED; say "ROWS_FAILED after try $try (rc $rc)"; }
fi
C=$D/post/fl1739-sol5d1-vs-fl1739-stock/clips; FX=mos-n243-fx-t
# 5a. line C against Console: its clip of the same prompt and seed is the reference (seed 44: task 1745's clip, the
# cross-check against its 1.49 stock / 1.91 arm; seeds 45-47: this task's Console clips, cons1739.sh)
for i in $(seq 1 45); do [ -e $K/console/DONE ] || [ -e $K/console/FAILED ] && break; sleep 20; done
: > $D/lineC.list
for s in 44 45 46 47; do
  if [ $s = 44 ]; then ref=/home/smarton/fasth3/data/console-lines/enc/ttc-lx-mos-t-s44.mp4; else ref=$K/console/enc/ttc-lx-mos-t-s$s.mp4; fi
  echo "sol5d1t-vs-ttc-s$s $ref $C/fl1739-sol5d1-$FX-s$s-raw.mp4" >> $D/lineC.list
  echo "stockt-vs-ttc-s$s $ref $C/fl1739-stock-$FX-s$s-raw.mp4" >> $D/lineC.list
done
bash $P/t1739/lineC1739.sh $D/lineC.list >> $D/lineC.log 2>&1; say "line C: $(ls $K/measures/console/bg-*t-vs-ttc-s4[4-7].jsonl 2> /dev/null | wc -l) of 8 pairs read"
# 5b. playable pairs: stock left, arm right, labelled, 1280 px wide
for s in 44 45 46 47; do
  a=$C/fl1739-stock-$FX-s$s-raw.mp4; b=$C/fl1739-sol5d1-$FX-s$s-raw.mp4; o=$D/pairs/flash-text-s$s-stock-left-arm-right.mp4
  [ -s $a ] && [ -s $b ] && ! [ -s $o ] || continue
  $CPU ffmpeg -nostdin -loglevel error -y -i $a -i $b -filter_complex "[0:v]drawtext=text='stock Flash, seed $s':fontsize=34:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8:x=20:y=20[l];[1:v]drawtext=text='arm\: first forward dense, 2-6 sparse, tau 1.25':fontsize=34:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8:x=20:y=20[r];[l][r]hstack=inputs=2,scale=1280:-2[v]" -map "[v]" -c:v libx264 -crf 16 -preset fast -pix_fmt yuv420p -threads 4 -an $o.tmp.mp4 2>> $D/pairs/err.log < /dev/null && mv $o.tmp.mp4 $o
done
say "pairs: $(ls $D/pairs/*.mp4 2> /dev/null | wc -l) of 4"
# 5c. VBench (three fast dimensions) of the new clips of both arms, through fasth3-score only (exit 75 = no route now)
: > $D/score.list
for s in 45 46 47; do for arm in stock sol5d1; do
  c=$C/fl1739-$arm-$FX-s$s-raw.mp4; n=fl1739-$arm-t-s$s
  [ -s $c ] && ! grep -qs '^VB ' $D/vb/$n.log && echo "$c $n subject_consistency,background_consistency,imaging_quality $D/vb/$n.log" >> $D/score.list
done; done
touch $D/MEASURED
if [ -s $D/score.list ]; then $P/harness/bin/fasth3-score --list $D/score.list >> $D/score.log 2>&1; echo $? > $D/SCORE_RC; say "scoring rc $(cat $D/SCORE_RC)"; fi
touch $D/DONE; say "end"
