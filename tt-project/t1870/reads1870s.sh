#!/bin/bash
# t1870, project host: the reads of the seeds job (seeds 43 and 44; the fair flicker at seed 42 too).
#   reads1870s.sh box [seeds]    mp4 export and rows on yyz2-d30u08's CPUs (nice 19, 8 threads), under the shared cpu
#                                lock (`ttp lock --cpu`; busy: exit 75, never a wait of our own, never a run round it)
#   reads1870s.sh pull           the small files into the packet (ttp copy; no frames.yuv, no dump arrays)
#   reads1870s.sh flick [seeds]  each voice arm against its twin on fair block sets (tt-project/t1883/RULE.txt) on
#                                blx04 through fasth3-cpu; both clips of a pair are our own export of the raw frames
#   reads1870s.sh voice          the ECAPA whole-track cosine of every clip against the voice file, on blx04 through
#                                fasth3-cpu (seed 42 again too: it proves this host against the yyz2-c31u02 rows)
#   reads1870s.sh all            box, pull, flick
# No device, no model. Arms of a seed that are not DONE on the box are left out, with a line saying so.
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1870
TTP=$R/tt-project/harness/bin/ttp
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1870
P=/home/smarton/fasth3/data/flash-fl-voice-packet
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
ENC="x264 ultrafast crf 20 (our export, YuvVideoExport), both clips of the pair"
now() { TZ=America/Los_Angeles date +%H:%M:%S; }
pairs_done() { # pairs_done <seed>: prints "<twin>:<voice arm>" for each forward count whose two dumps are DONE
  $SSH $BOX "cd $Q/out && for f in 6 4; do [ -e v\${f}s$1/dump/DONE ] && [ -e t\${f}s$1/dump/DONE ] && echo t\${f}s$1:v\${f}s$1; done; true"
}
box() {
  local s pairs arms rc
  for s in ${1:-43 44}; do
    pairs=$(pairs_done $s | tr '\n' ' ')
    [ -n "$pairs" ] || { echo "$(now) PST seed $s: no pair is DONE on the box, left out"; continue; }
    arms=$(echo $pairs | tr ' :' ',,')
    echo "$(now) PST seed $s: pairs $pairs"
    $TTP lock --cpu $BOX -- env T1870_SEED=$s bash $C/exp1870.sh $pairs; rc=$?
    echo "$(now) PST seed $s export: rc $rc"; [ $rc = 0 ] || return $rc
    $TTP lock --cpu $BOX -- env T1870_SEED=$s T1870_ARMS=$arms bash $C/judge1870.sh rows; rc=$?
    echo "$(now) PST seed $s rows: rc $rc"; [ $rc = 0 ] || return $rc
  done
}
pull() {
  local rc=0
  $TTP copy -- rsync -a -z --partial --rsync-path="nice -n 19 rsync" -e "$SSH" --prune-empty-dirs \
    --include='/reads/' --include='/reads/rows-video-s4[34].json' --include='/clips/' --include='/clips/*-s4[34].mp4' \
    --include='/clips/*-s4[34].jpg' --exclude='*' $BOX:$Q/ $P/ || rc=$?
  echo "$(now) PST pull reads and clips: rc $rc"
  $TTP copy -- rsync -a -z --partial --rsync-path="nice -n 19 rsync" -e "$SSH" --prune-empty-dirs \
    --include='/[vt][64]s4[34]/' --include='/*/results.jsonl' --include='/*/setup.jsonl' --include='/*/run-*.log' \
    --include='/*/s4[34]/' --include='/*/s4[34]/audio.npy' --include='/*/s4[34]/audio.wav' --include='/*/dump/' \
    --include='/*/dump/meta.json' --include='/*/dump/decode-split.json' --include='/*/dump/DONE' --exclude='*' \
    $BOX:$Q/out/ $P/ || rc=$?
  echo "$(now) PST pull arm files: rc $rc"
  return $rc
}
flick() {
  local s f t v rc=0
  for s in ${1:-42 43 44}; do
    for f in 6 4; do
      t=t$f v=v$f; [ $s = 42 ] || { t=t${f}s$s; v=v${f}s$s; }
      [ -s $P/clips/$t-s$s.mp4 ] && [ -s $P/clips/$v-s$s.mp4 ] || { echo "$(now) PST seed $s, $f forwards: clips not here, left out"; continue; }
      $R/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I $R/tt-project/t1883/flickfair1883.py \
        --clip twin=$P/clips/$t-s$s.mp4 --clip voice=$P/clips/$v-s$s.mp4 --label "seed $s, $f forwards; $ENC" \
        --out $P/reads/flickfair-f$f-s$s.json > $P/reads/flickfair-f$f-s$s.txt.tmp || { rc=$?; echo "$(now) PST flick seed $s f$f: rc $rc"; continue; }
      mv $P/reads/flickfair-f$f-s$s.txt.tmp $P/reads/flickfair-f$f-s$s.txt
      echo "$(now) PST flick seed $s, $f forwards: written"
    done
  done
  return $rc
}
voice() { # the ECAPA whole-track cosine against the case's voice file, on blx04 (ecapa-env.sh builds the environment)
  local E=/home/smarton/fasth3/data/ecapa s a args="" rc
  [ -x $E/venv/bin/python ] && [ -s $E/dl-ecapa/embedding_model.ckpt ] || { echo "$(now) PST voice: no ECAPA environment at $E: not read"; return 75; }
  for a in v6 t6 v4 t4 p6; do [ -s $P/reads/audio/$a/s42/audio.npy ] && args="$args $a-s42=$P/reads/audio/$a/s42/audio.npy"; done
  for s in 43 44; do for a in v6 t6 v4 t4; do [ -s $P/${a}s$s/s$s/audio.npy ] && args="$args $a-s$s=$P/${a}s$s/s$s/audio.npy"; done; done
  mkdir -p $E/work-t1870 $P/reads/snd
  HF_HUB_OFFLINE=1 $R/tt-project/harness/bin/fasth3-cpu $E/venv/bin/python -I $C/voice1870b.py $R/tt-project/t1735/measure1735.py \
    $E/dl-ecapa $E/work-t1870 $P/fixture/voice.wav $P/reads/snd/voice-blx04.jsonl.tmp $args 2> $P/reads/snd/voice-blx04.err; rc=$?
  [ $rc = 0 ] && mv $P/reads/snd/voice-blx04.jsonl.tmp $P/reads/snd/voice-blx04.jsonl || tail -n 5 $P/reads/snd/voice-blx04.err | cut -c1-300
  return $rc
}
case ${1:-} in
box) box "${2:-}" ;;
voice) voice ;;
pull) pull ;;
flick) flick "${2:-}" ;;
all) box "" && pull && flick "" ;;
*) echo "usage: reads1870s.sh box|pull|flick|voice|all"; exit 2 ;;
esac
rc=$?
echo "$(now) PST reads1870s ${1:-}: rc $rc"
exit $rc
