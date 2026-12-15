#!/bin/bash
# post1932.sh (task 1932, runs on the project host after the device job): decode the final audio rows of the three
# seeds without a codec (the authors' decoder as task 1841 ran it, CPU of yyz2-d30u08, nice 19), pull sound, dumps and
# logs (sha256 checked; no frames), make the codec and 16 kHz tracks, the level rows, and start the measure on
# yyz2-c21u08 (meas1932.sh), then pull its rows about once a minute until it has ended. Each step skips what exists.
# Use: post1932.sh [decode|pull|tracks|measure ...]   (no argument: all four); TR=<target audio rows> (default 810)
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
D=/home/smarton/fasth3/data/t1932; L=t1932
B=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1932; O=$Q/out/a2; T41=/mnt/raid/smarton/fasth3-t1841
H=yyz2-c21u08; S=/mnt/raid/smarton/fasth3-t1932
PRE=/home/smarton/fasth3/data/flash-voice-arms/out/vpic/a2; AU=/home/smarton/fasth3/data/flash-voice-authors
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
cpu=$P/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
TR=${TR:-810}
say() { echo "[post1932 $(TZ=America/Los_Angeles date +%H:%M:%S) PST] $*"; }
steps="${*:-decode pull tracks measure}"
mkdir -p $D/box $D/aac $D/clips/$L/wav16 $D/meas
cd $P; export PATH=$P/harness/bin:$PATH

for st in $steps; do case $st in
decode)
  items=""; for s in 42 43 44; do items="$items tip-a2-s$s-dec=rows:$O/dump/s$s/final-audio.npy"; done
  rsync -a --timeout=120 -e "$SSH" $P/t1841/early1841.py $B:$Q/bin/early1841.py || { say "END copy to $B failed"; exit 3; }
  rcmd="mkdir -p $Q/dec/wav $Q/home && cd $Q/dec && todo=''; for it in $items; do n=\${it%%=*}; [ -s wav/\$n.wav ] || todo=\"\$todo \$it\"; done; \
    [ -z \"\$todo\" ] && { echo 'nothing new to decode'; exit 0; }; \
    nice -n 19 env -i PATH=/usr/bin:/bin HOME=$Q/home LANG=C.UTF-8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    $T41/venv/bin/python -I $Q/bin/early1841.py --audio-vae $T41/model/audio_vae --out $Q/dec/wav --target-rows $TR \$todo >> $Q/dec/early.log 2> $Q/dec/early.err; rc=\$?; \
    grep EARLY $Q/dec/early.log | tail -n 6 | cut -c1-420; [ \$rc = 0 ] || { echo \"decode rc \$rc\"; tail -n 20 $Q/dec/early.err | cut -c1-300; }; exit \$rc"
  timeout 280 $SSH $B "$rcmd"; rc=$?
  [ $rc = 0 ] || { say "END decode on $B: rc $rc"; exit 3; }
  say "decode done" ;;
pull)
  timeout 60 $SSH $B "cd $Q && find out dec -type f \( -name audio.wav -o -name final-audio.npy -o -name 'tip-*.wav' -o -name meta.json -o -name results.jsonl \) | sort | xargs sha256sum > $Q/PULL.sha256; wc -l < $Q/PULL.sha256" || { say "END no list from $B"; exit 3; }
  ttp copy -- rsync -a --timeout=300 --partial -e "$SSH" --include='*/' --include='audio.wav' --include='results.jsonl' --include='final-audio.npy' \
    --include='meta.json' --include='*.log' --include='tip-*.wav' --include='PULL.sha256' --include='early.err' --exclude='*' $B:$Q/ $D/box/ || { say "END pull from $B failed"; exit 3; }
  (cd $D/box && sha256sum -c --quiet PULL.sha256) || { say "END sha256 of the pulled files differs"; exit 3; }
  say "pull done: $(wc -l < $D/box/PULL.sha256) files, sha256 the same as on the box" ;;
tracks)
  br=$(ffprobe -v error -select_streams a:0 -show_entries stream=bit_rate -of csv=p=0 $AU/full/authors-export.mp4); br=${br:-128000}
  : > $D/clips/$L/ORDER.new; : > $D/src.list
  add() { [ -s "$2" ] || { say "not there yet: $1"; return 0; }
    [ -s $D/clips/$L/wav16/$1.wav ] || $cpu ffmpeg -y -loglevel error -i "$2" -vn -ac 1 -ar 16000 $D/clips/$L/wav16/$1.wav || { say "no 16 kHz track of $1"; return 0; }
    echo "$1" >> $D/clips/$L/ORDER.new; echo "$1=$2" >> $D/src.list; }
  for s in 42 43 44; do add tip-a2-s$s-dec $D/box/dec/wav/tip-a2-s$s-dec.wav; done
  for s in 42 43 44; do
    [ -s $D/aac/tip-a2-s$s-aac.m4a ] || [ ! -s $D/box/dec/wav/tip-a2-s$s-dec.wav ] || $cpu ffmpeg -y -loglevel error -i $D/box/dec/wav/tip-a2-s$s-dec.wav -c:a aac -b:a $br $D/aac/tip-a2-s$s-aac.m4a
    add tip-a2-s$s-aac $D/aac/tip-a2-s$s-aac.m4a
  done
  for s in 42 43 44; do add pre-a2-s$s-srv $PRE/s$s/audio.wav; done
  for s in 42 43 44; do add tip-a2-s$s-srv $D/box/out/a2/a2/s$s/audio.wav; done
  add chk-authors-s42-final $AU/snd-early/raw/authors-s42-final.wav
  add chk-ours-a2-s42-dec $AU/snd-early/raw/ours-a2-s42-dec.wav
  mv $D/clips/$L/ORDER.new $D/clips/$L/ORDER
  $cpu $PY -I $P/t1932/stats1932.py $(grep -v 'aac=' $D/src.list | tr '\n' ' ') | sed -n 's/^STAT //p' > $D/stats.jsonl
  say "tracks done: $(ls $D/clips/$L/wav16 | grep -c '\.wav$') at 16 kHz, codec bit rate $br, $(wc -l < $D/stats.jsonl) level rows" ;;
measure)
  tok=$(date +%s); rm -f $D/meas/done.*
  timeout 60 $SSH $H "mkdir -p $S/clips/$L $S/work $S/bin" || { say "END no ssh to $H"; exit 75; }
  ttp copy -- rsync -a --timeout=120 -e "$SSH" $D/clips/$L/ $H:$S/clips/$L/ || { say "END copy to $H failed"; exit 3; }
  rsync -a --timeout=120 -e "$SSH" $P/t1841/span1841.py $P/t1932/meas1932.sh $H:$S/bin/ || { say "END script copy to $H failed"; exit 3; }
  start="(nohup setsid bash $S/bin/meas1932.sh $tok >> $S/work/meas.out 2>&1 < /dev/null &); sleep 1; echo started"
  ttp lock --timeout 15 --cpu $H -- timeout 60 $SSH $H "$start"; rc=$?
  if [ $rc = 75 ]; then say "NOLOCK the lock of $H is busy: the measure starts without it (CPU only, 2 x 8 threads, nice 19)"; timeout 60 $SSH $H "$start"; rc=$?; fi
  [ $rc = 0 ] || { say "END no start on $H: rc $rc"; exit 3; }
  for i in $(seq 1 50); do
    sleep 60
    timeout 55 rsync -a --timeout=40 -e "$SSH" --include='span.jsonl' --include='measures.jsonl' --include="done.$tok" --include='*.rc' --include='span.err' \
      --include='measure.log' --include='meas.out' --exclude='*' $H:$S/work/ $D/meas/ 2> /dev/null
    say "rows: span $(cat $D/meas/span.jsonl 2> /dev/null | wc -l), clips $(cat $D/meas/measures.jsonl 2> /dev/null | wc -l)"
    [ -s $D/meas/done.$tok ] && break
  done
  [ -s $D/meas/done.$tok ] || { say "END the measure has not ended after 50 looks"; exit 6; }
  say "measure done: span rc $(cat $D/meas/span.rc 2> /dev/null), clips rc $(cat $D/meas/clips.rc 2> /dev/null)"
  # the line on a window of its own: where each track speaks the line (rows1932.py windows), ECAPA only (own1932.py).
  # A miss here is a line in the state, never a failed step: the fixed-window rows are the ordered ones.
  R35=/mnt/raid/smarton/fasth3-t1735; args=""
  for w in $(python3 $P/t1932/rows1932.py windows $D); do args="$args $S/clips/$L/wav16/$w"; done
  if [ -n "$args" ]; then
    rsync -a --timeout=120 -e "$SSH" $P/t1932/own1932.py $H:$S/bin/ &&
    timeout 280 $SSH $H "mkdir -p $S/work/w-own && cd $S/work && HF_HOME=$R35/hf-home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 nice -n 19 \
      $R35/venv/bin/python -I $S/bin/own1932.py $R35/scripts $R35/set $R35/dl-ecapa $S/work/w-own $S/work/own.jsonl $args > $S/work/own.out 2> $S/work/own.err" &&
    timeout 55 rsync -a --timeout=40 -e "$SSH" $H:$S/work/own.jsonl $H:$S/work/own.err $D/meas/
    say "own windows: rc $?, rows $(cat $D/meas/own.jsonl 2> /dev/null | wc -l)"
  fi ;;
*) say "unknown step $st"; exit 2 ;;
esac; done
say "END ok: $steps"
