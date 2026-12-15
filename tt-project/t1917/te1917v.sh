#!/bin/bash
# task 1917, order of 19:14 PST 12-14, the prompt of the Flash voice job: the authors' text encoder alone in bfloat16 (ref1917v.py) on yyz2-c21u08,
# CPUs 32-39 at nice 19, the prompt of task 1870 Flash voice job (voice label + the two pictures; order of 19:14 PST). A slice is timed by the script itself (layers 2 to 4):
# over 90 minutes for the pass it stops with 76 and this watcher sends the times note. On a good end embeds.pt is
# pulled to the project host; the next run of task 1917 reads the rows. Starts nothing on a device.
# ttp detach t1917-te-flash --step none --idle-ok "waits on the CPU run on yyz2-c21u08" -- bash tt-project/t1917/te1917.sh
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
SH=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08/cpu1917; O=$T/text-flash-voice-bf16
D=/home/smarton/fasth3/data/t1917/te-flash-bf16; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
mkdir -p $D
PY="nice -n 19 taskset -c 32-39 env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 /mnt/raid/smarton/fasth3-t1792/venv/bin/python -I $T/bin/ref1917v.py"
ARGS="--prompt-file $T/in/ex4-prompt.txt --model /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3 --weights $T/weights-lxr.safetensors --seed 42 --height 768 --width 1344 --num-frames 243 --first $T/in/anchor-first.png --last $T/in/anchor-last.png --workflow ref2va --voice $T/in/flash-voice.wav --transformer-dtype bfloat16 --lx-shift 12 --audio-shift 3 --cap-gb 220 --threads 8 --stop-file $T/stop-te --arm-json $T/in/arm.json"
if ! timeout 40 $S $SH "test -e $O/launched"; then
  timeout 60 $S $SH "mkdir -p $O && touch $O/launched && echo 'task 1917 (FastH3): the text encoder alone in bfloat16, CPUs 32-39, nice 19, order of 19:14 PST 12-14, the prompt of the Flash voice job; ends by itself within 110 minutes' > $T/CLAIM-text-flash-voice-bf16.txt && cd $T && setsid nohup bash -c 'timeout 6600 $PY --stage text --out $O $ARGS; r=\$?; [ \$r = 0 ] && { $PY --stage embeds --out $O $ARGS; r=\$?; }; echo \$r > $O/rc' > $O/log 2>&1 < /dev/null &" || { echo "te: $(now) the launch failed"; exit 3; }
  echo "te: $(now) launched on $SH"
fi
END=$(( $(date +%s) + 7800 ))
until timeout 40 $S $SH "test -s $O/rc" 2> /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { echo "te: $(now) the watch is over: no rc"; exit 75; }
  sleep 30
done
rc=$(timeout 40 $S $SH "cat $O/rc" | tr -dc 0-9)
echo "te: $(now) the run ended with $rc: $(timeout 40 $S $SH "cat $O/estimate.txt 2> /dev/null; tail -n 4 $O/log | cut -c1-300")"
if [ "$rc" = 76 ]; then
  E=$(timeout 40 $S $SH "cat $O/estimate.txt" | cut -c1-200)
  ttp note "ROWS per-forward read, times: $(now) the authors' text encoder alone in bfloat16 on the Flash voice prompt on yyz2-c21u08 (CPUs 32-39, 8 threads, nice 19) was stopped by its own slice timer, as ordered: $E. That is over 90 minutes, so no half-precision text rows from these threads; the next run of task 1917 says where and when it can run." > /dev/null 2>&1
  exit 76
fi
[ "$rc" = 0 ] || exit 4
for f in embeds.pt layers.jsonl text.json text-state.pt; do timeout 1500 ttp copy -- rsync -a "$SH:$O/$f" "$D/$f" || echo "te: no copy of $f"; done
a=$(sha256sum < $D/embeds.pt | cut -c1-64); b=$(timeout 120 $S $SH "nice -n 19 sha256sum < $O/embeds.pt" | cut -c1-64)
[ -n "$a" ] && [ "$a" = "$b" ] || { echo "te: $(now) sha256 of embeds.pt differs"; exit 5; }
echo "te: $(now) embeds.pt is on the project host ($D, sha256 $a)"
