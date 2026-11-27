#!/bin/bash
# judge789.sh: the mechanical part of t789's judging, folded into the wait. Waits for submit789.sh and for each
# exabox run it recorded (a status check every 2 min), fetches it, writes the rows ($D/rows-<tag>.txt), and for
# run a158 links the 8-forward spike clips to where post789.sh looks and runs it (sheets, VBench, audio; CPU,
# niced, 2 clips at a time) while run b243 is still out. Ends with $D/judge.done. CPU and ssh only: no device.
# Run it detached: ttp detach judge789 --idle-ok "waits on the exabox runs" -- tt-project/t789/judge789.sh
cd /home/smarton/fasth3/tt-metal || exit 2
X=tt-project/exabox/submit.sh; T=tt-project/t789; D=/home/smarton/fasth3/data/t789; PY=python_env/bin/python
say() { echo "[judge789 $(TZ=America/Los_Angeles date '+%H:%M PST')] $*"; }
rm -f $D/judge.done
ARMS="1 2 6 7 2s23 6s23"  # the 8-forward arms beside k=0, as the driver tags their clips
until [ -f $D/exa.submitted ]; do sleep 60; done
post=
while read -r tag run <&3; do
  [ -n "$run" ] || continue
  n=0
  while :; do
    $X status $run > $D/status-$tag.txt 2>&1 < /dev/null; s=$?
    m=$(grep -c '^JOB_RC=' $D/status-$tag.txt)  # one line per ended Slurm job of the run: progress for o93
    [ "$m" -gt "$n" ] && { n=$m; $PWD/tt-project/harness/bin/ttp progress report result --key "$run-job$m" \
      "$tag: Slurm job $m of run $run ended ($(grep '^JOB_RC=' $D/status-$tag.txt | tail -1))" > /dev/null 2>&1; }
    [ $s = 0 ] && break
    sleep 120
  done
  say "$tag $run ended: $(grep -E 'RUN_RC|NO_RUN|DRIVER_GONE' $D/status-$tag.txt | tail -1)"
  $X fetch $run > $D/fetch-$tag.log 2>&1 < /dev/null || say "$tag fetch failed: $(tail -1 $D/fetch-$tag.log)"
  F=/home/smarton/fasth3/data/exabox/$run
  $PY $T/rows789.py $F/out/*/results.jsonl > $D/rows-$tag.txt 2>&1 || say "$tag rows failed"
  say "$tag rows: $D/rows-$tag.txt ($(grep -c '^-- f' $D/rows-$tag.txt) cells)"
  if [ $tag = a158 ]; then
    for k in 0 $ARMS; do
      mkdir -p $D/out/eros8_f158_dense_k$k
      for s in 0 1 2 3 4; do for e in mp4 audio.npy; do
        f=$F/out/f158_dense/t2v_fox_f8_k${k}_s$s.$e; [ -s $f ] && ln -sfn $f $D/out/eros8_f158_dense_k$k/t2v_fox_s$s.$e
      done; done
    done
    ARMS="$ARMS" PAR=2 bash $T/post789.sh > $D/post789.log 2>&1 < /dev/null & post=$!
  fi
done 3< $D/exa.runs
[ -z "$post" ] || { wait $post; say "post789 rc=$? $(tail -1 $D/post789.log)"; }
date -u "+%F %T UTC" > $D/judge.done; say "done"
