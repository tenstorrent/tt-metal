#!/bin/bash
# Task 2088: task 2082's sound2082.sh with this task's names: the listening copies are hf8-split-<arm>-s<seed>-raw.wav,
# the reader folder on yyz2-c31u02 is this task's own (change ledger entry in ../NOTES.md), and a second pass gives the
# seconds, likeness and pitch of each spoken line for the arms whose lines are not job 432's (lines2088.py).
# The reader (read2073.py, task 2073's copy, unchanged) runs on yyz2-c31u02, CPU only, 8 threads, nice 19; signal rows
# (sig2073.py) on blx04 through fasth3-cpu; then the 17-frame rows (task 2080's phase17.py) and the table.
# Usage: sound2088.sh <job folder name: s4> <file prefix: hf8-swap>
# Rows: /home/smarton/fasth3/data/t2080/sound/t2082/<name>/ROWS.txt. No device use. One process at a time.
set -u
NAME=${1:?job folder name}; PRE=${2:?file prefix}
ROOT=/home/smarton/fasth3/tt-metal
K=$ROOT/tt-project/worktrees/t2073/tt-project/t2073   # task 2073's kit, read only
P=/home/smarton/fasth3/private/t2073-flash-sound       # listening copies go to $P/listen
J=/home/smarton/fasth3/data/t2082/out/$NAME
O=/home/smarton/fasth3/data/t2080/sound/t2082/$NAME
H=yyz2-c31u02; T=/mnt/raid/smarton/fasth3-t1735; RR=$T/t2088
SSH="-o BatchMode=yes -o ConnectTimeout=60 -o ServerAliveInterval=15"
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu; PY=$ROOT/python_env/bin/python
HERE=$ROOT/tt-project/t2082/scratch
mkdir -p $O/stage || exit 2
exec 9> $O/.lock; flock -n 9 || { echo "another sound2088.sh $NAME is running"; exit 5; }
rows=rows-$NAME.jsonl

specs=(); sigs=(); labels=(); fl=()
for w in $J/sound/$PRE-*-raw.wav; do
  [ -s "$w" ] || continue
  lab=$(basename $w -raw.wav)
  a=$(stat -c %s $w); sleep 1; [ "$a" = "$(stat -c %s $w)" ] || { echo "$lab: still being written"; continue; }
  L=$P/listen/hf8-split-${lab#$PRE-}-raw.wav
  cmp -s $w $L || cp $w $L || exit 2
  cmp $w $L || exit 2
  [ -s $O/stage/$lab.flac ] && [ $O/stage/$lab.flac -nt $w ] || $CPU ffmpeg -v error -y -i $w -c:a flac $O/stage/$lab.flac || exit 2
  specs+=("$lab=$RR/in/$lab.flac"); sigs+=("$lab=$w"); labels+=($lab); fl+=($O/stage/$lab.flac)
done
[ ${#labels[@]} -gt 0 ] || { echo "no clip to read"; exit 0; }
echo "clips: ${labels[*]}"

# 17-frame rows on the raw frames of every clip of the job (blx04, one process, fasth3-cpu)
: > $O/phase17.txt.tmp
for y in $J/frames/$PRE-*.yuv; do
  [ -s "$y" ] || continue
  echo "== $(basename $y .yuv)" >> $O/phase17.txt.tmp
  $CPU $PY $ROOT/tt-project/t2080/scratch/phase17.py --brief $y >> $O/phase17.txt.tmp 2>&1 || echo "phase17 FAILED" >> $O/phase17.txt.tmp
done
mv $O/phase17.txt.tmp $O/phase17.txt; echo "PHASE17 DONE $(date +%H:%M:%S)"

ssh $SSH $H "mkdir -p $RR/in" || { echo "HOST UNREACHABLE"; exit 3; }
timeout 900 rsync --partial --inplace -e "ssh $SSH" "${fl[@]}" $H:$RR/in/ || { echo "COPY FAILED rc=$?"; exit 3; }
echo "COPY DONE $(date +%H:%M:%S)"
want_r=b36a8bd39ea017f83c483fa20104db7150543ac7ccecd186a9acea76c46da07a; want_v=$(sha256sum /home/smarton/fasth3/data/flash-fl-voice-packet/fixture/voice.wav | cut -c1-64)
ssh $SSH $H "cd $RR || exit 2
  [ \$(sha256sum $T/t2073/read2073.py | cut -c1-64) = $want_r ] || { echo 'READER DIFFERS from the copy task 2073 ran'; exit 6; }
  [ \$(sha256sum $T/t2073/in/voice.wav | cut -c1-64) = $want_v ] || { echo 'voice.wav DIFFERS from job 432 fixture'; exit 6; }
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 flock $RR/.lock nice -n 19 $T/venv/bin/python -I $T/t2073/read2073.py $T $T/t2073/in/voice.wav $RR/$rows ${specs[*]} >> $RR/read-${rows%.jsonl}.log 2>&1
  echo \"reader rc=\$? rows \$(wc -l < $RR/$rows)\"; echo \"no-second-recognizer lines: \$(grep -c 'no second recognizer' $RR/read-${rows%.jsonl}.log)\"; true"
echo "READ rc=$? $(date +%H:%M:%S)"
timeout 120 scp $SSH $H:$RR/$rows $O/$rows || exit 4
timeout 60 scp $SSH $H:$RR/read-${rows%.jsonl}.log $O/ || true

$CPU $PY $K/sig2073.py $O/sig "${sigs[@]}" > $O/sig.log 2>&1 || { echo "SIG FAILED"; tail -3 $O/sig.log; exit 7; }
$PY -I $HERE/rows2082.py $O/$rows $O/sig/rows-signal.json $O/phase17.txt $J/rows.jsonl > $O/ROWS.txt || exit 8
echo "ROWS $O/ROWS.txt ($(wc -l < $O/$rows) clips read)"

# Second pass: each line's seconds, likeness and pitch with the arm's own two lines (a failure here loses only these rows).
sp2=(); for s in "${specs[@]}"; do case $s in *-Q4-s*|*-R1-s*|*-R1m-s*|*-R2-s*|*-R3-s*) sp2+=("$s") ;; esac; done
[ ${#sp2[@]} -gt 0 ] || exit 0
timeout 60 scp $SSH $ROOT/tt-project/t2088/scratch/lines2088.py $H:$RR/ || { echo "LINES COPY FAILED"; exit 0; }
ssh $SSH $H "cd $RR || exit 2
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 flock $RR/.lock nice -n 19 $T/venv/bin/python -I $RR/lines2088.py $T $T/t2073/in/voice.wav $RR/rows-$NAME-lines.jsonl ${sp2[*]} >> $RR/read-rows-$NAME-lines.log 2>&1
  echo \"lines rc=\$? rows \$(wc -l < $RR/rows-$NAME-lines.jsonl)\"; true"
timeout 120 scp $SSH $H:$RR/rows-$NAME-lines.jsonl $O/ || echo "LINES ROWS NOT COPIED"
echo "LINES $O/rows-$NAME-lines.jsonl $(date +%H:%M:%S)"
exit 0
