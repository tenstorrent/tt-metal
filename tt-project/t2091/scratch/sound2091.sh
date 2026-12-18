#!/bin/bash
# Task 2091: sound read of one job's raw wavs with task 2073's reader and measures (the pattern of
# ../t2080/scratch/sound2080.sh): the reader (read2073.py, task 2073's copy, unchanged) on yyz2-c31u02, CPU only,
# 8 threads, nice 19, in this task's own folder (its own change ledger entry); signal rows (sig2073.py) on blx04 through
# fasth3-cpu. Then the 17-frame rows of the same clips (task 2080's phase17.py) and the table.
# Usage: sound2091.sh <job folder name: t> <file prefix or glob, e.g. 'flash-word-[JK]'> [<tag of the rows folder>]
# Rows: /home/smarton/fasth3/data/t2091/sound/<name>/ROWS.txt. No device use. One process at a time.
set -u
NAME=${1:?job folder name}; PRE=${2:?file prefix or glob}; TAG=${3:-$NAME}
ROOT=/home/smarton/fasth3/tt-metal
K=$ROOT/tt-project/t2091/scratch   # sig2073.py recovered from git 06ada7b04459
P=/home/smarton/fasth3/private/t2073-flash-sound       # listening copies go to $P/listen
J=/home/smarton/fasth3/data/t2091/out/$NAME
O=/home/smarton/fasth3/data/t2091/sound/$TAG
H=yyz2-c31u02; T=/mnt/raid/smarton/fasth3-t1735; RR=$T/t2091
SSH="-o BatchMode=yes -o ConnectTimeout=60 -o ServerAliveInterval=15"
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu; PY=$ROOT/python_env/bin/python
HERE=$K
mkdir -p $O/stage || exit 2
exec 9> $O/.lock; flock -n 9 || { echo "another sound2091.sh $NAME is running"; exit 5; }
rows=rows-$TAG.jsonl

specs=(); sigs=(); labels=(); fl=()
for w in $J/sound/$PRE-*-raw.wav; do
  [ -s "$w" ] || continue
  lab=$(basename $w -raw.wav)
  a=$(stat -c %s $w); sleep 1; [ "$a" = "$(stat -c %s $w)" ] || { echo "$lab: still being written"; continue; }
  L=$P/listen/$lab-raw.wav
  cmp -s $w $L || cp $w $L || exit 2
  cmp $w $L || exit 2
  [ -s $O/stage/$lab.flac ] && [ $O/stage/$lab.flac -nt $w ] || $CPU ffmpeg -v error -y -i $w -c:a flac $O/stage/$lab.flac || exit 2
  specs+=("$lab=$RR/in/$lab.flac"); sigs+=("$lab=$w"); labels+=($lab); fl+=($O/stage/$lab.flac)
done
[ ${#labels[@]} -gt 0 ] || { echo "no clip to read"; exit 0; }
echo "clips: ${labels[*]}"

# 17-frame rows on the raw frames of every clip of the job (blx04, one process, fasth3-cpu)
: > $O/phase17.txt.tmp
for y in /nonexistent/$J/frames/$PRE-*.yuv; do  # NO17=1: no 17-frame rows (not asked for in task 2091)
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
want_b=9cf79fff52dd11ff16f3905a753de1bd9dcff09f86b18e2c939f745c543a8788
scp $SSH /home/smarton/fasth3/data/t2091/in/voiceB.wav $H:$RR/voiceB.wav || exit 3
rowsB=rows-$TAG-B.jsonl
ssh $SSH $H "cd $RR || exit 2
  [ \$(sha256sum $RR/voiceB.wav | cut -c1-64) = $want_b ] || { echo 'voiceB.wav DIFFERS'; exit 6; }
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 flock $RR/.lock nice -n 19 $T/venv/bin/python -I $T/t2073/read2073.py $T $RR/voiceB.wav $RR/$rowsB ${specs[*]} >> $RR/read-${rowsB%.jsonl}.log 2>&1
  echo \"reader B rc=\$? rows \$(wc -l < $RR/$rowsB)\"; true"
echo "READ B rc=$? $(date +%H:%M:%S)"
timeout 120 scp $SSH $H:$RR/$rowsB $O/$rowsB || exit 4
timeout 120 scp $SSH $H:$RR/$rows $O/$rows || exit 4
timeout 60 scp $SSH $H:$RR/read-${rows%.jsonl}.log $O/ || true

$CPU $PY $K/sig2073.py $O/sig "${sigs[@]}" > $O/sig.log 2>&1 || { echo "SIG FAILED"; tail -3 $O/sig.log; exit 7; }
$PY -I $HERE/rows2091.py $O/$rows $O/$rowsB $O/sig/rows-signal.json $O/phase17.txt $J/rows.jsonl > $O/ROWS.txt || exit 8
echo "ROWS $O/ROWS.txt ($(wc -l < $O/$rows) clips read)"
