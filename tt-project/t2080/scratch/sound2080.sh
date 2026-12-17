#!/bin/bash
# Task 2080: sound read of the HyperFlow 8 clips of job 432's exact request with task 2073's reader and measures,
# run where task 2073 ran them: the reader (read2073.py, unchanged, task 2073's copy) on yyz2-c31u02, CPU only,
# 8 threads, nice 19, in a folder of our own; signal rows (sig2073.py) on blx04 through fasth3-cpu.
# Usage: sound2080.sh         read every hf8-s42/43/44 raw wav that exists (missing seeds skipped, read seeds not re-read)
#        sound2080.sh test    dry test on task 1785's served HyperFlow 8 seed 42 clip, into sound/test/
# Rows: /home/smarton/fasth3/data/t2080/sound/rowsA-sound.txt. No device use. One process at a time.
set -u
ROOT=/home/smarton/fasth3/tt-metal
K=$ROOT/tt-project/worktrees/t2073/tt-project/t2073   # task 2073's kit, read only
P=/home/smarton/fasth3/private/t2073-flash-sound       # task 2073's records, read only but for listen/hf8-j432-s4?-raw.wav
IN=/home/smarton/fasth3/data/t2080/out/hf/sound
O=/home/smarton/fasth3/data/t2080/sound
H=yyz2-c31u02; T=/mnt/raid/smarton/fasth3-t1735; RR=$T/t2080   # RR: ledger entry of task 2080
SSH="-o BatchMode=yes -o ConnectTimeout=60 -o ServerAliveInterval=15"
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu; PY=$ROOT/python_env/bin/python
mode=${1:-read}
mkdir -p $O/stage $O/test || exit 2
exec 9> $O/.lock; flock -n 9 || { echo "another sound2080.sh is running"; exit 5; }

specs=(); sigs=(); labels=()
if [ "$mode" = test ]; then
  D=$O/test; rows=rows-test.jsonl
  w=$P/listen/hf8-voice-s42-raw.wav; lab=hf8-voice-s42
  $CPU ffmpeg -v error -y -i $w -c:a flac $O/stage/test-$lab.flac || exit 2
  specs+=("$lab=$RR/in/test-$lab.flac"); sigs+=("$lab=$w"); labels+=($lab)
else
  D=$O; rows=rows-hf8-j432req.jsonl
  for s in 42 43 44; do
    w=$IN/hf8-s$s-raw.wav; lab=hf8-j432-s$s
    [ -s $w ] || { echo "seed $s: not there yet ($w)"; continue; }
    a=$(stat -c %s $w); sleep 2; [ "$a" = "$(stat -c %s $w)" ] || { echo "seed $s: still being written"; continue; }
    L=$P/listen/$lab-raw.wav
    cmp -s $w $L || cp $w $L || exit 2
    cmp $w $L || exit 2
    [ -s $O/stage/$lab.flac ] && [ $O/stage/$lab.flac -nt $w ] || $CPU ffmpeg -v error -y -i $w -c:a flac $O/stage/$lab.flac || exit 2
    specs+=("$lab=$RR/in/$lab.flac"); sigs+=("$lab=$w"); labels+=($lab)
  done
fi
[ ${#labels[@]} -gt 0 ] || { echo "no clip to read"; exit 0; }
echo "clips: ${labels[*]}"

# the reader host: flac copies (lossless), task 2073's own read2073.py and voice.wav, the command of its run2073.sh
ssh $SSH $H "mkdir -p $RR/in" || { echo "HOST UNREACHABLE"; exit 3; }
fl=(); for l in "${labels[@]}"; do [ "$mode" = test ] && fl+=($O/stage/test-$l.flac) || fl+=($O/stage/$l.flac); done
timeout 900 rsync --partial --inplace -e "ssh $SSH" "${fl[@]}" $H:$RR/in/ || { echo "COPY FAILED rc=$?"; exit 3; }
echo "COPY DONE $(date +%H:%M:%S)"
# the host's read2073.py is the copy task 2073 ran (sha below); the kit's committed copy differs in layout only (same AST, checked 12-17)
want_r=b36a8bd39ea017f83c483fa20104db7150543ac7ccecd186a9acea76c46da07a; want_v=$(sha256sum /home/smarton/fasth3/data/flash-fl-voice-packet/fixture/voice.wav | cut -c1-64)
ssh $SSH $H "cd $RR || exit 2
  [ \$(sha256sum $T/t2073/read2073.py | cut -c1-64) = $want_r ] || { echo 'READER DIFFERS from the copy task 2073 ran'; exit 6; }
  [ \$(sha256sum $T/t2073/in/voice.wav | cut -c1-64) = $want_v ] || { echo 'voice.wav DIFFERS from job 432 fixture'; exit 6; }
  [ $mode = test ] && rm -f $RR/$rows
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 flock $RR/.lock nice -n 19 $T/venv/bin/python -I $T/t2073/read2073.py $T $T/t2073/in/voice.wav $RR/$rows ${specs[*]} >> $RR/read-${rows%.jsonl}.log 2>&1
  echo \"reader rc=\$? rows \$(wc -l < $RR/$rows)\"; echo \"no-second-recognizer lines: \$(grep -c 'no second recognizer' $RR/read-${rows%.jsonl}.log)\"; true"
echo "READ rc=$? $(date +%H:%M:%S)"
timeout 120 scp $SSH $H:$RR/$rows $D/$rows || exit 4
timeout 60 scp $SSH $H:$RR/read-${rows%.jsonl}.log $D/ || true

# signal rows on blx04 (LUFS, samples at full scale, left against right), task 2073's sig2073.py unchanged
$CPU $PY $K/sig2073.py $D/sig "${sigs[@]}" > $D/sig.log 2>&1 || { echo "SIG FAILED"; tail -3 $D/sig.log; exit 7; }
grep -v -e Warning -e log10 $D/sig.log

if [ "$mode" = test ]; then
  $PY -I $ROOT/tt-project/t2080/scratch/cmp2080.py $D/$rows $P/rows-words-hf8-j432ref.jsonl $D/sig/rows-signal.json $P/hf8/rows-signal.json hf8-voice-s42
else
  $PY -I $ROOT/tt-project/t2080/scratch/rows2080.py $D/$rows $D/sig/rows-signal.json $P/ROWS-hf8.md $O/rowsA-sound.txt
  echo "ROWS $O/rowsA-sound.txt ($(wc -l < $D/$rows) of 3 seeds)"
fi
