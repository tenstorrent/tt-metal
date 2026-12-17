#!/bin/bash
# Task 2063: the words rows of task 2062's single clips (job j1): task 2047's reader (faster-whisper, CPU) over the
# 12 sound tracks on yyz2-c31u02, host CPUs only (8 threads, nice 19). tt-project/t2062/words2062.sh with two changes:
# 12 tracks (the e31cs tracks are byte-equal to fast31a's) and an end time, so nothing of ours runs on that box's host
# cores in a window of tt-buddy's broker work. A rerun goes on from the rows it has.
#   ttp detach t2063-words -- bash tt-project/t2063/words.sh <end epoch>
set -u
ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t2062; O=$D/out/j1; B=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; Q=$R/t2062
END=$1
LINE="Stop it, you're gonna make me... no, I'm already blushing!"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
left() { echo $(( END - $(date +%s) )); }
rc=9; rm -f $D/words.done; trap 'echo $rc > $D/words.done' EXIT
specs=; files=
for a in srv fast31a e41 e51; do for s in 42 43 44; do
  specs="$specs $a-s$s=$Q/in/audio-$a-s$s.npy"; files="$files $O/audio-$a-s$s.npy"
done; done
[ "$(left)" -gt 120 ] || { echo "words: under 2 min to the end time: not started"; rc=75; exit 75; }
$TTP lock --cpu $B -- bash -c "$SSH $B 'mkdir -p $Q/in' && timeout $(left) rsync -a -e '$SSH' $files $B:$Q/in/" || { rc=3; exit 3; }
[ "$(left)" -gt 60 ] || { echo "words: under 1 min to the end time after the copy: reader not started"; rc=75; exit 75; }
$TTP lock --cpu $B -- $SSH $B "cd $Q && T2003_LINE=\"$LINE\" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 timeout -k 5 $(left) nice -n 19 $R/venv/bin/python -I $R/t2047/read2047.py $R $R/t2037/in/voice.wav $Q/words-j1.jsonl $specs >> $Q/words-j1.log 2>&1; echo reader rc \$?; grep -c . $Q/words-j1.jsonl"
r=$?
mkdir -p $D/read
$TTP lock --cpu $B -- rsync -a -e "$SSH" $B:$Q/words-j1.jsonl $B:$Q/words-j1.log $D/read/ || { rc=4; exit 4; }
n=$(grep -c . $D/read/words-j1.jsonl)
echo "words: reader ssh rc $r, $n of 12 rows in $D/read/words-j1.jsonl"
[ "$n" = 12 ] && rc=0 || rc=5
exit $rc
