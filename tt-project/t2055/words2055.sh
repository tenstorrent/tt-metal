#!/bin/bash
# Task 2055: the words line (PASS-LINES.md, added lines): task 2047's reader (faster-whisper, CPU) over the 12 sound
# tracks of job j1 on yyz2-c31u02, CPU only (8 threads, nice 19). Likeness columns are not used (no reference voice in
# this request; the reader wants a wav, task 2037's is passed). A rerun goes on from the rows it has.
#   ttp detach t2055-words -- bash tt-project/t2055/words2055.sh
set -u
ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t2055; O=$D/out/j1; B=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; Q=$R/t2055
LINE="Stop it, you're gonna make me... no, I'm already blushing!"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
rc=9; rm -f $D/words.done; trap 'echo $rc > $D/words.done' EXIT
specs=
for a in srv fast31a fast32a fast32r; do for s in 42 43 44; do specs="$specs $a-s$s=$Q/in/audio-$a-s$s.npy"; done; done
$TTP lock --cpu $B -- bash -c "$SSH $B 'mkdir -p $Q/in' && rsync -a -e '$SSH' $O/audio-*.npy $B:$Q/in/" || { rc=3; exit 3; }
$TTP lock --cpu $B -- $SSH $B "cd $Q && T2003_LINE=\"$LINE\" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 nice -n 19 $R/venv/bin/python -I $R/t2047/read2047.py $R $R/t2037/in/voice.wav $Q/words-j1.jsonl $specs >> $Q/words-j1.log 2>&1; echo reader rc \$?; grep -c . $Q/words-j1.jsonl"
r=$?
$TTP lock --cpu $B -- rsync -a -e "$SSH" $B:$Q/words-j1.jsonl $B:$Q/words-j1.log $D/read/ || { rc=4; exit 4; }
n=$(grep -c . $D/read/words-j1.jsonl)
echo "words2055: reader ssh rc $r, $n of 12 rows in $D/read/words-j1.jsonl"
[ "$n" = 12 ] && rc=0 || rc=5
exit $rc
