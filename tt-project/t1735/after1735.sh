#!/bin/bash
# Task 1735: after each broker job of a label, copy its rows and raw sound to the CPU host and start the measures there
# (one at a time per label, nice 19); bring back the measures made so far. CPU host only; nothing of this runs on blx04.
L=${1:?label}; Q=/home/smarton/fasth3/data/t1735; R=/mnt/raid/smarton/fasth3-t1735; H=yyz2-c31u02
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
[ -d $Q/out/$L/wav ] || { echo "$L: no sound yet"; exit 0; }
$S $H "mkdir -p $R/clips/$L/wav $R/clips/$L/rt" || exit 1
rsync -a -e "$S" $Q/out/$L/wav/ $H:$R/clips/$L/wav/ || exit 1
[ -d $Q/out/$L/rt ] && rsync -a -e "$S" $Q/out/$L/rt/ $H:$R/clips/$L/rt/
rsync -a -e "$S" $Q/out/$L/results.jsonl $H:$R/clips/$L/
$S $H "cd $R/work && export HF_HUB_OFFLINE=1 && { [ ! -d $R/clips/$L/rt ] || flock -n $R/work/measure-$L.lock nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py anchors $R/set $R/dl-ecapa $R/work $R/work/anchors-$L.json $R/clips/$L/rt > $R/work/anchors-$L.log 2>&1; } ; flock -n $R/work/measure-$L.lock nohup nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $R/work $R/clips/$L $R/work/measures-$L.jsonl >> $R/work/measure-$L.log 2>&1 < /dev/null &"
sleep 2
# measures made so far, of every label (a job's own measures are ready only by a later call)
for X in lx-ref lx-fl eros-ref eros-fl lx-tag eros-tag eros-w2 lx-w; do
  [ -d $Q/out/$X ] && rsync -a -e "$S" $H:$R/work/measures-$X.jsonl $H:$R/work/anchors-$X.json $H:$R/work/anchors.json $Q/out/$X/ 2>/dev/null
done
echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $L: copied $(ls $Q/out/$L/wav | wc -l) tracks, measures $(cat $Q/out/$L/measures-$L.jsonl 2>/dev/null | wc -l)"
# the verdict table by the rule, made again after every job (tiny JSON work); judge.md is what the next wake reads
J() { [ -s $Q/out/$2/results.jsonl ] || return 0; nice -n 19 python3 -I $Q/cpu/judge1735.py "$1" $Q/out/$2 "$3" $(case $2 in eros-*) echo yyz2-d35u02;; *) echo blx04;; esac) $Q/out/$2/judge.json > $Q/out/$2/judge.md.new 2>> $Q/after.log && mv $Q/out/$2/judge.md.new $Q/out/$2/judge.md; }
J "LightX2V ref2v, 4 forwards" lx-ref $Q/out/lx-fl
J "ErosMax with references (v1t), 6 forwards" eros-ref $Q/out/eros-fl
J "ErosMax with references (v1t), 6 forwards, woman scene W (woman pictures, rule item 5 alone)" eros-w2 -
J "LightX2V ref2v, 4 forwards, prompt with the guide's voice tag" lx-tag -
J "ErosMax with references (v1t), 6 forwards, prompt with the guide's voice tag" eros-tag -
N=$(cat $Q/out/$L/measures-$L.jsonl 2>/dev/null | wc -l); C=$(grep -c '"total_s"' $Q/out/$L/results.jsonl 2>/dev/null)
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp progress report result --key "$L-$C-$N" "task 1735 $L on blx04: $C clip rows, $N tracks measured; $(grep -h '^SUMMARY' $Q/out/*/judge.md 2>/dev/null | cut -c1-500 | tr '\n' ' ')" >> $Q/after.log 2>&1
exit 0
