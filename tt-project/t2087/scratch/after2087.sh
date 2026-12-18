#!/bin/bash
# Task 2087: after job s3. Waits for the chain's done marker, then runs task 2082's sound read on the job's clips
# (reader on yyz2-c31u02's CPUs, change ledger #11669), the contact sheets (frames 0, 17, 120, 242 of each clip) and the
# listening copies under the names the spec asks (hf8-prompt-<arm>-s<seed>-raw.wav). No device use.
set -u
ROOT=/home/smarton/fasth3/tt-metal; K=/home/smarton/fasth3/data/t2082/kit; J=/home/smarton/fasth3/data/t2082/out/s3
O=/home/smarton/fasth3/data/t2080/sound/t2082/s3; P=/home/smarton/fasth3/private/t2073-flash-sound/listen
until [ -e $K/chain2082-s3.done ]; do sleep 10; done
echo "chain exit $(cat $K/chain2082-s3.done) $(date +%H:%M:%S)"
ls $J/sound/hf8-swap-*-raw.wav > /dev/null 2>&1 || { echo "NO CLIPS in $J/sound"; exit 3; }
bash $ROOT/tt-project/t2082/scratch/sound2082.sh s3 hf8-swap; rc=$?
echo "sound rc=$rc $(date +%H:%M:%S)"
$ROOT/tt-project/harness/bin/fasth3-cpu $ROOT/python_env/bin/python -I $ROOT/tt-project/t2082/scratch/look2082.py $J/frames $O/look hf8-swap || echo "LOOK FAILED"
for w in $J/sound/hf8-swap-*-raw.wav; do
  n=$(basename $w | sed 's/^hf8-swap-/hf8-prompt-/')
  cmp -s $w $P/$n || cp $w $P/$n; cmp $w $P/$n || exit 4
done
echo "COPIES $(ls $P/hf8-prompt-*-raw.wav | wc -l) $(date +%H:%M:%S)"
exit $rc
