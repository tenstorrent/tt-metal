#!/bin/bash
# task 1870: after the matched forward on yyz2-d26u08 ended: pull its small files and the saved forward, hash them, and
# recompute the rows here from the saved forward and the dump (vermatch1870.py, CPU, through fasth3-cpu). Read-only on
# the box. Exit 75: the box did not answer or a copy did not end; 3: the job left matched-abort.json (pulled).
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1870; TTP=$R/tt-project/harness/bin/ttp
P=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/match-R; D=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/job-dump/p1/dump
BOX=yyz2-d26u08; O=/home/smarton/fasth3-t1870/ref-match-R-s42; RS="ssh -o BatchMode=yes -o ConnectTimeout=15"
mkdir -p $P
timeout 280 $TTP copy -- rsync -a --partial --timeout=120 -e "$RS" --include 'matched*.json' --include 'run.log' --include 'progress.jsonl' \
  --include 'node' --include 'matched-forward00.pt' --exclude '*' $BOX:$O/ $P/ || exit 75
timeout 60 $RS $BOX "cd $O && sha256sum matched*.json matched-forward00.pt 2>/dev/null; tail -n 5 /home/smarton/fasth3-t1870/guard-match-R.log 2>/dev/null" > $P/box.sha256.tmp || exit 75
mv $P/box.sha256.tmp $P/box.sha256
[ -s $P/matched-abort.json ] && { echo "ABORT: the guards stopped the matched forward: $(cut -c1-600 $P/matched-abort.json | tr '\n' ' ')"; exit 3; }
[ -s $P/matched-forward00.pt ] || { echo "STOP: no matched-forward00.pt on the box: $(tail -n 5 $P/run.log 2>/dev/null | cut -c1-300)"; exit 4; }
(cd $P && grep -E ' (matched.*\.json|matched-forward00\.pt)$' box.sha256 | sha256sum -c --quiet) || { echo "STOP: the pulled files do not hash as on the box"; exit 6; }
$R/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $C/vermatch1870.py $P $D > $P/rows-local.txt 2> $P/rows-local.err || { echo "STOP: vermatch1870.py failed: $(tail -n 3 $P/rows-local.err | cut -c1-300)"; exit 5; }
(cd $P && sha256sum matched*.json matched-forward00.pt rows-local.txt rows-local.json > SHA256SUMS)
tail -n 20 $P/rows-local.txt
