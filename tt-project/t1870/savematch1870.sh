#!/bin/bash
# task 1870: copy what the matched forward on yyz2-d26u08 has saved so far into the data folder here and check the
# hashes against the box (read-only on the box; a rerun is safe). Exit 75: the box did not answer or a copy did not end.
set -u
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp
P=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/match-R
BOX=yyz2-d26u08; O=/home/smarton/fasth3-t1870/ref-match-R-s42; RS="ssh -o BatchMode=yes -o ConnectTimeout=15"
mkdir -p $P
timeout 1500 $TTP copy -- rsync -a --partial --timeout=120 -e "$RS" $BOX:$O/ $P/ || exit 75
timeout 100 $RS $BOX "cd $O && sha256sum *.json *.pt node" > $P/box-saved.sha256.tmp || exit 75
mv $P/box-saved.sha256.tmp $P/box-saved.sha256
(cd $P && sha256sum -c --quiet box-saved.sha256) && echo "SAVED ok: $(wc -l < $P/box-saved.sha256) files at $(TZ=America/Los_Angeles date '+%H:%M:%S %Z')"
