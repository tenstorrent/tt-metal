#!/bin/bash
# post1519.sh: after chain1519 ends, the measures on every clip, the VBench rows and the table (no device, no model).
set -o pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
D=tt-project/t1519; X=/home/smarton/fasth3/private/erosmax-colour/t1519
until [ -e $D/chain1519.done ]; do sleep 30; done
echo "chain rc $(cat $D/chain1519.done)"; cat $D/chain1519.results
bash $D/read1519.sh all; echo "read rc $?"
tt-project/harness/bin/fasth3-score --list $X/score.list; s=$?; echo "score rc $s"
bash $D/read1519.sh table; echo "table rc $?"
exit $s
