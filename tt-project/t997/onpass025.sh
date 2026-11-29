#!/bin/bash
# t997 on-pass step of the run-3601 hand-off (mechanical, safe to run twice): land the Mystic 0.25 hash add with
# land025.sh, and write the Turbo job's default-path proof if chain997t is over. Always exits 0: the wake reads
# land025.rc and land025.out (land025.sh's exit codes are in its head) and land-proof-f73bfddb1022.txt.
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t997; R=/home/smarton/fasth3/data/t979
bash $D/land025.sh > $D/land025.out.new 2>&1; rc=$?
echo "$rc $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')" > $D/land025.rc; mv $D/land025.out.new $D/land025.out
tail -3 $D/land025.out
if [ -e $D/chain997t.done ] && [ -d $R/out-land-f73bfddb1022 ]; then
  python3 -I $D/proof997.py $R/out-land-f73bfddb1022 turbo-r2v-10s-4=sol turbo-r2v-6s-4=sol > $R/land-proof-f73bfddb1022.txt.new 2>&1
  echo "proof997 rc $?" >> $R/land-proof-f73bfddb1022.txt.new; mv $R/land-proof-f73bfddb1022.txt.new $R/land-proof-f73bfddb1022.txt
  tail -2 $R/land-proof-f73bfddb1022.txt
fi
exit 0
