#!/bin/bash
# post1006.sh <sha12>: the model-free steps after the A/B job, folded into the wait (#750): waits for the chain's end
# marker, then scores the clips (fasth3-score --list; VBench fast rows and motion_smoothness, def/sol/full x seeds 0-4)
# beside the CPU part of the verdict (verdict1006.sh: timing tables, sheet images, audio, background rows), then the
# VBench table and the page. Nothing is judged here: the worker reads the tables and the images.
# Launch: ttp detach post1006 --idle-ok "waits on the blx04 broker and exabox Slurm jobs" -- bash tt-project/t1006/post1006.sh <sha12>
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1006; D=/home/smarton/fasth3/data/t1006; O=$D/out/${1:?sha12}-ab
until [ -s $T/chain1006ab.done ]; do sleep 30; done
if [ "$(cat $T/chain1006ab.done)" != 0 ] || [ ! -e $O/done ]; then
  echo "post1006: the A/B job did not end clean ($(tail -1 $T/chain1006ab.results 2>/dev/null)): nothing scored"; exit 3
fi
python3 $T/vbsum1006.py $D --list $O > $D/vb.list
echo "post1006: $(wc -l < $D/vb.list) score rows $(TZ=America/Los_Angeles date '+%H:%M PST')"
$R/tt-project/harness/bin/fasth3-score --list $D/vb.list > $D/vb.score.log 2>&1 & sp=$!
bash $T/verdict1006.sh $O; v=$?
wait $sp; s=$?
python3 $T/vbsum1006.py $D; python3 $T/sheet1006.py html
$R/tt-project/harness/bin/ttp progress report result --key t1006-verdict-inputs "t1006: tables, sheet images, audio, background rows (rc $v) and VBench (rc $s) written under $D and /home/smarton/fasth3/private/t1006-sol-fullres" || true
echo "post1006 finished verdict=$v score=$s $(TZ=America/Los_Angeles date '+%H:%M PST')"
[ $v = 0 ] && [ $s = 0 ]
