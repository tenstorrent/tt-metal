#!/bin/bash
# stage-r3.sh: task 1868, R3: put task 1856's patched tree (hard links against the lane's tip tree), its inputs and its
# job script back on yyz2-d30u08 from /home/smarton/fasth3/data/t1856/stage, check the hashes, write the 20-token plan.
T=/mnt/raid/smarton/fasth3-d30u08; S=/home/smarton/fasth3/data/t1856/stage; B=yyz2-d30u08; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a -c --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
set -e
$SSH $B "mkdir -p $T/t1856 $T/in $T/bin"
"${RS[@]}" --link-dest=$T/tree-bd5ff4ccf50e $S/tree-bd5ff4ccf50e/ $B:$T/t1856/tree-bd5ff4ccf50e/
"${RS[@]}" $S/in/t1856 $B:$T/in/
"${RS[@]}" $S/bin/job1856.sh $B:$T/bin/
head -n 13 $S/here.sha256 | $SSH $B "cd $T && sha256sum -c --quiet -"
tail -n 3 $S/here.sha256 | $SSH $B "cd $T/t1856/tree-bd5ff4ccf50e && sha256sum -c --quiet -"
echo "card ref2va card manfl-10-f2r2-2p-va-s42-at,manfl-10-f2r2-2p-va-s43-at,manfl-10-f2r2-2p-vb-s43-at,manfl-10-f2r2-2p-vb-s44-at,manfl-10-f2r2-2p-vb-s44-qwom-at,manfl-10-f2r2-2p-va-s42-ah,manfl-10-f2r2-2p-va-s43-ah,manfl-10-f2r2-2p-vb-s43-ah,manfl-10-f2r2-2p-vb-s44-ah,manfl-10-f2r2-2p-vb-s44-qwom-ah,ex2fl-10-f2r2-2p-vb-s52-ah,ex2fl-10-f2r2-2p-vb-s53-ah,ex2fl-10-f2r2-2p-va-s53-ah,ex2fl-10-f2r2-2p-va-s54-ah,ex2fl-10-f2r2-2p-va-s54-qman-ah,ex2fl-10-f2r2-2p-vb-s52-at,ex2fl-10-f2r2-2p-vb-s53-at,ex2fl-10-f2r2-2p-va-s53-at,ex2fl-10-f2r2-2p-va-s54-at,ex2fl-10-f2r2-2p-va-s54-qman-at" | $SSH $B "cat > $T/in/t1856/r3.procs.new && mv $T/in/t1856/r3.procs.new $T/in/t1856/r3.procs"
touch /home/smarton/fasth3/data/t1868/r3.staged
echo "R3 staged $(date +%T)"
