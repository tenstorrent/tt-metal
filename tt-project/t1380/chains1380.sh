#!/bin/bash
# chains1380.sh: task #1380's two chains one after the other (one device job at a time on blx04's broker):
#   srv   arms tree and text on seeds 42, 43, 44 (one load, serving's matmul switches)
#   full  arm text on the same seeds with every matmul switch at full fidelity (its own load, its own job)
# The full chain starts only when the srv chain kept a clip (the driver is then proven). all.done is written last.
D=$(cd "$(dirname "$0")" && pwd); O=/home/smarton/fasth3/data/t1380/out
rm -f $D/all.done
bash $D/chain1380.sh srv srv ex4-10-tree-s42,ex4-10-text-s42,ex4-10-tree-s43,ex4-10-text-s43,ex4-10-tree-s44,ex4-10-text-s44 - 3 || true
if ls $O/srv/srv-ex4-10-*.json > /dev/null 2>&1; then
  bash $D/chain1380.sh full full ex4-10-text-s42,ex4-10-text-s43,ex4-10-text-s44 - 3 || true
else
  echo "srv kept no clip: the full chain is not started" >> $D/srv.log
fi
echo "srv=$(cat $D/srv.done 2>/dev/null) full=$(cat $D/full.done 2>/dev/null)" > $D/all.done
