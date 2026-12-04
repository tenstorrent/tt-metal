#!/bin/bash
# go1297.sh <tree sha12>: task #1297's blx04 chains, one after another (the task's cap is 4 jobs over all of them).
#   c1297seq     plan seq: serving's own calls, both switches each way, and the reference clip's fresh-load twin.
#   c1297tree    plan tree: the tree's two device tests.
#   c1297refill  plan refill: the task switch once more with sulphur's refill, only after seq ended clean (it runs
#                the same driver) and while the cap has a job left.
# Each chain leaves its exit code in <name>.done and its rows in <name>.results; go1297.done is written last.
D=/home/smarton/fasth3/tt-metal/tt-project/t1297
TREE=${1:?tree sha12}
rm -f $D/go1297.done
bash $D/chain1297.sh c1297seq seq seq $TREE 2
bash $D/chain1297.sh c1297tree tree tree $TREE 2
if [ "$(cat $D/c1297seq.done 2>/dev/null)" = 0 ]; then
  bash $D/chain1297.sh c1297refill refill refill $TREE 1
else
  echo "refill not run: the seq chain ended $(cat $D/c1297seq.done 2>/dev/null)" > $D/c1297refill.results
fi
echo "seq=$(cat $D/c1297seq.done 2>/dev/null) tree=$(cat $D/c1297tree.done 2>/dev/null) refill=$(cat $D/c1297refill.done 2>/dev/null)" > $D/go1297.done
