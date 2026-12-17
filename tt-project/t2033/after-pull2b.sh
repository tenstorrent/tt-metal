#!/bin/bash
# t2033: j2 pulled and removed on the box (contents matched); read arms S and S8 (A clips from j1).
C=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2033/tt-project/t2033/chain2033.sh
bash $C j2 S
bash $C j2 S8
echo "after-pull2b done"
