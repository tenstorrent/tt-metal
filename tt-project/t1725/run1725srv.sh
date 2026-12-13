#!/bin/bash
# Task 1725, review 1724 finding 1 (4): the pair driver in the order serving meets the change. The traces are
# captured on a clip without sound; the next clip brings the process's first soundtrack, so on the head the
# time-sharded encoder's buffers are first allocated after the capture; then the twin without sound replays them.
# run1725srv.sh <label> <tree>   (the exit codes of run1722b.sh)
export T1722_PLAN=wanc-s42,a8-s42,anc-s42
exec bash /home/smarton/fasth3/data/t1722/job/run1722b.sh 280 "$1" "$2" srv1
