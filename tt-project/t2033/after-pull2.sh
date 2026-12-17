#!/bin/bash
# t2033: wait for the j2 pull, verify, remove j2 on the lane box, then read arms S and S8.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/8250
D=/home/smarton/fasth3/data/t2033/out/j2 Q=/mnt/raid/smarton/fasth3-c21u08/t2033/out/j2
while [ ! -e $R/t2033-pull2.rc ]; do sleep 20; done
[ "$(cat $R/t2033-pull2.rc)" = 0 ] || { echo "pull rc $(cat $R/t2033-pull2.rc)"; exit 1; }
for a in A S S8; do echo "$a local clips: $(ls $D/$a/clip-*.mp4 | wc -l)"; done
n=$(ssh -o BatchMode=yes -o ConnectTimeout=30 yyz2-c21u08 "cd $Q && find . -type f | sort | xargs sha256sum | cut -c1-16 | sha256sum | cut -c1-16"); l=$(cd $D && find . -type f | sort | xargs sha256sum | cut -c1-16 | sha256sum | cut -c1-16)
echo "box $n local $l"
[ "$n" = "$l" ] || { echo "mismatch: not removing"; exit 2; }
ssh -o BatchMode=yes -o ConnectTimeout=30 yyz2-c21u08 "find $Q -xdev -type l | wc -l; rm -rf --one-file-system $Q; df -BG --output=avail /mnt/raid | tail -1"
bash /home/smarton/fasth3/tt-metal/tt-project/worktrees/t2033/tt-project/t2033/chain2033.sh j2 S
bash /home/smarton/fasth3/tt-metal/tt-project/worktrees/t2033/tt-project/t2033/chain2033.sh j2 S8
echo "after-pull2 done"
