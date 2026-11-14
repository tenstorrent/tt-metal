#!/bin/bash
# t659 build of the t659 worktree; writes build659.rc (the chain's gate). Launch: ttp detach build659 --cores 32 -- bash <this>
D=/home/smarton/fasth3/tt-metal/tt-project/t659
rm -f $D/build659.rc
bash $D/build659.sh > $D/build659.log 2>&1; echo $? > $D/build659.rc
