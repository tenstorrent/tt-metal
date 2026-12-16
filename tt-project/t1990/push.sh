#!/bin/bash
# push the reviewed landing head once its checks passed (push itself refuses otherwise)
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1990-land && ttp push --detach
