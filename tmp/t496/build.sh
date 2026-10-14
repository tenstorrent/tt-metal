#!/bin/bash
set -eo pipefail
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t496
git submodule update --init --recursive
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
nice -n 10 ./build_metal.sh
echo BUILD_DONE
