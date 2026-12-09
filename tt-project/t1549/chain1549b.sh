#!/bin/bash
# chain1549b.sh <name> <label> <plan> [<optional plan>|-] [<max jobs, default 2>]
# The chain of chain1549.sh for the head to be pushed: that head's tree copy and its job script (run1549b.sh).
D=$(cd "$(dirname "$0")" && pwd)
T1549_TREE_DIR=/home/smarton/fasth3/data/t1549/tree-812a786166db T1549_RUN=run1549b.sh exec bash "$D/chain1549.sh" "$@"
