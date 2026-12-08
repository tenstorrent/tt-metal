#!/bin/bash
# prep1489.sh <commit> [<git dir with the commit>]: the tree copy run1489.sh runs from,
# /home/smarton/fasth3/data/t1489/tree-<sha12> (models, tests and the pytest files of that commit; COMMIT names it).
set -eo pipefail
G=${2:-/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1489}
SHA=$(git -C $G rev-parse "${1:?commit}^{commit}"); T=/home/smarton/fasth3/data/t1489/tree-${SHA:0:12}
[ "$(cat $T/COMMIT 2>/dev/null)" != $SHA ] || { echo "tree $T kept"; exit 0; }
rm -rf $T.new; mkdir -p $T.new
git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
echo $SHA > $T.new/COMMIT; rm -rf $T; mv $T.new $T; echo "tree $T made"
