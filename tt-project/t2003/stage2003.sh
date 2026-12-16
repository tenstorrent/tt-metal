#!/bin/bash
# t2003: stage my head's tree and the drivers on yyz2-c21u08's FastH3 lane (files only, no device).
set -uo pipefail
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2003; T=/mnt/raid/smarton/fasth3-c21u08; H=$(git -C $W rev-parse --short=12 HEAD)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; BOX=yyz2-c21u08; cd $W
git rev-parse HEAD > /tmp/t2003-COMMIT
nice -n 19 rsync -a -e "$SSH" --exclude='__pycache__' --link-dest=$T/tree-b8e76868a126 models tests conftest.py pytest.ini $BOX:$T/tree-$H/ || exit 7
ssh -o BatchMode=yes $BOX "cp -a --no-clobber $T/tree-b8e76868a126/tt_py_test_utils_common $T/tree-$H/ 2>/dev/null; true"
scp -q /tmp/t2003-COMMIT $BOX:$T/tree-$H/COMMIT
D=/home/smarton/fasth3/data/flash-voice-authors/in/voice
scp -q $D/first.png $D/prompt.txt $BOX:$T/t2003/in/
scp -q /home/smarton/fasth3/tt-metal/tt-project/t1808/drive1808.py tt-project/t2003/drive2003.py $BOX:$T/t2003/job/
echo "stage2003 done $H"
