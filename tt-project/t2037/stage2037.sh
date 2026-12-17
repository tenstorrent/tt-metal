#!/bin/bash
# Task 2037: stage the tree 44077ab2fda3 (Python files only, hard links against the lane's tree-b8e76868a126), the
# inputs and the drivers on yyz2-c21u08. No weights are copied. Run from blx04: bash stage2037.sh
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t2037; W=$D/tree-44077ab2fda3
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2037; BOX=yyz2-c21u08; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
IN=/home/smarton/fasth3/data/flash-voice-authors/in/voice
[ "$(cut -c1-12 $W/COMMIT)" = 44077ab2fda3 ]
$SSH $BOX "mkdir -p $Q/in $Q/job $Q/cwd $Q/out $Q/tmp $Q/rc && echo TT_METAL_HOME=$T/build-91b739f8f40b > $Q/job.env"
cd $W
nice -n 19 rsync -a -e "$SSH" --exclude='__pycache__' --link-dest=$T/tree-b8e76868a126 models tests conftest.py pytest.ini tt_py_test_utils_common COMMIT $BOX:$T/tree-44077ab2fda3/
scp -q -o BatchMode=yes $IN/first.png $IN/prompt.txt $BOX:$Q/in/
scp -q -o BatchMode=yes $R/tt-project/t1808/drive1808.py $D/job/drive2003.py $R/tt-project/t2037/drive2037.py $R/tt-project/t2037/run2037-box.sh $BOX:$Q/job/
$SSH $BOX "cd $Q && sha256sum in/prompt.txt in/first.png job/*.py job/run2037-box.sh | cut -c1-16,65-; cat $T/tree-44077ab2fda3/COMMIT; du -sh --apparent-size $T/tree-44077ab2fda3 | cut -f1; df -h /mnt/raid | tail -1"
