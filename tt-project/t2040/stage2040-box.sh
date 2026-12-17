#!/bin/bash
# Task 2040: put the job's own files and the branch head's tree on the ErosMax lane of yyz2-c21u08 (CPU only, no
# device, no weights):
#   bash stage2040-box.sh
# job/ (driver, fasth3_ab.py, body), in/ (home.png, prompt.txt: about 0.9 MB), job.env (the lane's build as TT_METAL_HOME).
# tree-d6bd9cd803a3: a hard-link copy of the lane's tree-44077ab2fda3 with the files that differ at the head sent over
# (rsync replaces a file by rename, so the older tree keeps its own). Build 91b739f8f40b fits both.
# Then reads back: hashes against the local files, the body's syntax, the collect-only check, the free room.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2040; H=tt-project/t2040; IN=/home/smarton/fasth3/data/t1912/in
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
F="$H/drive2040.py $H/fasth3_ab.py $H/run2040-box.sh"
for f in $F $IN/home.png $IN/prompt.txt; do [ -s $f ] || { echo "stage2040: missing $f"; exit 3; }; done
$SSH $BOX "mkdir -p $Q/job $Q/in $Q/cwd $Q/tmp $Q/out && cat $T/t2003/job.env > $Q/job.env.new && grep -q '^TT_METAL_HOME=$T/build-91b739f8f40b' $Q/job.env.new && mv $Q/job.env.new $Q/job.env" || { echo "stage2040: folders or job.env failed"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $F $BOX:$Q/job/ || { echo "stage2040: scp job failed"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $IN/home.png $IN/prompt.txt $BOX:$Q/in/ || { echo "stage2040: scp in failed"; exit 7; }
LOCAL=$(sha256sum $F $IN/home.png $IN/prompt.txt | cut -c1-16 | tr '\n' ' ')
REMOTE=$($SSH $BOX "cd $Q && sha256sum job/drive2040.py job/fasth3_ab.py job/run2040-box.sh in/home.png in/prompt.txt | cut -c1-16 | tr '\n' ' '")
[ "$LOCAL" = "$REMOTE" ] || { echo "stage2040: hashes differ: local $LOCAL remote $REMOTE"; exit 6; }
echo "stage2040: 5 files on $BOX:$Q, hashes equal ($LOCAL)"
W=tt-project/worktrees/t2040; HEAD_=d6bd9cd803a3; BASE=44077ab2fda3; PATHS="models tests conftest.py pytest.ini tt_py_test_utils_common"
[ "$(git -C $W rev-parse --short=12 HEAD)" = $HEAD_ ] && [ -z "$(git -C $W status --porcelain)" ] || { echo "stage2040: $W is not a clean $HEAD_"; exit 3; }
[ -z "$(git -C $W diff --name-only --diff-filter=am $BASE $HEAD_ -- $PATHS)" ] || { echo "stage2040: a file was added, deleted or renamed since $BASE: stage the tree whole"; exit 3; }
CH=$(git -C $W diff --name-only $BASE $HEAD_ -- $PATHS)
$SSH $BOX "set -e; cd $T; grep -q ^$BASE tree-$BASE/COMMIT; [ -d tree-$HEAD_ ] || { rm -rf tree-$HEAD_.new; cp -al tree-$BASE tree-$HEAD_.new; mv tree-$HEAD_.new tree-$HEAD_; }" || { echo "stage2040: tree copy failed"; exit 7; }
(cd $W && echo "$CH" | nice -n 19 rsync -a --files-from=- -e "$SSH" . $BOX:$T/tree-$HEAD_/) || { echo "stage2040: rsync of the changed files failed"; exit 7; }
$SSH $BOX "cd $T/tree-$HEAD_ && rm -f COMMIT && echo $(git -C $W rev-parse HEAD) > COMMIT" || { echo "stage2040: COMMIT failed"; exit 7; }
TL=$(cd $W && sha256sum $CH | cut -c1-16 | tr '\n' ' ')
TR=$($SSH $BOX "cd $T/tree-$HEAD_ && sha256sum $(echo $CH) | cut -c1-16 | tr '\n' ' '")
OLD=$($SSH $BOX "sha256sum $T/tree-$BASE/models/tt_dit/pipelines/minimax_h3/policy.py | cut -c1-16; cut -c1-12 $T/tree-$BASE/COMMIT" | tr '\n' ' ')
[ "$TL" = "$TR" ] || { echo "stage2040: tree hashes differ: local $TL remote $TR"; exit 6; }
[ "$OLD" = "$(git -C $W show $BASE:models/tt_dit/pipelines/minimax_h3/policy.py | sha256sum | cut -c1-16) $BASE " ] || { echo "stage2040: the older tree changed ($OLD)"; exit 6; }
echo "stage2040: tree-$HEAD_ on $BOX: $(echo "$CH" | wc -l) files differ from tree-$BASE, hashes equal; the older tree is as it was"
$SSH $BOX "cd $Q && bash -n job/run2040-box.sh && echo 'body syntax ok'; cut -c1-120 job.env; nice -n 19 timeout 240 bash job/run2040-box.sh 570 j1-0 check 2>&1 | tail -n 4 | cut -c1-240; rm -rf $Q/out/j1/check; df --output=avail -BM /mnt/raid | tail -n 1"
