#!/bin/bash
# Task 2062: put the job's own files and the serve line's tree on the ErosMax lane of yyz2-c21u08 (CPU only, no
# device, no weights):
#   ttp lock --cpu yyz2-c21u08 -- bash tt-project/t2062/stage2062-box.sh [job]
# job/ (driver, batch runner, fasth3_ab.py, body), in/ (home.png, prompt.txt: about 0.9 MB), job.env (the lane's build
# as TT_METAL_HOME). `job` sends only the job's own files again.
# tree-0f426385c2fe: a hard-link copy of the lane's tree-d6bd9cd803a3 (task 2040: the serve tree plus
# MINIMAX_H3_LOWRES_SIZE) with the 4 files that differ sent over from the local snapshot of the serve tree
# (rsync replaces a file by rename, so the older tree keeps its own). Then every file of the snapshot is checked by
# sha256 on the box. Build 91b739f8f40b fits both.
# Then reads back: hashes against the local files, the body's syntax, the collect-only checks, the free room.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2062; H=tt-project/t2062; IN=/home/smarton/fasth3/data/t1912/in
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
F="$H/drive2062.py $H/b10_2062.py $H/fasth3_ab.py $H/run2062-box.sh"
for f in $F $IN/home.png $IN/prompt.txt; do [ -s $f ] || { echo "stage2062: missing $f"; exit 3; }; done
$SSH $BOX "mkdir -p $Q/job $Q/in $Q/cwd $Q/tmp $Q/out && cat $T/t2003/job.env > $Q/job.env.new && grep -q '^TT_METAL_HOME=$T/build-91b739f8f40b' $Q/job.env.new && mv $Q/job.env.new $Q/job.env" || { echo "stage2062: folders or job.env failed"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $F $BOX:$Q/job/ || { echo "stage2062: scp job failed"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $IN/home.png $IN/prompt.txt $BOX:$Q/in/ || { echo "stage2062: scp in failed"; exit 7; }
LOCAL=$(sha256sum $F $IN/home.png $IN/prompt.txt | cut -c1-16 | tr '\n' ' ')
REMOTE=$($SSH $BOX "cd $Q && sha256sum job/drive2062.py job/b10_2062.py job/fasth3_ab.py job/run2062-box.sh in/home.png in/prompt.txt | cut -c1-16 | tr '\n' ' '")
[ "$LOCAL" = "$REMOTE" ] || { echo "stage2062: hashes differ: local $LOCAL remote $REMOTE"; exit 6; }
echo "stage2062: 6 files on $BOX:$Q, hashes equal ($LOCAL)"
HEAD_=0f426385c2fe; FULL=0f426385c2fe2381ed95a535656dd03b070dac67; BASE=d6bd9cd803a3
if [ "${1:-}" != job ]; then
  S=/home/smarton/fasth3/data/t2055/tree-$HEAD_; PATHS="models tests conftest.py pytest.ini tt_py_test_utils_common"
  [ "$(cat $S/COMMIT)" = $FULL ] || { echo "stage2062: $S is not the snapshot of $FULL"; exit 3; }
  [ -z "$(git diff --name-only --diff-filter=am $BASE $HEAD_ -- $PATHS)" ] || { echo "stage2062: a file differs from $BASE by more than its content: stage the tree whole"; exit 3; }
  CH=$(git diff --name-only $BASE $HEAD_ -- $PATHS)
  for f in $CH; do [ "$(git show $HEAD_:$f | sha256sum | cut -c1-64)" = "$(sha256sum $S/$f | cut -c1-64)" ] || { echo "stage2062: $S/$f is not the commit's file"; exit 3; }; done
  $SSH $BOX "set -e; cd $T; grep -q ^$BASE tree-$BASE/COMMIT; [ -d tree-$HEAD_ ] || { rm -rf tree-$HEAD_.new; cp -al tree-$BASE tree-$HEAD_.new; mv tree-$HEAD_.new tree-$HEAD_; }" || { echo "stage2062: tree copy failed"; exit 7; }
  (cd $S && echo "$CH" | nice -n 19 rsync -a --files-from=- -e "$SSH" . $BOX:$T/tree-$HEAD_/) || { echo "stage2062: rsync of the changed files failed"; exit 7; }
  $SSH $BOX "cd $T/tree-$HEAD_ && rm -f COMMIT && echo $FULL > COMMIT" || { echo "stage2062: COMMIT failed"; exit 7; }
  M=/home/smarton/fasth3/data/t2062/tree-$HEAD_.sha256; mkdir -p /home/smarton/fasth3/data/t2062
  (cd $S && nice -n 19 find $PATHS -type f -print0 | sort -z | nice -n 19 xargs -0 sha256sum) > $M.new && mv $M.new $M || { echo "stage2062: local list failed"; exit 7; }
  scp -q -o BatchMode=yes -o ConnectTimeout=30 $M $BOX:$Q/tree.sha256 || { echo "stage2062: scp list failed"; exit 7; }
  BAD=$($SSH $BOX "cd $T/tree-$HEAD_ && nice -n 19 sha256sum -c --quiet $Q/tree.sha256 2>&1 | head -n 5; echo; find $PATHS -type f | wc -l") || { echo "stage2062: tree check did not run"; exit 7; }
  [ "$(echo "$BAD" | grep -c .)" = 1 ] && [ "$(echo "$BAD" | tail -n 1)" = "$(wc -l < $M)" ] || { echo "stage2062: the tree on the box is not the snapshot: $BAD (snapshot files $(wc -l < $M))"; exit 6; }
  OLD=$($SSH $BOX "sha256sum $T/tree-$BASE/models/tt_dit/pipelines/minimax_h3/policy.py | cut -c1-16; cut -c1-12 $T/tree-$BASE/COMMIT" | tr '\n' ' ')
  [ "$OLD" = "$(git show $BASE:models/tt_dit/pipelines/minimax_h3/policy.py | sha256sum | cut -c1-16) $BASE " ] || { echo "stage2062: the older tree changed ($OLD)"; exit 6; }
  echo "stage2062: tree-$HEAD_ on $BOX: $(wc -l < $M) files, each equal to the snapshot of $FULL by sha256 ($(echo "$CH" | wc -l) differ from tree-$BASE); the older tree is as it was"
fi
$SSH $BOX "cd $Q && bash -n job/run2062-box.sh && echo 'body syntax ok'; cut -c1-120 job.env; cut -c1-12 $T/tree-$HEAD_/COMMIT; for j in j1 j2 j3; do nice -n 19 timeout 240 bash job/run2062-box.sh 570 \$j-0 check 2>&1 | tail -n 3 | cut -c1-240; rm -rf $Q/out/\$j/check; rmdir $Q/out/\$j 2> /dev/null; done; df --output=avail -BM /mnt/raid | tail -n 1"
