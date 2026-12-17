#!/bin/bash
# Task 2054: put the job's own files on the ErosMax lane of yyz2-c21u08 (CPU only, no device, no weights, no tree:
# the job runs on task 2040's tree-d6bd9cd803a3 and build-91b739f8f40b there, read only):
#   ttp lock --cpu yyz2-c21u08 -- bash tt-project/t2054/stage2054-box.sh
# job/ (driver, fasth3_ab.py, body), in/ (home.png and prompt.txt of task 2040's clip, ex4-first.png and
# ex4-prompt.txt of the fine-text cell: about 2.5 MB), job.env (the lane's build as TT_METAL_HOME).
# Then reads back: hashes against the local files, the body's and the driver's syntax, the collect-only check, the
# free room. Exit: 0 staged and the check collected the test, 3 a file or the lane's tree or build is missing,
# 6 hashes differ or the check failed, 7 a copy failed.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t2054 || exit 2
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2054; H=tt-project/t2054; D=/home/smarton/fasth3/data
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
F="$H/drive2054.py $H/fasth3_ab.py $H/run2054-box.sh"
I="$D/t1912/in/home.png $D/t1912/in/prompt.txt $D/t1418/frames/ex4-first.png $D/t1124/ex4-prompt.txt"
for f in $F $I; do [ -s $f ] || { echo "stage2054: missing $f"; exit 3; }; done
$SSH $BOX "[ -s $T/tree-d6bd9cd803a3/COMMIT ] && [ -d $T/build-91b739f8f40b/build_Release/lib ]" || { echo "stage2054: the lane lacks tree-d6bd9cd803a3 or build-91b739f8f40b, or gave no answer"; exit 3; }
$SSH $BOX "mkdir -p $Q/job $Q/in $Q/cwd $Q/tmp $Q/out && cat $T/t2003/job.env > $Q/job.env.new && grep -q '^TT_METAL_HOME=$T/build-91b739f8f40b' $Q/job.env.new && mv $Q/job.env.new $Q/job.env" || { echo "stage2054: folders or job.env failed"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $F $BOX:$Q/job/ || { echo "stage2054: scp job failed"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $I $BOX:$Q/in/ || { echo "stage2054: scp in failed"; exit 7; }
LOCAL=$(sha256sum $F $I | cut -c1-16 | tr '\n' ' ')
REMOTE=$($SSH $BOX "cd $Q && sha256sum job/drive2054.py job/fasth3_ab.py job/run2054-box.sh in/home.png in/prompt.txt in/ex4-first.png in/ex4-prompt.txt | cut -c1-16 | tr '\n' ' '")
[ "$LOCAL" = "$REMOTE" ] || { echo "stage2054: hashes differ: local $LOCAL remote $REMOTE"; exit 6; }
echo "stage2054: 7 files on $BOX:$Q, hashes equal ($LOCAL)"
# the check: the body's file checks (inputs, tree, build, models, leaf), then pytest collects the test (imports the
# tree; opens no device)
$SSH $BOX "cd $Q && bash -n job/run2054-box.sh && echo 'body syntax ok'; $T/venv/bin/python -I -c 'import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print(\"python syntax ok\")' job/drive2054.py job/fasth3_ab.py; echo tree \$(cut -c1-12 $T/tree-d6bd9cd803a3/COMMIT); cut -c1-120 job.env; nice -n 19 timeout 240 bash job/run2054-box.sh 570 j1-0 check > tmp/check.log 2>&1; c=\$?; tail -n 4 tmp/check.log | cut -c1-240; rm -f tmp/check.log; rm -rf $Q/out/j1/check; df --output=avail -BM /mnt/raid | tail -n 1; exit \$c" || { echo "stage2054: the collect-only check failed"; exit 6; }
echo "stage2054: the collect-only check passed"
