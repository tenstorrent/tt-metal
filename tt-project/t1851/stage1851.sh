#!/bin/bash
# stage1851.sh <alias> <lane folder> <kit folder>: stage task 1851's own folder <lane>/t1851 on a broker box.
# The tree is a hard-link copy of a tree already on the box; every file that differs is removed and written new
# (never written through a link). CPU-only, files only under the lane folder.
set -eu
BOX=${1:?alias}; T=${2:?lane folder}; K=${3:?kit folder}; TIP=721c4cfd08d2
cd "$(git rev-parse --show-toplevel)"
FULL=$(git rev-parse $TIP); S=$(mktemp -d "${TMPDIR:-/tmp}/t1851-stage.XXXXXX"); trap 'rm -rf "$S"' EXIT
mkdir -p $S/t1851/tasks $S/over
AG=models/tt_dit/models/transformers/minimax_h3/agmm_config.py
git diff --name-only 79d8c58b378a $TIP > $S/names; echo $AG >> $S/names
while read -r f; do git cat-file -e $TIP:$f 2> /dev/null && { mkdir -p $S/over/$(dirname $f); git show $TIP:$f > $S/over/$f; }; done < $S/names
cp $K/agmm_config.t1851.py $S/over/$AG
cp $K/drive1851.py $S/t1851/drive1801.py; cp $K/cases1801.json $S/t1851/cases1801.json
cp tt-project/t1851/job1851.sh tt-project/t1851/run1851.sh $S/t1851/; cp $S/names $S/t1851/names
printf 'T1593_TREE=tree-%s\nT1700_BUILD=a29b7b89691c\nH3_SOL_ATTN=1\nH3_SOL_TAU=1.25\nH3_SOL_DENSE_STEPS=1\nH3_SOL_DENSE_LAYERS=0\n' $TIP > $S/t1851/tasks/served-sol5d1-$TIP-a29b7b89691c.env
echo "TT_METAL_HOME=$T/build-a29b7b89691c" > $S/t1851/job.env
echo $FULL > $S/over/COMMIT
tar -C $S -czf - t1851 over | timeout 240 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "set -eu; T=$T; Q=\$T/t1851; W=\$Q/tree-$TIP
test -d \$T/build-a29b7b89691c && test -e \$T/DONE-build-a29b7b89691c
if [ -d \$T/tree-$TIP ]; then SRC=\$T/tree-$TIP; else SRC=\$T/t1801/tree-79d8c58b378a; fi
mkdir -p \$Q && rm -rf \$Q/over \$Q/.in && mkdir \$Q/.in && tar -C \$Q/.in -xzf - && cp -r \$Q/.in/t1851/. \$Q/ && mv \$Q/.in/over \$Q/over && rm -rf \$Q/.in
[ -d \$W ] || cp -al \$SRC \$W
while read -r f; do rm -f \$W/\$f; [ ! -e \$Q/over/\$f ] || { mkdir -p \$W/\$(dirname \$f); cp \$Q/over/\$f \$W/\$f; }; done < \$Q/names
rm -f \$W/COMMIT; cp \$Q/over/COMMIT \$W/COMMIT; rm -rf \$Q/over; chmod +x \$Q/*.sh
echo \"staged \$W from \$SRC: \$(cat \$W/COMMIT | cut -c1-12) agmm \$(sha256sum \$W/$AG | cut -c1-16) src agmm \$(sha256sum \$SRC/$AG | cut -c1-16) links \$(stat -c %h \$W/conftest.py)\"
ls \$Q | tr '\n' ' '; cat \$Q/job.env; df -h /mnt/raid | tail -1"
