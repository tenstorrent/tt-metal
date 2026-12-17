#!/bin/bash
# Task 1971: stage on the ErosMax lane of yyz2-c21u08 (files only, no device, no weights, no caches)
#   tree  the tree of ltx-rt 4f60c90b109a as hard links against the lane's tree-b8e76868a126, with only the files
#         that differ between the two commits written new (4 files; a full copy would take 234 MiB of the box's room).
#         Checked before the rename: every file's sha256 against `git archive` of the commit, and the base tree's
#         copies of the replaced files against their own commit (the hard links were cut, not written through).
#   job   the job folder <lane>/t1971: body, driver, inputs, job.env, and the done files of j17's cells whose rows
#         blx04 has posted (st6s fl15s fl10s fl6s), so the lane runs only st10s tx10s st5s tx5s of j17.
# Exit: 0 staged (or there already), 3 a check failed (the .new1971 folder is left for a look), 255 no answer.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
B=yyz2-c21u08 L=/mnt/raid/smarton/fasth3-c21u08 C=4f60c90b109a BASE=b8e76868a126
D=/home/smarton/fasth3/data/t1971 T=tt-project/t1971 Q=$L/t1971
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
PATHS="models tests tt_py_test_utils_common conftest.py pytest.ini"
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
sums() { # sha256 list of a git archive stream on stdin (regular files and links), sorted
  $PY -c '
import sys, tarfile, hashlib
out = []
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as t:
    for m in t:
        if m.isfile():
            out.append("%s  ./%s" % (hashlib.sha256(t.extractfile(m).read()).hexdigest(), m.name))
        elif m.issym():
            out.append("L %s  ./%s" % (m.linkname, m.name))
print("\n".join(sorted(out)))'
}
case ${1:-} in
tree)
  FULL=$(git rev-parse "$C^{commit}") && BFULL=$(git rev-parse "$BASE^{commit}") || exit 2
  if $SSH -n $B "[ -e $L/tree-$C ]"; then echo "tree-$C is on the lane already: nothing staged"; exit 0; fi
  CH=$(git diff --name-status $BASE $C -- $PATHS)
  if echo "$CH" | grep -qv '^M'; then echo "the two commits differ by more than changed files:"; echo "$CH"; exit 3; fi
  FILES=$(echo "$CH" | cut -f2)
  echo "files written new: $(echo $FILES)"
  N=$L/tree-$C.new1971
  $SSH -n $B "set -e; cd $L; [ \"\$(tr -d ' \n' < tree-$BASE/COMMIT)\" = $BFULL ]; [ ! -e tree-$C ]; rm -rf tree-$C.new1971
    nice -n 19 cp -al tree-$BASE tree-$C.new1971
    find tree-$C.new1971 -xdev -type d -name __pycache__ -prune -exec rm -rf {} +
    cd tree-$C.new1971; rm -f COMMIT $(echo $FILES)" || { echo "the hard-link copy failed"; exit 3; }
  git archive $C $FILES | $SSH $B "tar -x -C $N && echo $FULL > $N/COMMIT" || { echo "writing the changed files failed"; exit 3; }
  mkdir -p $D/stage || exit 2
  git archive $C $PATHS | sums > $D/stage/tree-$C.want
  $SSH -n $B "cd $N && { find . -xdev -type f ! -path ./COMMIT -print0 | LC_ALL=C sort -z | nice -n 19 xargs -0 sha256sum
    find . -xdev -type l -printf 'L %l  %p\n'; }" | LC_ALL=C sort > $D/stage/tree-$C.box
  LC_ALL=C sort -o $D/stage/tree-$C.want $D/stage/tree-$C.want
  if ! cmp -s $D/stage/tree-$C.want $D/stage/tree-$C.box; then
    echo "the tree on the box is not the commit's ($(wc -l < $D/stage/tree-$C.want) lines wanted, $(wc -l < $D/stage/tree-$C.box) there):"
    diff $D/stage/tree-$C.want $D/stage/tree-$C.box | head -n 10 | cut -c1-200; exit 3
  fi
  git archive $BASE $FILES | sums > $D/stage/base-$BASE.want
  $SSH -n $B "cd $L/tree-$BASE && sha256sum $(echo $FILES | sed 's#\(^\| \)#\1./#g')" | LC_ALL=C sort > $D/stage/base-$BASE.box
  cmp -s $D/stage/base-$BASE.want $D/stage/base-$BASE.box || { echo "the base tree's files changed: $(diff $D/stage/base-$BASE.want $D/stage/base-$BASE.box | head -n 4)"; exit 3; }
  $SSH -n $B "cd $L && [ ! -e tree-$C ] && mv tree-$C.new1971 tree-$C && cat tree-$C/COMMIT && df -BM --output=avail /mnt/raid | tail -n 1" || exit 3
  echo "tree-$C staged: $(wc -l < $D/stage/tree-$C.want) files equal to the commit, base tree's $(wc -l < $D/stage/base-$BASE.want) files untouched"
  ;;
job)
  for f in $T/run1971-box.sh $T/drive1971.py $D/job/fasth3_ab.py /home/smarton/fasth3/data/t1912/in/home.png \
      /home/smarton/fasth3/data/t1912/in/prompt.txt; do [ -s $f ] || { echo "missing $f"; exit 3; }; done
  $SSH -n $B "set -e; mkdir -p $Q/job $Q/in $Q/out/j17 $Q/out/j19 $Q/out/j20 $Q/out/j21 $Q/cwd $Q/rc
    cd $Q/out/j17 && touch done-st6s done-fl15s done-fl10s done-fl6s
    echo TT_METAL_HOME=$L/build-91b739f8f40b > $Q/job.env.new && mv $Q/job.env.new $Q/job.env" || exit 3
  R="rsync -a -e"
  $R "$SSH" $T/run1971-box.sh $T/drive1971.py $D/job/fasth3_ab.py $B:$Q/job/ || exit 3
  $R "$SSH" /home/smarton/fasth3/data/t1912/in/home.png /home/smarton/fasth3/data/t1912/in/prompt.txt $B:$Q/in/ || exit 3
  $SSH -n $B "cd $Q && sha256sum job/* in/* job.env | cut -c1-12,65-; ls out/j17 out/j19 out/j20 out/j21 | tr '\n' ' '; echo; df -BM --output=avail /mnt/raid | tail -n 1"
  (cd $T && sha256sum run1971-box.sh drive1971.py | cut -c1-12,65-; cd $D/job && sha256sum fasth3_ab.py | cut -c1-12,65-)
  ;;
*) echo "usage: stage1971-box.sh tree | job"; exit 2 ;;
esac
