#!/bin/bash
# t1666: clears the old-trap job bodies staged on a lane (spec step 2) and, on yyz2-c21u08, the files of the done
# tasks 1634 and 1656 (follow-up 17776).
#   ttp detach <name> --lock <alias> -- bash tt-project/t1666/box1666.sh <alias>     the change, under the lane's lock
#   ttp lock <alias> -- bash tt-project/t1666/box1666.sh <alias> undo                puts the .pre-stoppath copies back
# On the box it touches only FastH3's own files in the lane folder: no sudo, no chip, no device, no reset, no process.
# A body with a ported tracked copy is replaced together with its driver (temporary name, checked, then renamed; the
# old file stays beside it as <name>.pre-stoppath); a body with none is renamed to <name>.pre-stoppath. All of it in
# one ssh call that holds the lane's job.lock, so between jobs. Exit: 0 done, 75 a job holds job.lock, 4 a file on the
# box is no version git knows (nothing changed), 5 a copy failed its check, 3 missing, 255 ssh.
set -uo pipefail
A=${1:?alias}; MODE=${2:-change}
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; S=$P/t1666/scratch/stage-$A
case $A in
  yyz2-c21u08) T=/mnt/raid/smarton/fasth3-c21u08
    REPL="bin/job1603.sh=t1603/lane/job1603.sh in/drive_flash1603.py=t1603/drive_flash1603.py bin/job1612.sh=t1612/job1612.sh in/drive1612.py=t1612/drive1612.py bin/job1637.sh=t1637/job1637.sh in/drive1637.py=t1637/drive1637.py"
    ASIDE="bin/job1617.sh bin/job1634.sh" ;;
  yyz2-d30u08) T=/mnt/raid/smarton/fasth3-d30u08
    REPL="bin/job1612.sh=t1612/job1612.sh in/drive1612.py=t1612/drive1612.py bin/job1637.sh=t1637/job1637.sh in/drive1637.py=t1637/drive1637.py"
    ASIDE="bin/job1631.sh bin/job1648.sh bin/job1653.sh" ;;
  *) echo "alias: yyz2-c21u08 or yyz2-d30u08"; exit 2 ;;
esac
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[$(TZ=America/Toronto date +%H:%M:%S) EST] box1666 $A: $*"; }
if [ $MODE = undo ]; then
  timeout 120 $SSH $A bash -s -- $T <<'EOF'
cd $1 || exit 3; exec 9< job.lock; flock -n 9 || { echo "a job holds job.lock: nothing changed"; exit 75; }
for f in bin/*.pre-stoppath in/*.pre-stoppath DONE-stage1637.pre-stoppath; do [ -e $f ] && mv -f $f ${f%.pre-stoppath} && echo "BACK ${f%.pre-stoppath}"; done; exit 0
EOF
  exit $?
fi
[ $MODE = change ] || { echo "mode: change or undo"; exit 2; }
say "lock: $(ttp lock --probe $A 2>&1 | head -c 200 | tr '\n' ' ')"
mkdir -p $S; ARGS=()
for e in $REPL; do d=${e%%=*}; src=tt-project/${e#*=}
  git -C $R diff --quiet HEAD -- $src || { say "$src differs from git's HEAD: commit first"; exit 3; }
  git -C $R show HEAD:$src > $S/$(basename $d) || exit 3
  new=$(sha256sum < $S/$(basename $d) | cut -c1-64); olds=
  for k in $(git -C $R log --format=%h -- $src); do olds=$olds,$(git -C $R show $k:$src | sha256sum | cut -c1-64); done
  grep -q T1205_STOP_FILE $S/$(basename $d) && ! grep -q "trap 'true' TERM HUP INT" $S/$(basename $d) || { say "$src is not a ported file"; exit 5; }
  nice -n 19 rsync -a -e "$SSH" $S/$(basename $d) $A:$T/$(dirname $d)/.$(basename $d).t1666 || { say "the copy of $d failed"; exit 255; }
  ARGS+=("$d:$new:${olds#,}")
done
# ssh joins its words and the far shell splits them again: the aside list goes as one word, commas for spaces
timeout 300 $SSH $A bash -s -- $T "${ASIDE// /,}" "${ARGS[@]}" <<'EOF'
set -u; T=$1; ASIDE=${2//,/ }; shift 2
cd $T || exit 3
sum() { sha256sum < "$1" 2> /dev/null | cut -c1-64; }
exec 9< job.lock; flock -n 9 || { echo "a job holds job.lock: nothing changed"; exit 75; }
for e in "$@"; do IFS=: read -r d new olds <<< "$e"; t=$(dirname $d)/.$(basename $d).t1666
  [ -s $d ] || { echo "missing $d: nothing changed"; exit 3; }
  c=$(sum $d); case ",$olds,$new," in *,$c,*) ;; *) echo "another base: $d ${c:0:12}: nothing changed"; exit 4 ;; esac
  [ "$(sum $t)" = $new ] || { echo "the temporary copy of $d differs: nothing changed"; exit 5; }
  case $d in *.sh) bash -n $t ;; *.py) nice -n 19 venv/bin/python -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' $t ;; esac \
    || { echo "$t fails its parse: nothing changed"; exit 5; }
  grep -q T1205_STOP_FILE $t || { echo "$t has no stop file: nothing changed"; exit 5; }
done
for e in "$@"; do IFS=: read -r d new olds <<< "$e"; t=$(dirname $d)/.$(basename $d).t1666; c=$(sum $d)
  if [ $c = $new ]; then rm -f $t; echo "ALREADY $d ${new:0:12}"; continue; fi
  [ -e $d.pre-stoppath ] || cp -p $d $d.pre-stoppath || exit 5
  chmod --reference=$d $t && mv -f $t $d || { echo "the rename of $d failed"; exit 5; }
  [ "$(sum $d)" = $new ] || { echo "after the rename $d differs"; exit 5; }
  echo "REPLACED $d ${c:0:12} -> ${new:0:12}"
done
if [ -s DONE-stage1637 ] && ! sha256sum -c --quiet DONE-stage1637 > /dev/null 2>&1; then
  [ -e DONE-stage1637.pre-stoppath ] || cp -p DONE-stage1637 DONE-stage1637.pre-stoppath || exit 5
  awk '{print $2}' DONE-stage1637.pre-stoppath | xargs sha256sum > .DONE-stage1637.t1666 && mv -f .DONE-stage1637.t1666 DONE-stage1637
  sha256sum -c --quiet DONE-stage1637 > /dev/null 2>&1 && echo "DONE-stage1637 rewritten ($(wc -l < DONE-stage1637) lines, its check passes)" || echo "DONE-stage1637 still fails its check"
fi
for f in $ASIDE; do
  if [ -e $f ] && grep -q "trap 'true' TERM HUP INT" $f; then mv -n $f $f.pre-stoppath && echo "ASIDE $f -> $f.pre-stoppath $(sum $f.pre-stoppath | cut -c1-12)"
  else echo "SKIP $f (absent or no old trap)"; fi
done
echo "LEFT old trap under a runnable name: [$(grep -l "trap 'true' TERM HUP INT" bin/job*.sh 2> /dev/null | tr '\n' ' ')]"
EOF
rc=$?; say "swap rc $rc"; [ $rc = 0 ] || exit $rc
at="$(TZ=America/Toronto date +%H:%M) EST $(TZ=America/Toronto date +%m-%d)"; led=failed
ttp machines change add $A "FastH3 task 1666 at $at: in FastH3's lane folder $T the job bodies with the old trap were cleared (stop path of commit 610bb9728a6a): replaced from the ported tracked copies with their drivers: $(for e in $REPL; do printf '%s ' ${e%%=*}; done)(and DONE-stage1637's hashes); renamed to <name>.pre-stoppath, no ported copy: $ASIDE. The earlier files stay beside the new ones as <name>.pre-stoppath." \
  --undo "ttp lock $A -- bash $P/t1666/box1666.sh $A undo" --expires 7d > $S/ledger.out 2>&1 && led=ok
say "ledger $led: $(head -c 160 $S/ledger.out | tr '\n' ' ')"
if [ $A = yyz2-c21u08 ]; then
  timeout 600 bash $P/t1666/scratch/undo/undo1634c.sh $A $T 941295c29c7f; say "undo1634c rc $?"
  timeout 600 bash $P/t1666/scratch/undo/undo1656.sh $A; say "undo1656 rc $?"
  timeout 600 $SSH $A bash -s -- $T <<'EOF'
cd $1 || exit 3; exec 9< job.lock; flock -n 9 || { echo "a job holds job.lock: the cache is not touched"; exit 75; }
for f in in/test_t1634_spike.py; do [ -e $f ] && rm -f $f && echo "REMOVED $f"; done
for d in cache/dit/minimax-h3/*_factored_*; do [ -d "$d" ] || continue
  echo "REMOVING $d ($(timeout 60 du -sxh "$d" | cut -f1), last written $(TZ=America/Toronto date -r "$d" '+%m-%d %H:%M') EST)"
  nice -n 19 ionice -c3 rm -rf "$d" && echo "REMOVED $d"; done
echo "FACTOR left in cache (4 levels): $(find cache -maxdepth 4 -name '*factor*' | wc -l) $(find cache -maxdepth 4 -name '*factor*' | head -n 3 | tr '\n' ' ')"
echo "LEFT of 1634/1656: [$(ls -d tree-941295c29c7f t1634c t1656 tmp/stage1634c in/*1634* tasks/t1634c-* jobs/k1634* out/fl1634* 2> /dev/null | head -n 5 | tr '\n' ' ')]"
EOF
  say "clean-up rc $?"
fi
echo "BOX1666 $A done at $at ledger $led" > $S/RESULT
exit 0
