#!/bin/bash
# devsend1792.sh stage|send|run CASE [noplain]|stop CASE|fetch CASE [frames]|status (task 1792): the device kit of the
# per-forward comparison (drive1792.py + devjob1792.sh) and its way to yyz2-c21u08. CASE is text or fl.
#   stage        build the local stage folder with MANIFEST.sha256: the driver, the job script, task 1779's
#                drive1779.py, cases1762t.json and Sol worker env file (copied unchanged), the Python tree of
#                46dfa072d6a5 (git archive: models tests tt_py_test_utils_common conftest.py pytest.ini; task 1779's
#                copy on the lane is gone) and the sha256 of the two pictures the CPU reference was given
#   send         copy it to /mnt/raid/smarton/fasth3-t1792/dev/ (ttp copy rsync, no --delete) and check the manifest there
#   run CASE     the device job in the foreground: occupancy and warm-cover first (75 = not now), then
#                devjob1792.sh CASE on the box over ssh with keep-alives, 600 s at most on this side (the body
#                limits itself to 570 s). A signal to this call asks the box job to stop (stop-request file).
#   stop CASE    ask a running job of that case to stop (file stop-request; its driver closes the device itself)
#   fetch CASE   rsync dev-out/<case>/ (dumps, rows.jsonl, logs, mp4s, clip records) to
#                /home/smarton/fasth3/data/flash-authors-ref/dev-<case>-s42/; the raw frames (run/frames, about
#                165 MB a clip) only with `frames`
#   status       per case: the job's rc, DONE, arms done, rows, whether a body runs, the last job lines
# Locks, on the project host:
#   ttp lock --cpu yyz2-c21u08 -- bash tt-project/t1792/devsend1792.sh send | fetch CASE | status | stop CASE
#   ttp lock --timeout 900 yyz2-c21u08 -- bash tt-project/t1792/devsend1792.sh run CASE
# run's exit code is devjob1792.sh's: 0 done, 7 stopped on time (run it again: the finished arms stay), 6 failed,
# 75 busy / HOLD / not now, 76 a live soak, 4 fewer than 32 chips, 3 a file is missing, 124 a time limit.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; D=/home/smarton/fasth3/data/flash-authors-ref
S=/home/smarton/fasth3/data/flash-authors-ref/t1779-files   # task 1779's reviewed files, from its branch by git archive (its worktree is gone)
SHA=46dfa072d6a5b8c6521fc04c147d21977cb9365d; TREE=tree-${SHA:0:12}; BUILT=3dba04a274bc   # BUILT: the lane build's tree
ENVF=tasks/served-sol5d1-46dfa072d6a5-a29b7b89691c.env
ST=$D/stage-dev/dev; A=yyz2-c21u08; TB=/mnt/raid/smarton/fasth3-t1792; K=$TB/dev; O=$TB/dev-out
LANE=/mnt/raid/smarton/fasth3-c21u08
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"
TTP=$R/tt-project/harness/bin/ttp
S4=$D/t1801-files   # task 1801's drive1801.py (drive1779 with the clip's own forward count), from its branch by git show
usage() { echo "usage: devsend1792.sh stage|send|copykit|run CASE [noplain]|stop CASE|fetch CASE [frames]|status   (CASE: text, fl, or at the 4-step grid text4, fl4)"; exit 2; }
case_arg() { case ${1:-} in text|fl|text4|fl4) ;; *) usage ;; esac; }
case ${1:-} in
stage)
  for f in $X/drive1792.py $X/devjob1792.sh $S/drive1779.py $S4/drive1801.py $S/cases1762t.json $S/$ENVF $D/in/first.png $D/in/last.png \
    $D/in/st1-prompt.txt $D/in/ex4-prompt.txt; do [ -s $f ] || { echo "missing: $f"; exit 1; }; done
  [ "$(git -C $R rev-parse --verify -q "$SHA^{commit}")" = $SHA ] || { echo "commit $SHA is not in $R"; exit 1; }
  # the lane's build a29b7b89691c serves this tree only if nothing compiled differs (chain1779.sh's check)
  [ -z "$(git -C $R diff --name-only $BUILT $SHA -- ttnn tt_metal runtime)" ] \
    || { echo "REFUSED: $SHA differs from $BUILT under ttnn, tt_metal or runtime: the lane's build is not its build"; exit 1; }
  # the device gets the prompts of cases1762t.json; the CPU reference got in/*-prompt.txt: they must be the same text
  python3 -I - $S/cases1762t.json $D/in <<'EOF'
import json, sys
cases = json.load(open(sys.argv[1]))
for scene, name in (("st1", "st1-prompt.txt"), ("ex4", "ex4-prompt.txt")):
    if cases[scene]["video_prompt"] != open(f"{sys.argv[2]}/{name}").read():
        sys.exit(f"REFUSED: the {scene} prompt of cases1762t.json is not the text of in/{name}")
EOF
  rm -rf $ST.new; mkdir -p $ST.new/tasks $ST.new/$TREE
  git -C $R archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $ST.new/$TREE
  echo $SHA > $ST.new/$TREE/COMMIT
  find $ST.new/$TREE -exec touch -h -d @1797114645 {} +   # the mtime task 1779's copy of this tree had on the lane
  cp $X/drive1792.py $X/devjob1792.sh $S/drive1779.py $S4/drive1801.py $S/cases1762t.json $ST.new/
  cp $S/$ENVF $ST.new/tasks/
  chmod 755 $ST.new/devjob1792.sh
  printf '%s  ex4-first.png\n%s  ex4-last.png\n' "$(sha256sum < $D/in/first.png | cut -d' ' -f1)" \
    "$(sha256sum < $D/in/last.png | cut -d' ' -f1)" > $ST.new/pictures.sha256
  (cd $ST.new && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
  rm -rf $ST.old; [ ! -e $ST ] || mv $ST $ST.old; mv $ST.new $ST; rm -rf $ST.old
  echo "stage $ST: $(grep -c . $ST/MANIFEST.sha256) files, $(du -sm $ST | cut -f1) MB, tree $(cat $ST/$TREE/COMMIT)"
  echo "pictures: $(cut -c1-12 $ST/pictures.sha256 | tr '\n' ' ')(first, last); env file: $(grep -c . $ST/$ENVF) lines" ;;
copy)   # the copy alone (it may wait long for the copy lane: not under the box lock)
  [ -s $ST/MANIFEST.sha256 ] || { echo "no stage folder: run stage first"; exit 1; }
  (cd $ST && sha256sum -c --quiet MANIFEST.sha256) || { echo "the stage folder does not match its manifest: run stage again"; exit 1; }
  $TTP copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $ST/ $A:$K/ ;;
copykit)  # the kit's small files alone (the staged tree is already on the box and unchanged: `check` proves it after)
  [ -s $ST/MANIFEST.sha256 ] || { echo "no stage folder: run stage first"; exit 1; }
  (cd $ST && sha256sum -c --quiet MANIFEST.sha256) || { echo "the stage folder does not match its manifest: run stage again"; exit 1; }
  $TTP copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" --exclude="/$TREE/" $ST/ $A:$K/ ;;
check)  # the manifest check on the box alone (under ttp lock --cpu)
  timeout 120 $SSH $A "cd $K && sha256sum -c --quiet MANIFEST.sha256 && echo \"box copy matches the manifest (\$(grep -c . MANIFEST.sha256) files)\" && ls $K | head -n 12" ;;
send)
  [ -s $ST/MANIFEST.sha256 ] || { echo "no stage folder: run stage first"; exit 1; }
  (cd $ST && sha256sum -c --quiet MANIFEST.sha256) || { echo "the stage folder does not match its manifest: run stage again"; exit 1; }
  $TTP copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $ST/ $A:$K/
  timeout 120 $SSH $A "cd $K && sha256sum -c --quiet MANIFEST.sha256 && echo \"box copy matches the manifest (\$(grep -c . MANIFEST.sha256) files)\" && ls $K | head -n 12" ;;
run)
  C=${2:-}; case_arg $C; P=${3:-}; case $P in ''|noplain) ;; *) usage ;; esac
  set +e
  # the pre-submit checks of chain1779.sh: a live stream on the box (occupancy) or serving's warm-cover says not now
  $TTP occupancy $A --step test; rc=$?
  [ $rc -ne 75 ] && { $R/tt-project/harness/bin/fasth3-warm-cover $A || rc=75; }
  [ $rc -ne 75 ] || { echo "run $C: occupancy or warm-cover says not now; nothing started"; exit 75; }
  # a signal to this call does not reach the box by itself (no tty): hand the job its stop file
  GOT=
  trap 'GOT=1; echo "run $C: signal here: asking the box job to stop"; timeout 30 $SSH $A "[ -d $O/$C ] && touch $O/$C/stop-request"' TERM INT HUP
  timeout -s TERM 600 $SSH -o ServerAliveInterval=30 -o ServerAliveCountMax=4 $A \
    "[ -e $LANE/READY ] && [ ! -e $LANE/HOLD ] || exit 75; bash $K/devjob1792.sh $C $P" &
  SP=$!
  wait $SP; rc=$?
  while [ -n "$GOT" ] && kill -0 $SP 2> /dev/null; do GOT=; wait $SP; rc=$?; done
  trap - TERM INT HUP
  case $rc in
    0) echo "run $C: done (rc 0)" ;;
    7) echo "run $C: stopped on time (rc 7): run it again, the finished arms stay" ;;
    75|76) echo "run $C: busy, HOLD or a soak (rc $rc): nothing rendered" ;;
    124) echo "run $C: rc 124: the 570 s limit on the box or the 600 s limit here ended it; see status before the next run" ;;
    *) echo "run $C: rc $rc" ;;
  esac
  exit $rc ;;
stop)
  C=${2:-}; case_arg $C
  timeout 30 $SSH $A "[ -d $O/$C ] && touch $O/$C/stop-request && echo 'stop-request written for $C'" ;;
fetch)
  C=${2:-}; case_arg $C; EX=(--exclude=run/frames/); [ "${3:-}" != frames ] || EX=()
  mkdir -p $D/dev-$C-s42
  $TTP copy -- rsync -a --partial -e "ssh -o BatchMode=yes -o ConnectTimeout=20" --exclude=tmp/ --exclude=pid ${EX[@]+"${EX[@]}"} \
    $A:$O/$C/ $D/dev-$C-s42/
  echo "fetch $C -> $D/dev-$C-s42: rc $(cat $D/dev-$C-s42/rc 2> /dev/null || echo -), rows $(grep -c . $D/dev-$C-s42/rows.jsonl 2> /dev/null || true), arms done $(ls $D/dev-$C-s42/*-*/DONE 2> /dev/null | wc -l), forward files $(ls $D/dev-$C-s42/*-*/f0?-v.npy 2> /dev/null | wc -l), mp4s $(ls $D/dev-$C-s42/run/*.mp4 2> /dev/null | wc -l), $(du -sm $D/dev-$C-s42 | cut -f1) MB" ;;
status)
  REMOTE='cd '$O' 2> /dev/null || { echo "no dev-out folder yet"; exit 0; }
for c in text fl text4 fl4; do
  [ -d $c ] || { echo "$c: no folder"; continue; }
  run=no; p=$(cat $c/pid 2> /dev/null); [ -n "$p" ] && [ -d /proc/$p ] && run=yes
  echo "$c: rc $(cat $c/rc 2> /dev/null || echo -), DONE $(ls $c/DONE 2> /dev/null | wc -l), arms done $(ls $c/*-*/DONE 2> /dev/null | wc -l), rows $(grep -c . $c/rows.jsonl 2> /dev/null), body running $run"
  tail -n 2 $c/job.log 2> /dev/null | cut -c1-240
done'
  timeout 60 $SSH $A "$REMOTE" ;;
*) usage ;;
esac
