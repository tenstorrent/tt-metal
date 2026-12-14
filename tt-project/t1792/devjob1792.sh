#!/bin/bash
# devjob1792.sh CASE [noplain] (task 1792, box side; CASE text | fl): ONE device process on yyz2-c21u08 that renders
# our Flash from seed 42 (6 forwards, 107 frames, 1344x768) under the Sol worker env file of task 1779, with the
# state saved after each forward: a warm-up clip, then the arms dense (H3_SOL_DENSE_JOB=1), t2
# (H3_SOL_SPARSE_STEPS_JOB=2-4), nv (H3_SOL_SPARSE_STEPS_JOB=3-6) and, unless `noplain`, the dense clip once more
# without the dump. The driver is drive1792.py (it loads task 1779's drive1779.py unchanged).
#   text   scene st1 (cafe prompt), no picture
#   fl     scene ex4 (plain hedgehog prompt), the lane's in/frames/ex4-first.png + ex4-last.png
# A copy of tt-project/t1779/job1779.sh (lock, holders check, chip count, stop path, exit codes) cut down to this one
# row. Changed against it:
#   - the kit is /mnt/raid/smarton/fasth3-t1792/dev (driver, drive1779.py, cases1762t.json, the env file under
#     tasks/, the staged Python tree tree-46dfa072d6a5: task 1779's folder on the lane is gone), the outputs are
#     /mnt/raid/smarton/fasth3-t1792/dev-out/<case>/ (job.log, driver.log, rc, DONE, rows.jsonl, <case>-<arm>/, run/);
#   - the lane (/mnt/raid/smarton/fasth3-c21u08) is read: build-a29b7b89691c, venv, models, in/frames. Written there,
#     as every lane job does: job.lock (the flock), cache/jit, cache/dit, home. No lane folder is made here;
#   - the whole body runs under `timeout -s TERM 570`; inside, the driver's deadline is 510 s and the stop file is
#     written at 535 s, so the limit of 570 s is met by the driver's own end. GNU timeout sends its SIGTERM to the
#     body AND to the driver (its process group): both catch it (the driver's handler is its stop route);
#   - resume: an arm whose <case>-<arm>/DONE and mp4 exist is skipped by the driver; with every arm done nothing opens.
# Kernel sources as job1779.sh: TT_METAL_HOME is the lane's build copy (it holds ttnn/ and tt_metal/ of its commit),
# TT_METAL_KERNEL_PATH is the staged tree (only models/ kernels are looked up there; the staged tree has no tt_metal/,
# so it cannot be TT_METAL_HOME).
# The caller holds the lane's lock on the project host:
#   ttp lock --timeout 900 yyz2-c21u08 -- bash tt-project/t1792/devsend1792.sh run text
# A stop from outside: the file dev-out/<case>/stop-request (devsend1792.sh stop CASE), or SIGTERM to this body. The
# stop goes to the driver as its stop file, SIGTERM follows 4 s later if the driver catches it, a stack dump
# (SIGUSR1) at 8 s, never SIGKILL: the driver closes the device itself and this body waits for it.
# No sudo, no reset, no chip tool, no disk checks.
# Exit: 0 every arm done, 7 stopped on time (send it again: the finished arms stay), 6 failed or an arm ran the wrong
# keys (ROWS-FAILED), 75 busy or HOLD, 76 a live soak, 4 fewer than 32 chips, 3 a file is missing, 2 usage,
# 124 the 570 s limit ended the body (its own code is then in dev-out/<case>/rc).
set -uo pipefail
K=/mnt/raid/smarton/fasth3-t1792/dev; OB=/mnt/raid/smarton/fasth3-t1792/dev-out
ENVF=tasks/served-sol5d1-46dfa072d6a5-a29b7b89691c.env
if [ "${1:-}" != --body ]; then
  case ${1:-} in text|fl|text4|fl4) ;; *) echo "usage: devjob1792.sh text|fl|text4|fl4 [noplain]"; exit 2 ;; esac
  case ${2:-} in ''|noplain) ;; *) echo "usage: devjob1792.sh text|fl|text4|fl4 [noplain]"; exit 2 ;; esac
  exec timeout -s TERM 570 bash "$0" --body "$1" "${2:-}"
fi
# text4 / fl4 (order o885): the card's 4-step grid, in a folder of its own (dev-out/text4, dev-out/fl4), with task
# 1801's drive1801.py as the base (drive1779 with the clip's own forward count) and the arms dense, s23 (sparse on
# forwards 2-3) and s24 (sparse on forwards 2-4)
CA=${2:-}; PLAIN=1; [ "${3:-}" != noplain ] || PLAIN=0
case $CA in text) CASE=text; SCENE=st1; FW=6 ;; fl) CASE=fl; SCENE=ex4; FW=6 ;; text4) CASE=text; SCENE=st1; FW=4 ;;
fl4) CASE=fl; SCENE=ex4; FW=4 ;; *) echo "usage: devjob1792.sh text|fl|text4|fl4 [noplain]"; exit 2 ;; esac
if [ $FW = 4 ]; then BDRV=drive1801.py; else BDRV=drive1779.py; fi
case $(hostname -s) in
bh-glx-803-c21u08) T=/mnt/raid/smarton/fasth3-c21u08 ;;
*) echo "devjob1792: this is $(hostname -s), not yyz2-c21u08"; exit 2 ;;
esac
BUDGET=540   # the inner budget: driver deadline at BUDGET - 30, stop file at BUDGET - 5; the outer limit is 570 s
OUT=$OB/$CA; ROOT=$OUT/run; LABEL=t1792$CASE-served; START=$(date +%s); JOB=t1792$CA-$(date +%m%d%H%M%S)
if [ $FW = 4 ]; then ARMS="dense s23 s24"; else ARMS="dense t2 nv"; fi; [ $PLAIN = 0 ] || ARMS="$ARMS plain"
mkdir -p $OUT || exit 3
job_say() { local m; m="devjob1792 $CA $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; echo "$m" >> $OUT/job.log; echo "$m"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }  # a sleep that a trapped signal ends at once
holders() {  # read only: a process with a chip open (same account: by open file), or a chip tool by its name
  local d p c
  for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" != $$ ] || continue
    c=$( { tr '\0' ' ' < $d/cmdline; } 2> /dev/null | cut -c1-110)
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $c"
    else
      case $c in *tt-smi*|*tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;; esac
    fi
  done
  return 0
}
soak() {  # the log folder of each live soak run (Quad's tray test: reliability.sh in a traytest-land folder)
  local d p
  for d in ${T%/*}/traytest-land-*/relwork/log; do
    [ -s $d/reliability.pid ] || continue
    p=$(head -n 1 $d/reliability.pid | cut -d' ' -f1 | tr -dc 0-9); [ -n "$p" ] && [ -d /proc/$p ] || continue
    case "$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)" in *reliability.sh*) echo $d ;; esac
  done
}
fin() { echo "$1" > $OUT/rc; [ "$1" != 0 ] || date -u +%FT%TZ > $OUT/DONE; rm -f $OUT/pid; exit "$1"; }  # only once the lock is ours
[ -e $T/READY ] || { job_say "the lane has no READY file: nothing opened"; exit 3; }
[ ! -e $T/HOLD ] || { job_say "the lane has a HOLD file: nothing opened"; exit 75; }
for f in $T/in/frames/ex4-first.png $T/in/frames/ex4-last.png $T/models/minimax-h3/model_index.json \
  $T/models/flash/fl2va_bf16/config.json $T/models/flash/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json \
  $T/venv/bin/python $K/drive1792.py $K/$BDRV $K/cases1762t.json $K/$ENVF $K/pictures.sha256 $K/MANIFEST.sha256; do
  [ -s $f ] || { job_say "missing: $f; nothing opened"; exit 3; }
done
# the small files of the kit are the staged ones (the tree is checked whole by `devsend1792.sh send`)
(cd $K && grep -E '  \./(devjob1792\.sh|drive1792\.py|drive1779\.py|drive1801\.py|cases1762t\.json|pictures\.sha256|tasks/[A-Za-z0-9_.-]+\.env)$' MANIFEST.sha256 > $OUT/kit.sha256 \
  && [ "$(grep -c . $OUT/kit.sha256)" = 7 ] && sha256sum -c --quiet $OUT/kit.sha256 > $OUT/kit.check 2>&1) \
  || { job_say "REFUSED: the kit's small files are not the staged ones ($(head -n 2 $OUT/kit.check 2> /dev/null | tr '\n' ' ' | cut -c1-200)); nothing opened"; exit 3; }
grep -q '# READY1205' $K/$BDRV && grep -q '# READY1739C' $K/$BDRV && grep -q '^# END1739C' $K/$BDRV \
  || { job_say "the driver copy $BDRV is not whole"; exit 3; }
grep -q '^test_t1205 = ' $K/drive1792.py || { job_say "the driver copy drive1792.py is not whole"; exit 3; }
grep -q "\"$SCENE\":" $K/cases1762t.json || { job_say "cases1762t.json has no \"$SCENE\"; nothing opened"; exit 3; }
# the env file: the six lines of task 1779's Sol worker file, each once, these values, nothing else
EXTRA=(); odd=; W=$K/tree-unset; BK=; ntr=0; nbk=0
sa=; st=; sd=; sl=; nsa=0; nst=0; nsd=0; nsl=0
while IFS= read -r l; do
  case $l in
  '') ;;
  T1593_TREE=tree-[0-9a-f]*) W=$K/${l#T1593_TREE=}; ntr=$((ntr + 1)); EXTRA+=("$l") ;;
  T1700_BUILD=*) BK=${l#T1700_BUILD=}; nbk=$((nbk + 1)); EXTRA+=("$l") ;;
  H3_SOL_ATTN=*) sa=${l#*=}; nsa=$((nsa + 1)); EXTRA+=("$l") ;;
  H3_SOL_TAU=*) st=${l#*=}; nst=$((nst + 1)); EXTRA+=("$l") ;;
  H3_SOL_DENSE_STEPS=*) sd=${l#*=}; nsd=$((nsd + 1)); EXTRA+=("$l") ;;
  H3_SOL_DENSE_LAYERS=*) sl=${l#*=}; nsl=$((nsl + 1)); EXTRA+=("$l") ;;
  *) odd="$odd '$l'" ;;
  esac
done < $K/$ENVF
[ -z "$odd" ] || { job_say "REFUSED: the env file has lines this job does not take:$odd; nothing opened"; exit 3; }
sgot="$ntr|$nbk|$nsa:$sa|$nst:$st|$nsd:$sd|$nsl:$sl"; swant='1|1|1:1|1:1.25|1:1|1:0'
[ "$sgot" = "$swant" ] || { job_say "REFUSED: the env file has (tree lines | build lines | lines:value of H3_SOL_ATTN | H3_SOL_TAU | H3_SOL_DENSE_STEPS | H3_SOL_DENSE_LAYERS) '$sgot', wanted '$swant'; nothing opened"; exit 3; }
[[ ${W##*/} =~ ^tree-[0-9a-f]{12}$ ]] && [ -s $W/COMMIT ] || { job_say "no staged tree $W"; exit 3; }
[ "$(head -c 12 $W/COMMIT)" = "${W##*/tree-}" ] || { job_say "REFUSED: $W/COMMIT does not start with ${W##*/tree-}; nothing opened"; exit 3; }
[ "$BK" = a29b7b89691c ] || { job_say "REFUSED: T1700_BUILD is '$BK', this job runs the lane's build a29b7b89691c only; nothing opened"; exit 3; }
B=$T/build-$BK; JIT=$T/cache/jit
[ -e $T/DONE-build-$BK ] && [ -s $B/ttnn/ttnn/_ttnn.so ] || { job_say "no finished build $B (marker DONE-build-$BK and ttnn/ttnn/_ttnn.so); nothing opened"; exit 3; }
for d in $T/home $JIT $T/cache/dit; do [ -d $d ] || { job_say "missing lane folder $d (not made here); nothing opened"; exit 3; }; done
# the keys must be code of the staged tree: a key the tree does not read would run something else under the arm's name
PD=$W/models/tt_dit/pipelines/minimax_h3; TF=$W/models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py
unread() { job_say "REFUSED: ${W##*/} has no $1 in ${2#$W/}: the arms would not run what their names say; nothing opened"; exit 3; }
for k in H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SPARSE_STEPS_JOB H3_SOL_DENSE_JOB; do grep -qs $k $PD/policy.py || unread $k $PD/policy.py; done
grep -qs 'def set_sol_request' $TF || unread "'def set_sol_request'" $TF
grep -qs 'transformer.set_sol_request(' $PD/pipeline_minimax_h3.py || unread "'transformer.set_sol_request('" $PD/pipeline_minimax_h3.py
grep -qs 'def _is_sol_dense_step' $PD/pipeline_minimax_h3.py || unread "'def _is_sol_dense_step'" $PD/pipeline_minimax_h3.py
[ -s $W/pytest.ini ] && [ -d $W/models/tt_dit/tests/models/minimax_h3 ] || { job_say "the staged tree $W is not whole"; exit 3; }
# the lane's pictures are the ones the CPU reference was given (sha256 lines staged from the project host)
psum=$(cd $T/in/frames && sha256sum ex4-first.png ex4-last.png 2> /dev/null)
if [ "$psum" != "$(cat $K/pictures.sha256)" ]; then
  if [ $CASE = fl ]; then job_say "REFUSED: the lane's ex4-first.png / ex4-last.png are not the reference's pictures (pictures.sha256); nothing opened"; exit 3; fi
  job_say "note: the lane's ex4 pictures differ from pictures.sha256 (the text case does not use them)"
fi
todo=; for a in $ARMS; do [ -e $OUT/$CASE-$a/DONE ] || todo="$todo $a"; done
[ -n "$todo" ] || { job_say "DONE: every arm ($ARMS) has its DONE file, nothing opened"; exit 0; }
[ ! -e $OUT/stop-request ] || { job_say "the file stop-request is there (remove it to run), nothing opened"; exit 7; }
exec 9> $T/job.lock
flock -n 9 || { job_say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
rm -f $OUT/rc $OUT/DONE
# a soak that is live and has not handed the box over: nothing opened
for d in $(soak); do [ -e $d/YIELDED ] || { job_say "SOAK live and not handed over ($d); nothing opened"; fin 76; }; done
H=$(holders)
if [ -n "$H" ]; then job_say "not started, the chips are held:"; echo "$H" | head -n 8 | tee -a $OUT/job.log; fin 75; fi
# all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { job_say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; fin 4; }
mkdir -p $ROOT $OUT/tmp || fin 3
DL=$((START + BUDGET - 30))
TD=$W/models/tt_dit/tests/models/minimax_h3
cd $OUT || fin 3
left=$((DL - $(date +%s)))
BASE=(PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$OUT/tmp LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$T/cache/dit
  MINIMAX_H3_DYNAMIC_LENGTH=0)
DRV=$TD/drive_t1792_$CA.py; LOG=$OUT/driver.log; KEY=test_t1205
cp $K/drive1792.py $DRV || fin 3
rm -f $ROOT/stopped $ROOT/done
# the served Flash load of job1779.sh (T1712_SERVED=1, neither off key, T1700_ARM=served) plus the env file's lines;
# drive1792.py sets T1205_PLAN and each arm's per-job key itself
RUN=(MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  MINIMAX_H3_FLASH_PATH=$T/models/flash T1712_OFF_KEYS=unset T1712_SERVED=1
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$K/cases1762t.json T1205_FRAME=$T/in/frames/ex4-first.png
  T1205_END=$T/in/frames/ex4-last.png T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL
  T1205_JOB=$JOB T1205_FIRST=flash T1205_STOP_FILE=$OUT/stop "${EXTRA[@]}" T1700_ARM=served T1700_BUILD=$BK
  T1792_CASE=$CASE T1792_OUT=$OUT T1792_BASE=$K/$BDRV T1792_PLAIN=$PLAIN T1792_FORWARDS=$FW)
job_say "start $JOB: arms to do:$todo; $left s to the driver's deadline, tree $(head -c 12 $W/COMMIT) (${W#$K/}), ${B##*/}, kernel cache ${JIT#$T/}, load $(cut -d' ' -f1 /proc/loadavg)"
STOPF=$OUT/stop; rm -f $STOPF; echo $$ > $OUT/pid
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# env execs nice, nice execs python: $! is the driver itself (nothing in between)
env -i "${BASE[@]}" "${RUN[@]}" nice -n 5 \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k $KEY > $LOG 2>&1 &
PID=$!
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ -e $OUT/stop-request ]; then WHY="TERMED the file stop-request"
    elif [ $now -ge $((START + BUDGET - 5)) ]; then WHY="STOPPED the budget of $BUDGET s"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; job_say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
    [ $((i % 240)) = 0 ] && job_say "running $((now - START)) s"
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    job_say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    job_say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); job_say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
rm -f $DRV $OUT/stop-request
cat $LOG >> $OUT/driver-all.log
passed=$(grep -acE '^=+ 1 passed' $LOG)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1205 stopped before the device open' $LOG; then skipped=$(grep -acE '^=+ 1 skipped' $LOG); fi
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $LOG | head -n 3 | cut -c1-300; }
grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1205 warm|T1792 ' $LOG | tail -n 24 | cut -c1-420
# what each arm ran is judged by drive1792.py's own line (drive1779's `T1762 tail` rule knows dense tails only: its
# ok=False for the nv and plain clips is expected and not counted)
aok=$(grep -ac 'T1792 arm .* ok=True' $LOG); ano=$(grep -ac 'T1792 arm .* ok=False' $LOG)
nclip=$(grep -ac 'T1205 clip' $LOG)
nsch=$(grep -a 'T1205 clip' $LOG | grep -ac '"sol_schedule": "SolSchedule(tau=1.25, dense_steps=1, dense_layers=0, ')
have=; miss=; for a in $ARMS; do if [ -e $OUT/$CASE-$a/DONE ]; then have="$have $a"; else miss="$miss $a"; fi; done
job_say "arms: 'T1792 arm' lines ok=True $aok, ok=False $ano; $nsch of $nclip clip lines with SolSchedule(tau=1.25, dense_steps=1, dense_layers=0); DONE files:${have:- none}; without:${miss:- none}"
job_say "end $JOB after $(($(date +%s) - START)) s, rc $rc"
if [ "$ano" != 0 ]; then
  echo "$JOB $(grep -a 'T1792 arm .* ok=False' $LOG | cut -c1-400 | tr '\n' ' ')" >> $OUT/ROWS-FAILED
  job_say "ROWS FAILED: $ano arms are not what their names say or their dump is not whole (written to $OUT/ROWS-FAILED; the arms with a DONE file stay)"; fin 6
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $ROOT/done ] && [ -z "$miss" ]; then
  job_say "DONE: rows $(grep -c . $OUT/rows.jsonl 2> /dev/null) in $OUT/rows.jsonl"; fin 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && { [ -n "$WHY" ] || [ -e $ROOT/stopped ]; }; then
  job_say "STOPPED on time, send it again (the finished arms stay): ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; fin 7
fi
job_say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $LOG | cut -c1-300
fin 6
