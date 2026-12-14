#!/bin/bash
# job1895.sh (task 1895: job1882.sh with the kit folder t1895, drive1895.py, cases1895.json and per-scene pictures,
# see tt-project/t1895/mk1895.py). Below, the text of job1882.sh (task 1882; mark `job1882`): tt-project/t1847 job1847.sh for the arm "nvsched": NVIDIA's Sol schedule on
# Flash (forwards 1-2 dense, the rest sparse, tau 1.25, blocks 0, 1, 45, 46 of 47 dense). The kit folder is
# <lane folder>/t1882 (drive1882.py, cases1882.json, tasks/, out/, jobs/); the tree stays t1847/tree-<commit>.
# Where a comment below says drive1847.py or cases1847.json, read drive1882.py and cases1882.json.
# job1847.sh (task 1847): tt-project/t1839/job1839.sh with the kit folder <lane folder>/t1847 (drive1847.py = drive1839.py,
# cases1847.json = cases1839.json), the holder check reading line ends as blanks and the broker's device mask passed on.
# job1762t.sh (task 1762, dense-tail arms; mark `job1762t`): job1762c.sh with the driver drive1847.py and the
# prompts cases1847.json (cases1762.json plus task 1526's ex4, the first+last prompt of task 1736's clips). A clip
# token ending in -d<n> runs its last n forwards dense as well (T1 = -d1, T2 = -d2); after the run each clip's
# line `T1762 tail ... ok=` must say True, else ROWS-FAILED. Nothing else differs from job1762c.sh, whose text follows.
# job1762c.sh (task 1762): a copy of tt-project/t1739/job1739c.sh (arm sol5d1) for the still-camera text scenes st1,
# st2, st3. Changed, each place marked `job1762`: the kit's folder on the lane is <lane folder>/t1847 (driver
# drive1847.py, tasks/, the staged tree, out/, jobs/, stop/), and the prompts are t1847/cases1847.json (the plan's
# scenes are checked in it). The lane's in/cases.json and the folders of other tasks are not written. Where the text
# below says t1712/, job1712.sh or drive1739c.py, read t1847/, job1762.sh and drive1847.py.
# job1739c.sh (task 1739): a copy of tt-project/t1712/job1712.sh for ONE arm, "sol5d1" of the as-served Flash text row:
# the served Flash load (label ending in -served, model flash) plus H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1
# T1736_SOL_ALL=1 (task 1736's arm). Staged beside job1712.sh as <lane folder>/t1712/job1739c.sh with its driver
# <lane folder>/t1712/drive1739c.py. Every other row goes through job1712.sh; this script refuses it. Changed against
# job1712.sh, each place marked `job1739c`: the driver file; the arm gate; the four keys in the env file (required,
# once each, with exactly those values); the tree check for them; a label folder with another arm's files is refused;
# after the run, each clip must show the schedule and the request handed to every block, else ROWS-FAILED (exit 6).
# The stop path, the budget, the lock and the exit codes are job1712.sh's. `stop <tag>` of a job started here goes
# through this script (it matches the job body by this file's name). The env file: under t1712/tasks/, the lines
# of served-<tree key>-<build>.env and the four key lines, nothing else. What follows is job1712.sh's text.
#
# Lane side of task 1700 (a lane box has no broker): one process as a direct run. A copy of task 1686's job1686.sh.
# Everything of ours lives in <lane folder>/t1700/ (the staged tree, out/, jobs/, tasks/, stop/, cache/); the lane must
# have its READY file; a label is done when the timed clips of THIS plan exist.
# Arms, by the label's ending (the longest ending counts), each with the keys its env file must hold, once each
# (anything else is refused, nothing opened):
#   -stock           no key
#   -lofi-56         MINIMAX_H3_SDPA_LOFI_FORWARDS=5,6
#   -lofi-456        MINIMAX_H3_SDPA_LOFI_FORWARDS=4,5,6     (task 1700's arm E)
#   -lofi-3456       MINIMAX_H3_SDPA_LOFI_FORWARDS=3,4,5,6   (task 1700's arm F)
#   -lofi-last       MINIMAX_H3_SDPA_LOFI_FORWARDS=6
#   -lr23            MINIMAX_H3_LOWRES_STEPS=1  MINIMAX_H3_LOWRES_SCALE=2/3
#   -lr23-lofi-56    MINIMAX_H3_LOWRES_STEPS=1  MINIMAX_H3_LOWRES_SCALE=2/3  T1700_FORCE_LOFI=5,6
#   -lr23-lofi-last  MINIMAX_H3_LOWRES_STEPS=1  MINIMAX_H3_LOWRES_SCALE=2/3  T1700_FORCE_LOFI=6
#   -blocks          T1700_BLOCK_LOFI=5,6 or =6   (seconds only: the plan's block tokens bA..bF switch the keys inside
#                    the one process; its label is run once, see `blocks` below)
# Without a MINIMAX_H3_LOWRES_STEPS line the process runs with MINIMAX_H3_LOWRES_STEPS=0 (the stage off, as task 1686's
# stock). T1700_FORCE_LOFI is the driver's own key: the pipeline's LoFi key does nothing on the 5-step full-size stage
# after a low-res forward, so the driver sets those forwards to LoFi itself (drive_flash1700.py).
# The env file (t1700/tasks/<arm>-<tree key>-<build>.env) may hold only: T1593_TREE=tree-<12 hex> (the staged Python
# tree), T1700_BUILD=<12 hex> (the lane's build-<key>; without the line a29b7b89691c), T1700_KSRC=<file under
# t1700/tasks/> (sha256 list of the build's kernel sources that differ from a29b7b89691c; required for another build
# and checked in build-<key> before the device opens), T1588_BUILD=1 and the arm's keys.
# blocks: a label with timed clips of a blocks run is not run again (one process, or the table would mix two loads); a
# run the clock cut short keeps its clips and ends as DONE, said in its end line.
# Kernel sources: ttnn/cpp and tt_metal kernels and their headers are read from build-<key> (TT_METAL_HOME);
# TT_METAL_KERNEL_PATH is the staged tree and serves only the kernels under models/. A build other than
# a29b7b89691c has its own kernel cache, t1700/cache/jit-<key> (two builds in one cache recompile each other's work).
# The caller holds the lane's lock on the project host:
#   ttp lock <lane> -- ssh -o BatchMode=yes <lane> <lane folder>/t1700/job1700.sh \
#     flash <tag> <budget s, 150..570> <label ending in an arm> <plan> <file under t1700/tasks/>
#   ... job1700.sh stop <tag>   (SIGTERM to that job's body only; its loop stops the driver)
#   ... job1700.sh holders     (read only: who has a chip open)
# No reset, no chip write, no sudo. 570 s at most: the driver stops at its deadline (exit 7 = send it again, the
# clips done and the caches stay). A stop (a signal to this body, `stop <tag>`, the file t1700/stop/<tag> or the
# budget) goes to the driver as its stop file, SIGTERM follows 4 s later, a stack dump (SIGUSR1) at 8 s, never SIGKILL
# (t1658: the stop path of commit 610bb9728a6a). The body waits for the driver's own device close; only this job's
# own driver, and by `stop` its own job body, is ever signalled, by pid.
# Exit: 0 done, 7 stopped on time, 6 the arm failed (or ran the wrong keys: ROWS-FAILED), 75 busy, 4 fewer than 32
# chips, 3 a file is missing or the env file is not the arm's, 2 usage.
set -uo pipefail
MODE=${1:?flash, soak, stop or holders}; JOB=${2:-x}; BUDGET=${3:-570}; LABEL=${4:-}; PLAN=${5:-}; MORE=${6:-}; FIRST=${7:-flash}
case $(hostname -s) in
bh-glx-803-c21u08) T=/mnt/raid/smarton/fasth3-c21u08 ;;
bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
*) echo "job1700: this is $(hostname -s), not yyz2-c21u08 or yyz2-d30u08"; exit 2 ;;
esac
Q=$T/t1700; BK=a29b7b89691c; W=$Q/tree-unset; P=$T/t1895; O=$P/out   # W: only from the env file's T1593_TREE line; BK: its T1700_BUILD line; job1762: P
START=$(date +%s)
job_say() { echo "job1700 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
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
    c=$( { tr '\0\n' '  ' < $d/cmdline; } 2> /dev/null | cut -c1-110)   # job1847: a command line may hold line ends
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $c"
    else
      case $c in *tt-smi*|*tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;; esac
    fi
  done
  return 0
}
if [ $MODE = holders ]; then
  H=$(holders); echo "${H:-holders: none}" | head -n 8
  job_say "chips $(ls /dev/tenstorrent | grep -c '^[0-9]'), load $(cut -d' ' -f1-3 /proc/loadavg), READY $([ -e $T/READY ] && echo yes || echo NO)"
  exit 0
fi
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
if [ $MODE = stop ]; then  # the caller's stop: SIGTERM to that job's body only; its loop below stops the driver
  p=$(cat $P/jobs/$JOB/pid 2> /dev/null); case $p in ''|*[!0-9]*) job_say "stop $JOB: no such job"; exit 3 ;; esac
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"${0##*/} flash $JOB "*) ;; *) job_say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  job_say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
soak() {  # the log folder of each live soak run (Quad's tray test: reliability.sh in a traytest-land folder)
  local d p
  for d in ${T%/*}/traytest-land-*/relwork/log; do
    [ -s $d/reliability.pid ] || continue
    p=$(head -n 1 $d/reliability.pid | cut -d' ' -f1 | tr -dc 0-9); [ -n "$p" ] && [ -d /proc/$p ] || continue
    case "$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)" in *reliability.sh*) echo $d ;; esac
  done
}
if [ $MODE = soak ]; then
  # The soak gate of tt-project/t1667/job1667.sh, as a step of its own under the lane's lock, before the arms: the
  # soak resets the chips at each step and does not always hold the lock. Quad's side writes it a yield request for
  # the lock's holder; it ends its step, resets and writes YIELDED. Wait at most 300 s with nothing opened, then 76
  # (the chain sends the job again, three times at most). 0: no live soak, or it handed the box over.
  exec 9> $T/job.lock
  flock -n 9 || { job_say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
  TERMED=; trap 'TERMED=1' TERM HUP INT
  G0=$(date +%s); SEEN=0; SOAKD=
  while :; do
    SOAKD=$(soak | head -n 1); [ -n "$SOAKD" ] || break
    now=$(date +%s)
    if [ -e $SOAKD/YIELDED ]; then
      [ $SEEN != 0 ] || SEEN=$now
      case "$(sed -n 's/^who=//p' $SOAKD/YIELDED 2> /dev/null | head -n 1)" in *1700*) break ;; esac
      [ $((now - SEEN)) -lt 150 ] || break
    else SEEN=0; fi
    [ -z "$TERMED" ] || { job_say "STOPPED on time, send it again: a signal while waiting for the soak; nothing opened"; exit 7; }
    if [ $((now - G0)) -ge 300 ]; then
      job_say "SOAK not handed over after $((now - G0)) s: $SOAKD has no YIELDED for this hold; nothing opened"
      exit 76
    fi
    sleep 5
  done
  if [ -n "$SOAKD" ]; then job_say "soak gate: $SOAKD handed the box over ($(head -n 3 $SOAKD/YIELDED 2> /dev/null | tr '\n' ' ')) after $(($(date +%s) - G0)) s of this hold"
  else job_say "soak gate: no live soak on this box"; fi
  exit 0
fi
[ $MODE = flash ] || { echo "flash, soak, stop or holders"; exit 2; }
case $FIRST in flash|hyperflow|lightx2v) ;; *) echo "model: flash, hyperflow or lightx2v"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $LABEL in  # the longest ending first
*-lr23-lofi-56) ARM=lr23-lofi-56 ;; *-lr23-lofi-last) ARM=lr23-lofi-last ;; *-lofi-3456) ARM=lofi-3456 ;;
*-lofi-456) ARM=lofi-456 ;; *-lofi-56) ARM=lofi-56 ;;
*-lofi-last) ARM=lofi-last ;; *-lr23) ARM=lr23 ;; *-stock) ARM=stock ;; *-served) ARM=served ;; *-blocks) ARM=blocks ;;
*) echo "label must end in -stock, -served, -lofi-56, -lofi-456, -lofi-3456, -lofi-last, -lr23, -lr23-lofi-56, -lr23-lofi-last or -blocks"; exit 2 ;;
esac
# job1739c: only the served Flash load runs here, as arm sol5d1
[ $ARM = served ] && [ $FIRST = flash ] || { echo "job1739c.sh runs only arm sol5d1 of the served Flash row (a label ending in -served, model flash); every other row goes through job1712.sh"; exit 2; }
case $PLAN in ''|*[!a-zA-F0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, and the block tokens bA..bF, joined by commas"; exit 2 ;; esac
case $ARM:,$PLAN in
blocks:,b[A-F],*) ;;
blocks:*) echo "plan of the blocks arm: it starts with a block token (bA to bF)"; exit 2 ;;
*,b[A-F],*|*,b[A-F]) echo "plan: a block token (bA..bF) is the blocks arm's alone"; exit 2 ;;
esac
[ -n "$MORE" ] || { echo "the env file under t1700/tasks/ is required (it names the staged tree)"; exit 2; }
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $Q/tasks"; exit 2 ;; esac
[ -s $T/t1895/tasks/$MORE ] && { Q=$T/t1895; W=$Q/tree-unset; }   # job1882   # job1762: task 1762's own env file and tree (yyz2-c21u08) when it is there; else task 1700's
[ -e $T/READY ] || { job_say "the lane has no READY file: nothing opened"; exit 3; }
# job1762: the driver and the cases file in this list are task 1762's (the lane's in/cases.json is not read)
for f in DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base in/cases.json in/frames/ex4-first.png \
  in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json \
  models/flash/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json t1895/drive1895.py t1895/cases1895.json \
  ${Q#$T/}/tasks/$MORE; do
  [ -e $T/$f ] || { job_say "missing: $f; nothing opened"; exit 3; }
done
# job1739c: the driver is drive1739c.py (drive1712.py plus T1736_SOL_ALL); its three marks must be there
# job1762: the driver is drive1847.py (drive1739c.py plus the scenes st1, st2, st3), same three marks
grep -q '# READY1205' $P/drive1895.py && grep -q '# READY1739C' $P/drive1895.py && grep -q '^# END1739C' $P/drive1895.py && grep -q '# READY1882' $P/drive1895.py && grep -q '# READY1895' $P/drive1895.py \
  || { job_say "the driver copy drive1895.py is not whole"; exit 3; }   # job1762
for k in ${PLAN//,/ }; do case $k in b[A-F]) continue ;; esac; s=${k#w}; s=${s#[hl]}; s=${s%%s-n*}; grep -q "\"$s\":" $P/cases1895.json || { job_say "the plan has scene $s and t1847/cases1847.json has no \"$s\"; nothing opened"; exit 3; }; done   # job1762: every scene of the plan is in task 1762's cases file
# job1895: one scene per job (the driver takes one picture pair per process); its pictures are this task's
SC=; for k in ${PLAN//,/ }; do s=${k#w}; s=${s#[hl]}; s=${s%%s-n*}; [ -n "$SC" ] || SC=$s; [ "$s" = "$SC" ] || { job_say "job1895: one scene per job, the plan has $SC and $s; nothing opened"; exit 3; }; done
[ -s $P/frames/$SC-first.png ] && [ -s $P/frames/$SC-last.png ] || { job_say "job1895: no pictures of scene $SC under $P/frames; nothing opened"; exit 3; }
# the env file: only the lines named at the top; the arm's keys must be there, once each, and no other key
EXTRA=(); odd=; KS=; lf=; lst=; lsc=; fo=; bl=; nl=0; ns=0; nc=0; nf=0; nb=0
sa=; st=; sd=; sl=; nsa=0; nst=0; nsd=0; nsl=0; se=; nse=0   # job1739c: the four keys of arm sol5d1
while IFS= read -r l; do
  case $l in
  '') ;;
  T1593_TREE=tree-[0-9a-f]*) W=$T/t1847/${l#T1593_TREE=}; EXTRA+=("$l") ;;   # job1882: the staged tree of task 1847
  T1700_BUILD=*) BK=${l#T1700_BUILD=}; EXTRA+=("$l") ;;
  T1700_KSRC=*) KS=${l#T1700_KSRC=}; EXTRA+=("$l") ;;
  T1588_BUILD=1) EXTRA+=("$l") ;;
  MINIMAX_H3_SDPA_LOFI_FORWARDS=*) lf=${l#*=}; nl=$((nl + 1)); EXTRA+=("$l") ;;
  MINIMAX_H3_LOWRES_STEPS=*) lst=${l#*=}; ns=$((ns + 1)); EXTRA+=("$l") ;;
  MINIMAX_H3_LOWRES_SCALE=*) lsc=${l#*=}; nc=$((nc + 1)); EXTRA+=("$l") ;;
  T1700_FORCE_LOFI=*) fo=${l#*=}; nf=$((nf + 1)); EXTRA+=("$l") ;;
  T1700_BLOCK_LOFI=*) bl=${l#*=}; nb=$((nb + 1)); EXTRA+=("$l") ;;
  H3_SOL_ATTN=*) sa=${l#*=}; nsa=$((nsa + 1)); EXTRA+=("$l") ;;   # job1739c: these four
  H3_SOL_TAU=*) st=${l#*=}; nst=$((nst + 1)); EXTRA+=("$l") ;;
  H3_SOL_DENSE_STEPS=*) sd=${l#*=}; nsd=$((nsd + 1)); EXTRA+=("$l") ;;
  H3_SOL_DENSE_LAYERS=*) sl=${l#*=}; nsl=$((nsl + 1)); EXTRA+=("$l") ;;
  T1882_EDGE_LAST=*) se=${l#*=}; nse=$((nse + 1)); EXTRA+=("$l") ;;   # job1882
  *) odd="$odd '$l'" ;;
  esac
done < $Q/tasks/$MORE
[ -z "$odd" ] || { job_say "REFUSED: the env file $MORE has lines no arm of task 1700 may set:$odd; nothing opened"; exit 3; }
# <lines>:<value> of MINIMAX_H3_SDPA_LOFI_FORWARDS | MINIMAX_H3_LOWRES_STEPS | MINIMAX_H3_LOWRES_SCALE | T1700_FORCE_LOFI | T1700_BLOCK_LOFI
case $ARM in
stock|served) want='0:|0:|0:|0:|0:' ;;
lofi-56) want='1:5,6|0:|0:|0:|0:' ;;
lofi-456) want='1:4,5,6|0:|0:|0:|0:' ;;
lofi-3456) want='1:3,4,5,6|0:|0:|0:|0:' ;;
lofi-last) want='1:6|0:|0:|0:|0:' ;;
lr23) want='0:|1:1|1:2/3|0:|0:' ;;
lr23-lofi-56) want='0:|1:1|1:2/3|1:5,6|0:' ;;
lr23-lofi-last) want='0:|1:1|1:2/3|1:6|0:' ;;
blocks) want='0:|0:|0:|0:|1:5,6'; [ "$bl" != 6 ] || want='0:|0:|0:|0:|1:6' ;;
esac
got="$nl:$lf|$ns:$lst|$nc:$lsc|$nf:$fo|$nb:$bl"
if [ "$got" != "$want" ]; then
  job_say "REFUSED: arm $ARM, but the env file $MORE has (lines:value of LOFI_FORWARDS | LOWRES_STEPS | LOWRES_SCALE | FORCE_LOFI | BLOCK_LOFI) '$got', the arm wants '$want'; nothing opened"
  exit 3
fi
# job1739c: <lines>:<value> of H3_SOL_ATTN | H3_SOL_TAU | H3_SOL_DENSE_STEPS | T1736_SOL_ALL, each line once, these values
sgot="$nsa:$sa|$nst:$st|$nsd:$sd|$nsl:$sl|$nse:$se"; swant='1:1|1:1.25|1:2|1:2|1:2'   # job1882: + H3_SOL_DENSE_LAYERS=2, T1882_EDGE_LAST=2
if [ "$sgot" != "$swant" ]; then
  job_say "REFUSED: arm sol5d1, but the env file $MORE has (lines:value of H3_SOL_ATTN | H3_SOL_TAU | H3_SOL_DENSE_STEPS | T1736_SOL_ALL) '$sgot', the arm wants '$swant'; nothing opened"
  exit 3
fi
[[ ${W##*/} =~ ^tree-[0-9a-f]{12}$ ]] && [ -s $W/COMMIT ] || { job_say "no staged tree $W"; exit 3; }
[[ $BK =~ ^[0-9a-f]{12}$ ]] || { job_say "T1700_BUILD is 12 hex digits, not '$BK'"; exit 3; }
B=$T/build-$BK
[ -e $T/DONE-build-$BK ] && [ -s $B/ttnn/ttnn/_ttnn.so ] || { job_say "no finished build $B (marker DONE-build-$BK and ttnn/ttnn/_ttnn.so); nothing opened"; exit 3; }
# the arm's keys must be code of the staged tree: a key the tree does not read would run stock under the arm's name
# without an error. The force arms need the two hooks the driver wraps and the model's own setter.
PD=$W/models/tt_dit/pipelines/minimax_h3; TF=$W/models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py
unread() { job_say "REFUSED: ${W##*/} has no $1 in ${2#$W/}: arm $ARM would not run what its name says; nothing opened"; exit 3; }
case $ARM in lofi-*|blocks)
  grep -qs MINIMAX_H3_SDPA_LOFI_FORWARDS $PD/pipeline_minimax_h3_flash.py || unread MINIMAX_H3_SDPA_LOFI_FORWARDS $PD/pipeline_minimax_h3_flash.py ;;
esac
case $ARM in lr23*|blocks)
  # the scale's key name is policy.py's; the pipeline reads it as LOWRES_SCALE_ENV
  for k in MINIMAX_H3_LOWRES_STEPS LOWRES_SCALE_ENV; do grep -qs $k $PD/pipeline_minimax_h3.py || unread $k $PD/pipeline_minimax_h3.py; done
  grep -qs MINIMAX_H3_LOWRES_SCALE $PD/policy.py || unread MINIMAX_H3_LOWRES_SCALE $PD/policy.py ;;
esac
case $ARM in lr23-lofi-*|blocks)
  grep -qs 'def _before_denoise' $PD/pipeline_minimax_h3.py || unread "'def _before_denoise'" $PD/pipeline_minimax_h3.py
  grep -qs 'def _before_step' $PD/pipeline_minimax_h3.py || unread "'def _before_step'" $PD/pipeline_minimax_h3.py
  grep -qs 'def set_sdpa_matmul_fidelity' $TF || unread "'def set_sdpa_matmul_fidelity'" $TF ;;
esac
# job1739c: the tree must read the three Sol-Attn keys, and have the function the driver replaces, the one that
# function calls, and the pipeline's call of it
for k in H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SPARSE_STEPS_JOB; do grep -qs $k $PD/policy.py || unread $k $PD/policy.py; done
grep -qs 'def set_sol_request' $TF || unread "'def set_sol_request'" $TF
grep -qs 'def _sol_route_constants' $TF || unread "'def _sol_route_constants'" $TF
grep -qs 'transformer.set_sol_request(' $PD/pipeline_minimax_h3.py || unread "'transformer.set_sol_request('" $PD/pipeline_minimax_h3.py
ROOT=$O/$LABEL
J=$P/jobs/$JOB
# job1739c: the arm takes a label of its own. A label folder with files that this script did not start (the stock
# row's, any label of job1712.sh), or with a clip record that is not this arm's, is refused: its clips would count
# as this arm's.
if [ -d $ROOT ] && [ ! -e $ROOT/ARM-nvsched ] && [ -n "$(ls -A $ROOT 2> /dev/null | head -n 1)" ]; then
  job_say "REFUSED: ${ROOT#$T/} has files and no ARM-nvsched mark: $LABEL is another arm's label, arm sol5d1 takes one of its own; nothing opened"; exit 3
fi
for f in $ROOT/$LABEL-*.json; do
  [ -e $f ] || continue
  grep -q '"sol_all": true' $f || { job_say "REFUSED: ${f#$T/} is not a record of arm sol5d1 (no sol_all): $LABEL holds another arm's clips; nothing opened"; exit 3; }
done
JIT=$T/cache/jit; [ $BK = a29b7b89691c ] || JIT=$Q/cache/jit-$BK
mkdir -p $J $ROOT $T/home $T/tmp/job $JIT $T/cache/dit $P/stop || exit 3
[ -e $ROOT/ARM-nvsched ] || echo "arm sol5d1 (job1739c.sh): H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2 T1882_EDGE_LAST=2 (blocks 0, 1, 45, 46 dense); first job $JOB" > $ROOT/ARM-nvsched || exit 3   # job1739c
if [ $BK != a29b7b89691c ]; then
  # another build: its kernel sources must be the staged commit's (the list chain1700.sh made from the commit)
  case $KS in ''|*..*|/*|*[!A-Za-z0-9_.-]*) job_say "REFUSED: ${B##*/} is not the lane's build and the env file names no kernel-source list (T1700_KSRC); nothing opened"; exit 3 ;; esac
  [ -s $Q/tasks/$KS ] || { job_say "missing: t1700/tasks/$KS; nothing opened"; exit 3; }
  (cd $B && sha256sum -c --quiet $Q/tasks/$KS) > $J/ksrc.txt 2>&1 \
    || { job_say "REFUSED: kernel sources in ${B##*/} are not the staged commit's ($(grep -ac . $J/ksrc.txt) lines in $J/ksrc.txt): $(head -n 2 $J/ksrc.txt | tr '\n' ' ' | cut -c1-200); nothing opened"; exit 3; }
fi
todo=
if [ $ARM = blocks ]; then
  # one process per blocks label: its clips are <label>-<block letter><n>-<token>, a warm-up clip is ...-wmos-...
  ls $ROOT/$LABEL-[a-f][0-9]*-mos-*.mp4 > /dev/null 2>&1 || todo=1
  [ -n "$todo" ] || { job_say "DONE flash: $LABEL has timed clips of a blocks run and a blocks run is one process, nothing opened (a second run takes another label)"; exit 0; }
else
  for k in ${PLAN//,/ }; do case $k in w*) ;; *) [ -e $ROOT/$LABEL-$k.mp4 ] || todo=1 ;; esac; done
fi
[ -n "$todo" ] || { job_say "DONE flash: the timed clips of this plan were there for $LABEL, nothing opened"; exit 0; }
[ -e $P/stop/$JOB ] && { job_say "stop file of $JOB is there, nothing opened"; exit 7; }
exec 9> $T/job.lock
flock -n 9 || { job_say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
# a soak that is live and has not handed the box over (the gate is the chain's `soak` step): nothing opened
for d in $(soak); do [ -e $d/YIELDED ] || { job_say "SOAK live and not handed over ($d); nothing opened"; exit 76; }; done
H=$(holders)
if [ -n "$H" ]; then job_say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
# all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { job_say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; exit 4; }
DL=$((START + BUDGET - 30))
TD=$W/models/tt_dit/tests/models/minimax_h3
cd $O || exit 3
left=$((DL - $(date +%s)))
# Kernel sources: TT_METAL_HOME=$B serves every ttnn/cpp and tt_metal kernel and header (the build copy holds the
# sources of its commit). TT_METAL_KERNEL_PATH=$W: the build copy has no models/; the tree's own kernels
# (models/tt_dit/.../kernels/*.cpp) are in $W, and nothing else is looked up there.
BASE=(PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$T/cache/dit
  MINIMAX_H3_DYNAMIC_LENGTH=0)
DRV=$TD/drive_t1205_${LABEL//-/_}_${JOB//-/_}.py; LOG=$J/flash.log; KEY=test_t1205
cp $P/drive1895.py $DRV || exit 3   # job1739c, job1762
rm -f $ROOT/stopped $ROOT/done
# T1700_ARM: the driver refuses before the device open when its keys are not this arm's. EXTRA: the env file's lines.
# t1712, arm served: the keys the serving project loads the model with (its ltx_server at 0ea3c1e4, read 12-12):
# LightX2V and HyperFlow get its two off keys and its shift and strength keys; Flash gets neither off key (its text
# worker runs what the tree sets with them unset); every model its ladder (a rung every 2048 rows, in the driver).
OFFK=(MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0); SRV=(T1712_SERVED=0)
if [ $ARM = served ]; then
  SRV=(T1712_SERVED=1)
  case $FIRST in
    flash) OFFK=(T1712_OFF_KEYS=unset) ;;
    lightx2v) SRV+=(MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=6.0) ;;
    hyperflow) SRV+=(MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0) ;;
  esac
fi
RUN=(MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  MINIMAX_H3_FLASH_PATH=$T/models/flash "${OFFK[@]}" "${SRV[@]}"
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$P/cases1895.json T1205_FRAME=$P/frames/$SC-first.png   # job1762: T1205_CASES
  T1205_END=$P/frames/$SC-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL
  T1205_JOB=$JOB T1205_FIRST=$FIRST T1205_STOP_FILE=$J/stop
  T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors "${EXTRA[@]}"
  T1700_ARM=$ARM T1700_BUILD=$BK)
job_say "start $JOB ($MODE): arm $ARM, label $LABEL, plan $PLAN, $left s to the deadline, overlay commit $(cat $W/COMMIT) (${W##*/}), ${B##*/}, kernel cache ${JIT#$T/}, load $(cut -d' ' -f1 /proc/loadavg)"
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
# job1847: the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { job_say "TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  BASE+=("TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"); job_say "device mask from the broker: set"
else job_say "device mask from the broker: not set"; fi
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# env execs nice, nice execs python: $! is the driver itself (nothing in between)
env -i "${BASE[@]}" "${RUN[@]}" nice -n 5 \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k $KEY > $LOG 2>&1 &
PID=$!
# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
# 4 s later only if the driver still runs and catches it,
# a stack dump (SIGUSR1) at 8 s; never SIGKILL: the driver's own exit closes the device, and this body waits for it.
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ -e $P/stop/$JOB ]; then WHY="TERMED the stop file t1700/stop/$JOB"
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
rm -f $J/pid
rm -f $DRV
cat $LOG >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $LOG)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1205 stopped before the device open' $LOG; then skipped=$(grep -acE '^=+ 1 skipped' $LOG); fi
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $LOG | head -n 3 | cut -c1-300; }
if [ $ARM = blocks ]; then  # many clips: one short line each, and the block lines
  grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1588 |T1700 pins|T1700 keys|T1700 sdpa|T1700 block|T1700 refused' $LOG | tail -n 90 | cut -c1-330
else
  grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1205 clip|T1205 warm|T1588 |T1700 pins|T1700 keys|T1700 sdpa|T1700 refused' $LOG | tail -n 28 | cut -c1-420
fi
# what this arm ran, checked when the process rendered a clip: its keys as the driver read them (`T1700 keys`), and
# per clip what each forward's attention was set to against the arm's name (`T1700 sdpa ... ok=`)
keys=$(grep -a 'T1700 keys ' $LOG | tail -n 1 | sed 's/.*T1700 keys //' | cut -c1-700)
npins=$(grep -ac 'T1700 pins' $LOG); nclip=$(grep -ac 'T1205 clip' $LOG); bad=
sok=$(grep -ac 'T1700 sdpa .* ok=True' $LOG); sno=$(grep -ac 'T1700 sdpa .* ok=False' $LOG); sun=$(grep -ac 'T1700 sdpa .* ok=None' $LOG)
job_say "arm $ARM ($LABEL): T1700 keys ${keys:-none}; forwards as the arm's name says in $sok clips, NOT in $sno, not read in $sun; $npins T1700 pins lines; $nclip clip lines"
if [ "$nclip" -ge 1 ]; then
  kl=null; ks='"0"'; kc=null; kf=null; kb=null  # the keys line is written at load: a blocks run starts as stock
  case $ARM in
    lofi-56) kl='"5,6"' ;;
    lofi-456) kl='"4,5,6"' ;;
    lofi-3456) kl='"3,4,5,6"' ;;
    lofi-last) kl='"6"' ;;
    lr23) ks='"1"'; kc='"2/3"' ;;
    lr23-lofi-56) ks='"1"'; kc='"2/3"'; kf='"5,6"' ;;
    lr23-lofi-last) ks='"1"'; kc='"2/3"'; kf='"6"' ;;
    blocks) kb="\"$bl\"" ;;
    served) [ $FIRST != flash ] || ks=null ;;
  esac
  case $keys in
    *"\"MINIMAX_H3_SDPA_LOFI_FORWARDS\": $kl, \"MINIMAX_H3_SDPA_PV_FIDELITY\": null, \"MINIMAX_H3_SDPA_MM_FIDELITY\": null,"*"\"MINIMAX_H3_LOWRES_STEPS\": $ks, \"MINIMAX_H3_LOWRES_SCALE\": $kc, \"MINIMAX_H3_LOWRES_UPSCALE\": null, \"T1700_FORCE_LOFI\": $kf, \"T1700_BLOCK_LOFI\": $kb, \"arm\": \"$ARM\""*) ;;
    *) bad="keys are not the arm's (LOFI_FORWARDS $kl, PV_FIDELITY null, MM_FIDELITY null, LOWRES_STEPS $ks, LOWRES_SCALE $kc, LOWRES_UPSCALE null, FORCE_LOFI $kf, BLOCK_LOFI $kb, arm $ARM)" ;;
  esac
  [ "$sno" = 0 ] || [ $FIRST != flash ] || bad="${bad:+$bad; }$sno clips ran forwards that are not the arm's (lines 'T1700 sdpa ... ok=False' in $LOG)"
  [ "$sun" = 0 ] && [ "$sok" -ge 1 ] || job_say "arm $ARM: what the forwards ran is NOT confirmed by the log for every clip (ok=True $sok, not read $sun)"
  # job1739c: every clip of this process ran under the arm's schedule (its record line) and its request went to every
  # block (the driver's line, one for each request at least)
  nsch=$(grep -a 'T1205 clip' $LOG | grep -ac '"sol_schedule": "SolSchedule(tau=1.25, dense_steps=2, dense_layers=2, .*"sol_all": true')
  nreq=$(grep -ac 'T1736 sol request: tau 1.25, [0-9]* blocks, dense blocks \[0, 1, 45, 46\] ' $LOG)
  nedge=$(grep -ac 'T1882 edge .* ok=True' $LOG); nedgeb=$(grep -ac 'T1882 edge .* ok=False' $LOG)   # job1882
  job_say "arm nvsched ($LABEL): $nedge lines 'T1882 edge ... ok=True', $nedgeb with ok=False, of $nclip clips"
  [ "$nedge" = "$nclip" ] && [ "$nedgeb" = 0 ] || bad="${bad:+$bad; }edge blocks: confirmed in $nedge of $nclip clips, refuted in $nedgeb (lines 'T1882 edge' in $LOG)"
  job_say "arm sol5d1 ($LABEL): $nsch of $nclip clip lines have SolSchedule(tau=1.25, dense_steps=1, ...) and sol_all; $nreq lines 'T1736 sol request: tau 1.25, N blocks, dense blocks []'"
  [ "$nsch" = "$nclip" ] && [ "$nreq" -ge "$nclip" ] \
    || bad="${bad:+$bad; }arm sol5d1 is not what ran: $nsch of $nclip clips with its schedule and sol_all, $nreq requests handed to every block (lines 'T1205 clip' and 'T1736 sol request' in $LOG)"
  # job1762t: every clip's forwards got the dense flags its token asks (the driver's line, one a clip)
  tok=$(grep -ac 'T1762 tail .* ok=True' $LOG); tno=$(grep -ac 'T1762 tail .* ok=False' $LOG)
  job_say "dense tail ($LABEL): flags as the token asks in $tok clips, NOT in $tno"
  [ "$tno" = 0 ] && [ "$tok" = "$nclip" ] || bad="${bad:+$bad; }dense-tail flags: ok in $tok of $nclip clips, not in $tno (lines 'T1762 tail' in $LOG)"
fi
if [ -n "$bad" ]; then
  echo "$JOB $LABEL $bad" >> $ROOT/ROWS-FAILED
  job_say "ROWS FAILED for $LABEL in $JOB: $bad (written to $ROOT/ROWS-FAILED; its rows are marked, not compared)"; exit 6
fi
tail -n 40 $ROOT/setup.jsonl 2> /dev/null | grep -a "\"$JOB\"" | grep -aE 'leaf built|build stopped' | cut -c1-300
job_say "end $JOB after $(($(date +%s) - START)) s, rc $rc"
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $ROOT/done ]; then
  job_say "DONE flash: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"; exit 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  # blocks: the clock (the driver's own deadline or this body's budget, not a caller's stop) cut the plan short. The
  # clips made are a whole table of fewer blocks, and the label is not run again: DONE, and the line says so.
  ncut=$(ls $ROOT/$LABEL-[a-f][0-9]*-mos-*.mp4 2> /dev/null | grep -c .)
  case $ARM:${WHY%% *} in blocks:|blocks:STOPPED)
    if [ "$ncut" -ge 1 ]; then
      job_say "DONE flash, blocks cut short: $ncut timed clips kept and usable as they are, the label is not run again: ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; exit 0
    fi ;;
  esac
  job_say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
job_say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $LOG | cut -c1-300
exit 6
