#!/bin/bash
# task 1776 (the audio decoder keeps the trace of each clip length): a copy of tt-project/t1772/job1772.sh with its own
# folder (<lane>/t1776: tree-<commit>, tasks, out, jobs, stop, in) and driver copy (drive1776.py). What differs:
#   model `erosmax` (7th word): ErosMax as served, the load keys of tt-project/t1777/job1777.sh:125-133 (the fused file
#     models/v1/v1t.safetensors in ComfyUI layout, attention off, decode overlap 32, the four multiply keys, the
#     latent upscaler) and serving's request keys of the one-pass stream clip (MINIMAX_H3_LOWRES_STEPS=0,
#     MINIMAX_H3_PROMPT_KEYFRAMES=0), set for the whole process; yyz2-d30u08 only (the weights are there);
#   a voice plan (every token -v-: task ref2va): LightX2V with its ref2v adapter, or ErosMax with
#     MINIMAX_H3_PROMPT_KEYFRAMES=1 and no upscaler key (tt-project/t1761/jobda1761.sh:46-48); the request's wav, two
#     pictures and prompt come from t1776/in/voice/;
#   the inputs are the task's own copies under t1776/in/ (send1776.sh stages them); the env file may also hold
#     T1776_YUV=1 (keep frames/<clip>.yuv); HOLD or NOT-USABLE in the lane folder: nothing opened (75);
#   no latent swap, no task-1770 arm on ErosMax. Labels end in -served. The rest is 1772's text.
# task 1772: a copy of tt-project/t1740/swap/job1740.sh with its own folder and driver copy (a repeated clip token may
# end in -r<digit>); no latent swap (the plan is never the swap clip). The rest is 1740's text.
# task 1740 (the latent swap of message 5291): a copy of tt-project/t1757/job1757.sh with its own folder (<lane>/t1740:
# out, jobs, tasks, stop, tree, in), its own driver copy (drive1712.py plus a second decode of the authors'
# final rows, T1740_SWAP, and a float decode of the request's own rows) and the adapter fixed to v1.3. Nothing else
# differs; messages still say 1700/1205.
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
Q=$T/t1776; BK=a29b7b89691c; W=$Q/tree-unset; P=$T/t1776; O=$P/out; IN=$P/in   # W: only from the env file's T1593_TREE line; BK: its T1700_BUILD line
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
case $FIRST in flash|hyperflow|lightx2v|erosmax) ;; *) echo "model: flash, hyperflow, lightx2v or erosmax"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
MMA=   # task 1770's port arms (message 5326): the served LightX2V job with attention multiplies at HiFi4
case $LABEL in  # the longest ending first
*-served-mm4all) ARM=served; MMA=mm4all ;; *-served-mm4) ARM=served; MMA=mm4 ;;
*-lr23-lofi-56) ARM=lr23-lofi-56 ;; *-lr23-lofi-last) ARM=lr23-lofi-last ;; *-lofi-3456) ARM=lofi-3456 ;;
*-lofi-456) ARM=lofi-456 ;; *-lofi-56) ARM=lofi-56 ;;
*-lofi-last) ARM=lofi-last ;; *-lr23) ARM=lr23 ;; *-stock) ARM=stock ;; *-served) ARM=served ;; *-blocks) ARM=blocks ;;
*) echo "label must end in -stock, -served, -lofi-56, -lofi-456, -lofi-3456, -lofi-last, -lr23, -lr23-lofi-56, -lr23-lofi-last or -blocks"; exit 2 ;;
esac
case $PLAN in ''|*[!a-zA-F0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, and the block tokens bA..bF, joined by commas"; exit 2 ;; esac
case $ARM:,$PLAN in
blocks:,b[A-F],*) ;;
blocks:*) echo "plan of the blocks arm: it starts with a block token (bA to bF)"; exit 2 ;;
*,b[A-F],*|*,b[A-F]) echo "plan: a block token (bA..bF) is the blocks arm's alone"; exit 2 ;;
esac
VOICE=; case ,$PLAN, in *-v-s4*) VOICE=1 ;; esac   # t1776: a voice plan (the driver refuses a plan that mixes the two)
if [ $FIRST = erosmax ]; then
  [ $ARM = served ] && [ -z "$MMA" ] || { echo "erosmax: the label ends in -served"; exit 2; }
  case $T in */fasth3-d30u08) ;; *) echo "erosmax: the weights are on yyz2-d30u08 only"; exit 3 ;; esac
fi
[ -z "$VOICE" ] || case $FIRST in lightx2v|erosmax) ;; *) echo "a voice plan is LightX2V's or ErosMax's"; exit 2 ;; esac
[ -n "$MORE" ] || { echo "the env file under t1776/tasks/ is required (it names the staged tree)"; exit 2; }
case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $Q/tasks"; exit 2 ;; esac
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { job_say "HOLD or NOT-USABLE in $T; nothing opened"; exit 75; }
# t1776: what the model of this job reads. The lane markers (READY, DONE-*) are yyz2-c21u08's; yyz2-d30u08 is checked
# by its files, as job1777.sh checks it.
NEED=(t1776/in/cases.json t1776/in/frames/ex4-first.png t1776/in/frames/ex4-last.png models/minimax-h3/model_index.json
  models/minimax-h3/text_encoder models/minimax-h3/vae venv/bin/python t1776/drive1776.py t1776/tasks/$MORE)
case $T in */fasth3-c21u08) NEED+=(READY DONE-small DONE-build DONE-venv DONE-check DONE-base) ;; esac
AF=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors   # task 1740: the adapter as served
RF=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors  # the voice clip's (task 1755)
XF=$T/models/v1/v1t.safetensors; UPS=$T/models/upscaler/upscaler.safetensors              # ErosMax (task 1777)
case $FIRST in
flash) NEED+=(DONE-flash models/flash/fl2va_bf16/config.json models/flash/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json) ;;
lightx2v) [ -n "$VOICE" ] && NEED+=(${RF#$T/}) || NEED+=(${AF#$T/}) ;;
erosmax) NEED+=(${XF#$T/}); [ -n "$VOICE" ] || NEED+=(${UPS#$T/}) ;;
esac
[ -z "$VOICE" ] || NEED+=(models/minimax-h3/transformer_ref t1776/in/voice/voiceA-ref.wav t1776/in/voice/first.jpg
  t1776/in/voice/last.jpg t1776/in/voice/prompt.txt)
for f in "${NEED[@]}"; do
  [ -e $T/$f ] || { job_say "missing: $f; nothing opened"; exit 3; }
done
grep -q '# READY1205' $P/drive1776.py || { job_say "the driver copy is not whole"; exit 3; }
case ,$PLAN in *sc1s-*) grep -q '"sc1"' $IN/cases.json || { job_say "the plan has scene sc1 and in/cases.json has no \"sc1\"; nothing opened"; exit 3; } ;; esac
# the env file: only the lines named at the top; the arm's keys must be there, once each, and no other key
EXTRA=(); odd=; KS=; lf=; lst=; lsc=; fo=; bl=; nl=0; ns=0; nc=0; nf=0; nb=0; YUV=()
while IFS= read -r l; do
  case $l in
  '') ;;
  T1593_TREE=tree-[0-9a-f]*) W=$Q/${l#T1593_TREE=}; EXTRA+=("$l") ;;
  T1700_BUILD=*) BK=${l#T1700_BUILD=}; EXTRA+=("$l") ;;
  T1700_KSRC=*) KS=${l#T1700_KSRC=}; EXTRA+=("$l") ;;
  T1588_BUILD=1) EXTRA+=("$l") ;;
  T1776_YUV=1) YUV=("$l") ;;
  MINIMAX_H3_SDPA_LOFI_FORWARDS=*) lf=${l#*=}; nl=$((nl + 1)); EXTRA+=("$l") ;;
  MINIMAX_H3_LOWRES_STEPS=*) lst=${l#*=}; ns=$((ns + 1)); EXTRA+=("$l") ;;
  MINIMAX_H3_LOWRES_SCALE=*) lsc=${l#*=}; nc=$((nc + 1)); EXTRA+=("$l") ;;
  T1700_FORCE_LOFI=*) fo=${l#*=}; nf=$((nf + 1)); EXTRA+=("$l") ;;
  T1700_BLOCK_LOFI=*) bl=${l#*=}; nb=$((nb + 1)); EXTRA+=("$l") ;;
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
[[ ${W##*/} =~ ^tree-[0-9a-f]{12}$ ]] && [ -s $W/COMMIT ] || { job_say "no staged tree $W"; exit 3; }
[[ $BK =~ ^[0-9a-f]{12}$ ]] || { job_say "T1700_BUILD is 12 hex digits, not '$BK'"; exit 3; }
B=$T/build-$BK
case $T in
*/fasth3-c21u08) [ -e $T/DONE-build-$BK ] && [ -s $B/ttnn/ttnn/_ttnn.so ] || { job_say "no finished build $B (marker DONE-build-$BK and ttnn/ttnn/_ttnn.so); nothing opened"; exit 3; } ;;
*) [ -e $B/build_Release/lib ] && [ -e $B/ttnn ] || { job_say "no build $B (build_Release/lib and ttnn); nothing opened"; exit 3; } ;;
esac
# the arm's keys must be code of the staged tree: a key the tree does not read would run stock under the arm's name
# without an error. The force arms need the two hooks the driver wraps and the model's own setter.
PD=$W/models/tt_dit/pipelines/minimax_h3; TF=$W/models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py
unread() { job_say "REFUSED: ${W##*/} has no $1 in ${2#$W/}: arm $ARM would not run what its name says; nothing opened"; exit 3; }
if [ -n "$MMA" ]; then   # task 1770: the keys and the attribute the driver sets must be code of the staged tree
  [ "$ARM" = served ] && [ "$FIRST" = lightx2v ] || { job_say "REFUSED: $MMA only on the served LightX2V arm; nothing opened"; exit 3; }
  AT=$W/models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py; TB=$W/models/tt_dit/models/transformers/minimax_h3/transformer_block_minimax_h3.py
  grep -qs MINIMAX_H3_SDPA_MM_FIDELITY $AT || unread MINIMAX_H3_SDPA_MM_FIDELITY $AT
  grep -qs sdpa_compute_kernel_config $AT || unread sdpa_compute_kernel_config $AT
  if [ $MMA = mm4all ]; then for k in MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_FF_UP_MM_FIDELITY; do grep -qs $k $TB || unread $k $TB; done; fi
fi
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
ROOT=$O/$LABEL
J=$P/jobs/$JOB
JIT=$T/cache/jit; [ $BK = a29b7b89691c ] || JIT=$Q/cache/jit-$BK
mkdir -p $J $ROOT $T/home $T/tmp/job $JIT $T/cache/dit $P/stop || exit 3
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
cp $P/drive1776.py $DRV || exit 3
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
    lightx2v) SRV+=(MINIMAX_H3_LORA_STRENGTH=1.0); [ -n "$VOICE" ] || SRV+=(MINIMAX_H3_VIDEO_SHIFT=6.0) ;;  # t1776: a voice clip keeps the shifts the tree gives its adapter
    hyperflow) SRV+=(MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0) ;;
  esac
fi
MM=(); km=null; XK=(MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1); VK=()
if [ $FIRST = erosmax ]; then   # t1776: serving's load keys for ErosMax (job1777.sh:125-133) and its request key for the clip
  km='"lofi"'
  XK=(H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$XF H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2
    MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi)
  if [ -n "$VOICE" ]; then XK+=(MINIMAX_H3_PROMPT_KEYFRAMES=1); else XK+=(MINIMAX_H3_LOWRES_UPSCALER=$UPS MINIMAX_H3_PROMPT_KEYFRAMES=0); fi
fi
[ -z "$VOICE" ] || VK=(T1776_VOICE_WAV=$IN/voice/voiceA-ref.wav T1776_VOICE_FIRST=$IN/voice/first.jpg
  T1776_VOICE_LAST=$IN/voice/last.jpg T1776_VOICE_PROMPT=$IN/voice/prompt.txt T1776_REF_ADAPTER=$RF)
case $MMA in
mm4) MM=(T1770_MM=mm4 MINIMAX_H3_SDPA_MM_FIDELITY=HiFi4); km='"HiFi4"' ;;
mm4all) MM=(T1770_MM=mm4all MINIMAX_H3_SDPA_MM_FIDELITY=HiFi4 MINIMAX_H3_QKV_MM_FIDELITY=HiFi4 MINIMAX_H3_FF_UP_MM_FIDELITY=HiFi4); km='"HiFi4"' ;;
esac
case $FIRST in
lightx2v) job_say "t1776 model lightx2v${VOICE:+ voice} ($LABEL): adapter $([ -n "$VOICE" ] && echo ${RF##*/} || echo ${AF##*/}), fold strength 1.0, 4 forwards" ;;
erosmax) job_say "t1776 model erosmax${VOICE:+ voice} ($LABEL): file ${XF##*/} ($(stat -c %s $XF) bytes), keys ${XK[*]}" ;;
esac
RUN=(MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 LTX_TRACED=1 "${XK[@]}"
  MINIMAX_H3_FLASH_PATH=$T/models/flash "${OFFK[@]}" "${SRV[@]}"
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$IN/cases.json T1205_FRAME=$IN/frames/ex4-first.png
  T1205_END=$IN/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL
  T1205_JOB=$JOB T1205_FIRST=$FIRST T1205_STOP_FILE=$J/stop
  T1205_LIGHTX2V=$AF
  T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors "${EXTRA[@]}"
  T1700_ARM=$ARM T1700_BUILD=$BK "${MM[@]}" ${VK[@]+"${VK[@]}"} ${YUV[@]+"${YUV[@]}"})
job_say "start $JOB ($MODE): arm $ARM, label $LABEL, plan $PLAN, $left s to the deadline, overlay commit $(cat $W/COMMIT) (${W##*/}), ${B##*/}, kernel cache ${JIT#$T/}, load $(cut -d' ' -f1 /proc/loadavg)"
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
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
  grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1205 clip|T1205 warm|T1776 |T1588 |T1700 pins|T1700 keys|T1700 sdpa|T1700 refused' $LOG | tail -n 28 | cut -c1-420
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
    *"\"MINIMAX_H3_SDPA_LOFI_FORWARDS\": $kl, \"MINIMAX_H3_SDPA_PV_FIDELITY\": null, \"MINIMAX_H3_SDPA_MM_FIDELITY\": $km,"*"\"MINIMAX_H3_LOWRES_STEPS\": $ks, \"MINIMAX_H3_LOWRES_SCALE\": $kc, \"MINIMAX_H3_LOWRES_UPSCALE\": null, \"T1700_FORCE_LOFI\": $kf, \"T1700_BLOCK_LOFI\": $kb, \"arm\": \"$ARM\""*) ;;
    *) bad="keys are not the arm's (LOFI_FORWARDS $kl, PV_FIDELITY null, MM_FIDELITY $km, LOWRES_STEPS $ks, LOWRES_SCALE $kc, LOWRES_UPSCALE null, FORCE_LOFI $kf, BLOCK_LOFI $kb, arm $ARM)" ;;
  esac
  [ "$sno" = 0 ] || [ $FIRST != flash ] || bad="${bad:+$bad; }$sno clips ran forwards that are not the arm's (lines 'T1700 sdpa ... ok=False' in $LOG)"
  if [ -n "$MMA" ]; then   # task 1770: every clip of the arm must log the HiFi4 attention config it ran with
    mok=$(grep -ac "T1770 mm arm=$MMA .*sdpa_cfg=HiFi4" $LOG); mall=$(grep -ac 'T1770 mm arm=' $LOG)
    [ "$mok" -ge 1 ] && [ "$mok" = "$mall" ] || bad="${bad:+$bad; }arm $MMA: $mok of $mall clips log sdpa_cfg=HiFi4 (lines 'T1770 mm' in $LOG)"
  fi
  [ "$sun" = 0 ] && [ "$sok" -ge 1 ] || job_say "arm $ARM: what the forwards ran is NOT confirmed by the log for every clip (ok=True $sok, not read $sun)"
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
