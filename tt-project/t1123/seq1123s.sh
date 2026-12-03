#!/bin/bash
# seq1123s.sh [<row to start again>...]   (no device work of its own; start it detached)
# seq1123s.sh --gate                         (read only: what the disk gate says now, then exit)
# Task #1123's rows in the order of the coordinator's update of 03:10 PST 12-02: Mystic on plain Sulphur 3 at full
# steps (1.0, then 0.25; the alley seed 6 first, then the hedgehog seed 44), then the step adapters on each base
# (Sulphur 3 + Mystic 0.25, ErosMax, ErosMax + Mystic 0.25). Each row is one chain1123s.sh chain; at most 3 are alive
# (the submit path lets 3 of a task wait). A step-adapter row needs its base as a regular H3 folder: hybrid1123.sh builds
# it on the CPU, one base at a time.
# Disk decides what starts. blx04's submit path admits no FastH3 job of any task while fasth3-blx04-disk refuses: /home
# under its free-space line or the project's data folder over its size line (300 G and 1300 G on 12-02). A merged file
# is 38 G, a step-adapter leaf 63 G (measured, #1172) and a base folder 63 G. The gate is that check itself, asked with
# what would be written added: the GB wanted, what already runs still writes, and MARGIN_G for other tasks' jobs
# (room()). No number of the check is copied here. A row whose leaf is written needs no room: its submit meets the
# check. One leaf at a time: a row that writes a new leaf waits while another open row of this task has or writes one.
# A row that writes a new leaf needs two jobs (the first converts and writes the leaf and renders nothing), so it and
# its base are started only while the task's job cap leaves two.
# A chain that ended 0 with its clips exported has its leaf and its merged file removed (the file is kept while a base
# folder is still to be built from it; merge1123.py makes a removed file again and its sha256 must be the first
# merge's); a base whose two chains ended so has its folder and cache folder removed. remove() looks first: only this
# task's leaves and rebuilt folders, none that a script of another open task names, none that holds a clip, frame, page
# or .npy; each removal goes to chains/deletes.log with its GB and PST time. A chain or build that failed keeps its
# files and is not started again here: a later run reads $C/<row>.results and starts it again by naming the row.
# Files, all in chains/: seq.log (a line at least every 15 minutes), seq.pids, deletes.log, <row>.out,
# merge-<name>.log, hybrid-<base>.log/.rc/.pid/.SOURCE.json
set -u
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1123; C=$D/chains
O=/home/smarton/fasth3/private/lightx2v-10eros
P=/home/smarton/fasth3/tt-metal/tt-project; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
S3=/home/smarton/models/sulphur-3/s3.safetensors; LORA=/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5.safetensors
SIZE=40225724328  # bytes of Sulphur 3's file and of every file merged from it (the leaf's name carries it)
DISK=$P/harness/bin/fasth3-blx04-disk; DATA=/home/smarton/fasth3/data  # the check and the folder it measures
# MARGIN_G: 30 until 07:10 PST 12-03 (tasks #1159, #1165 and #1168 added an estimated 10-30 G on 12-02). Now 9: the
# coordinator's updates of 01:14, 05:34 and 07:02 PST 12-03 set a new leaf's line at 372 G free on /home (300 + 63 + 9).
FILE_G=38; LEAF_G=63; FOLDER_G=63; MARGIN_G=9; CAP=19  # CAP: chain1123s.sh's cap on the task's jobs
OTHERS="t1140 t1159 t1165 t1166 t1168"  # open tasks whose scripts could link a leaf of this one
GATE=; [ "${1:-}" != --gate ] || GATE=1
declare -A STRENGTH=([s3m100]=1.0 [s3m025]=0.25) ROWOF=([s3m100]=m100 [s3m025]=m025)  # the merged files and their rows
FULL=alley-10-f49-d-s6,ex4s-10-f49-d-s44; LX=alley-10-f4-d-s6,ex4s-10-f4-d-s44; HF=alley-10-f8-d-s6,ex4s-10-f8-d-s44
# row|label|plan|max jobs|base
ROWS="m100|s3m100.d|$FULL|3|-
m025|s3m025.d|$FULL|3|-
m025lx|s3m025lx.d|$LX|2|s3m025
m025hf|s3m025hf.d|$HF|2|s3m025
v1nlx|v1nlx.d|$LX|2|v1n
v1nhf|v1nhf.d|$HF|2|v1n
v1nm025lx|v1nm025lx.d|$LX|3|v1nm025
v1nm025hf|v1nm025hf.d|$HF|3|v1nm025"
mkdir -p $C
[ -n "$GATE" ] || exec >> $C/seq.log 2>&1
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
log() { echo "$(now) $*"; }
note() { [ -z "$GATE" ] || return 0; ttp note "task #${TASKNO:-1123} sequence (task #1123's script): $* ($(now))" > /dev/null 2>&1 || true; }
free_g() { df --output=avail -BG /home | tail -1 | tr -dc 0-9; }
FREE_G=; DATA_G=; DATA_AT=0
measure() {  # sets FREE_G and DATA_G (call it plainly, not in $( )): the folder's scan is kept 10 minutes, and one
  local t g  # that times out keeps the last size (unknown is no refusal, as in the check)
  t=$(date +%s); FREE_G=$(free_g)
  [ $((t - DATA_AT)) -ge 600 ] || return 0
  g=$(timeout 120 du -sxBG $DATA 2> /dev/null | cut -f1 | tr -dc 0-9); DATA_AT=$t
  [ -z "$g" ] || DATA_G=$g
}
kept() {  # label plan: every clip of the plan has its record
  local t; for t in ${2//,/ }; do [ -e $R/out/$1/${1%%.*}-$t.json ] || return 1; done; }
exported() {  # label plan: every clip of the plan is in the result folder
  local t; for t in ${2//,/ }; do [ -e $O/clips/${1%%.*}-$t.mp4 ] || return 1; done; }
leafdir() {  # label base: the converted transformer's folder
  local m=${1%%.*}
  case $m in
  *lx) echo $R/dit_cache-$2/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
  *hf) echo $R/dit_cache-$2/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ;;
  *) echo $R/dit_cache/minimax-h3/comfy_pruned_${m}_${SIZE}_resident_adaln ;;
  esac
}
written() { [ -e "$(leafdir $1 $2)/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json" ]; }
alive_pid() { [ -n "${1:-}" ] && kill -0 "$1" 2> /dev/null; }
mem_ok() { [ "$(awk '/MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo)" -ge 120 ]; }
ensure_file() {  # name: $R/weights/<name>.safetensors, merged again when it was removed for room
  local m=$1 want got
  [ -e $R/weights/$m.safetensors ] && return 0
  want=$(cut -d' ' -f1 $R/weights/$m.sha256 2> /dev/null)
  [ -n "$want" ] && [ -n "${STRENGTH[$m]:-}" ] || { log "$m: no file and no sha256 of its first merge"; return 1; }
  log "$m: merging again (Sulphur 3 + Mystic V5 at ${STRENGTH[$m]})"
  (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $D/merge1123.py $S3 $LORA $R/weights $m=${STRENGTH[$m]}) > $C/merge-$m.log 2>&1 \
    || { log "$m: merge failed: $(tail -1 $C/merge-$m.log | cut -c1-300)"; return 1; }
  got=$($PY -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["out_sha256"])' $R/weights/$m.json 2> /dev/null)
  [ "$got" = "$want" ] || { log "$m: merged again, but its sha256 ${got:-none} is not the first merge's $want"; return 1; }
  log "$m: merged again, sha256 as the first merge's ($want)"
}

declare -A STATE PID LABEL PLAN MAX BASE BSTATE BPID HELD
NAMES=
while IFS='|' read -r n label plan max base; do
  NAMES="$NAMES $n"; LABEL[$n]=$label; PLAN[$n]=$plan; MAX[$n]=$max; BASE[$n]=$base; STATE[$n]=todo; PID[$n]=
  [ $base = - ] || BSTATE[$base]=none
done <<< "$ROWS"
for n in $NAMES; do  # what an earlier sequence left
  p=$(awk -v n=$n '$1 == n { p = $2 } END { print p }' $C/seq.pids 2> /dev/null)
  if alive_pid "$p" && grep -aq chain1123s /proc/$p/cmdline 2> /dev/null; then STATE[$n]=running; PID[$n]=$p
  elif [ -e $C/$n.done ]; then STATE[$n]=ended; fi
done
for n in "$@"; do [ "${STATE[$n]:-}" != ended ] || STATE[$n]=todo; done
for b in "${!BSTATE[@]}"; do
  p=$(cat $C/hybrid-$b.pid 2> /dev/null)
  if alive_pid "$p" && grep -aqE 'hybrid1123|seq1123s' /proc/$p/cmdline 2> /dev/null; then BSTATE[$b]=building; BPID[$b]=$p
  elif [ "$(cat $C/hybrid-$b.rc 2> /dev/null)" = 0 ] && [ -e $R/h3-layout/$b/SOURCE.json ]; then BSTATE[$b]=ok
  elif [ -s $C/hybrid-$b.rc ] && [ "$(cat $C/hybrid-$b.rc)" != 0 ] && [[ " $* " != *" $b "* ]]; then BSTATE[$b]=failed; fi  # code 0 without its folder: removed for room, built again
done
log "sequence starts: $(for n in $NAMES; do printf '%s=%s ' $n ${STATE[$n]}; done)bases: $(for b in "${!BSTATE[@]}"; do printf '%s=%s ' $b ${BSTATE[$b]}; done)free $(free_g) G"

pending_g() {  # what the chains and the build already started will still write
  local g=0 n b
  for n in $NAMES; do [ ${STATE[$n]} != running ] || written ${LABEL[$n]} ${BASE[$n]} || g=$((g + LEAF_G)); done
  for b in "${!BSTATE[@]}"; do [ ${BSTATE[$b]} != building ] || g=$((g + FOLDER_G)); done
  echo $g
}
room() {  # GB wanted, what for: true when the disk check still passes with them written, with what already runs and
  local p why  # with MARGIN_G more from other tasks (the check's own two lines, asked with these numbers)
  measure; p=$(pending_g)
  if why=$(FASTH3_DISK_FREE_GB=$((${FREE_G:-0} - p - $1 - MARGIN_G)) FASTH3_DISK_DATA_GB=$((${DATA_G:-0} + p + $1 + MARGIN_G)) $DISK 2>&1); then
    HELD[$2]=; return 0; fi
  [ -n "${HELD[$2]:-}" ] || { HELD[$2]=1
    log "$2 waits for disk: ${FREE_G:-?} G free on /home, ${DATA_G:-unmeasured} G in $DATA; it wants $1 G, what runs still writes $p G, $MARGIN_G G are left for other tasks' jobs; asked with these the check says: ${why:-no answer}"
    note "$2 waits for disk room: ${FREE_G:-?} G free on /home and ${DATA_G:-unmeasured} G in $DATA now; with the $1 G it wants, the $p G that what already runs still writes and $MARGIN_G G for other tasks' jobs, FastH3's disk check would refuse (${why:-no answer}). It starts when a finished row's files are removed or other tasks' finished caches are deleted"; }
  return 1
}
alive() { local c=0 n; for n in $NAMES; do [ ${STATE[$n]} != running ] || c=$((c + 1)); done; echo $c; }
ran_all() { cat $C/*.ran 2> /dev/null | sort -u | grep -c . || true; }
need_jobs() {  # row: the jobs it still needs: one that renders, and before it one that only writes the leaf
  if written ${LABEL[$1]} ${BASE[$1]}; then echo 1; else echo 2; fi; }
jobs_left() {  # what for, jobs it needs, its row: true while the task's job cap leaves them beside what the running
  local r c=0 n b early=1  # chains and the rows that wait before that row still need
  r=$(ran_all)
  for n in $NAMES; do
    [ $n != "$3" ] || early=
    case ${STATE[$n]} in
    running) c=$((c + $(need_jobs $n))) ;;
    todo) b=${BASE[$n]}
      [ -n "$early" ] || continue
      [ $b = - ] || [ ${BSTATE[$b]} != failed ] || continue
      c=$((c + $(need_jobs $n))) ;;
    esac
  done
  [ $((r + c + $2)) -le $CAP ] && return 0
  [ -n "${HELD[cap-$1]:-}" ] || { HELD[cap-$1]=1; log "$1 is not started: it needs $2 jobs, $r jobs ran, the rows before it need up to $c more, cap $CAP"
    note "$1 is not started: it needs $2 jobs (a new leaf takes one job that renders nothing), $r of the task's $CAP jobs ran and the rows before it need up to $c more"; }
  return 1
}
leaf_busy() {  # row: another open row of this task that has its leaf on disk or writes one (one leaf at a time)
  local n
  for n in $NAMES; do
    [ $n != $1 ] || continue
    case ${STATE[$n]} in
    running) echo $n; return 0 ;;
    todo) ! written ${LABEL[$n]} ${BASE[$n]} || { echo $n; return 0; } ;;
    esac
  done
  return 1
}
linked() {  # a script of another open task names this task's cache or rebuilt folders: prints the task
  local t
  for t in $OTHERS; do
    [ -d $P/$t ] || continue
    if grep -rIsqF --include='*.sh' --include='*.py' --include='*.yaml' --include='*.yml' --include='*.env' --include='*.json' --include='*.txt' \
      -e 't1123/dit_cache' -e 't1123/h3-layout' $P/$t; then echo $t; return 0; fi
  done
  return 1
}
remove() {  # folder, why: one of this task's leaves or rebuilt folders, looked at first; its GB and time go to deletes.log
  local p=$1 g t
  case $p in
  /home/smarton/fasth3/data/t1123/dit_cache/minimax-h3/comfy_pruned_s3m*_resident_adaln | \
  /home/smarton/fasth3/data/t1123/dit_cache-*/minimax-h3/transformer_resident_adaln_minimax_h3_*_x1.0 | \
  /home/smarton/fasth3/data/t1123/h3-layout/s3m025 | /home/smarton/fasth3/data/t1123/h3-layout/v1n | \
  /home/smarton/fasth3/data/t1123/h3-layout/v1nm025 | /home/smarton/fasth3/data/t1123/dit_cache-s3m025 | \
  /home/smarton/fasth3/data/t1123/dit_cache-v1n | /home/smarton/fasth3/data/t1123/dit_cache-v1nm025) ;;
  *) log "not removed (no leaf or rebuilt folder of this task): $p"; return 1 ;;
  esac
  case $p in *..* | *' '*) log "not removed (odd path): $p"; return 1 ;; esac
  [ -d "$p" ] && [ ! -L "$p" ] || return 0
  if t=$(linked); then log "not removed: a script of task $t names this task's cache or rebuilt folders ($p stays)"
    [ -n "${HELD[linked]:-}" ] || { HELD[linked]=1; note "$p is not removed: a script under tt-project/$t names this task's cache or rebuilt folders"; }
    return 1; fi
  if find "$p" \( -name '*.mp4' -o -name '*.npy' -o -name '*.png' -o -name '*.jpg' -o -name '*.html' \) -print -quit 2> /dev/null | grep -q .; then
    log "not removed: $p holds a clip, frame, page or .npy"; return 1; fi
  g=$(timeout 100 du -sxBG "$p" 2> /dev/null | cut -f1 | tr -dc 0-9)
  rm -rf -- "$p" || { log "not removed (rm failed): $p"; return 1; }
  echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') removed ${g:-?} G: $p ($2)" >> $C/deletes.log
  log "$2: removed ${g:-?} G: $p"; DATA_AT=0
}
status() {  # one line: each row with its jobs, the bases, the clips, what the next step waits for
  local n b s=
  for n in $NAMES; do
    s="$s$n=${STATE[$n]}"
    [ ! -s $C/$n.ran ] || s="$s (jobs $(sort -u $C/$n.ran | tr '\n' ' ' | sed 's/ $//') ran)"
    [ ${STATE[$n]} != running ] || [ ! -s $C/$n.state ] || s="$s (now: $(tail -1 $C/$n.state | tr '\t' ' '))"
    s="$s; "
  done
  for b in "${!BSTATE[@]}"; do s="${s}base $b=${BSTATE[$b]}; "; done
  echo "${s}$(ls $O/clips/*.mp4 2> /dev/null | grep -c . || true) clips exported to $O/clips, $(ran_all) of $CAP jobs ran, $(free_g) G free on /home, ${DATA_G:-unmeasured} G in $DATA at its last scan. Each job waits its turn in blx04's line, one job of the task at a time"
}
report() {  # the 2-hourly record on the orders this task owns, model-free, from the files above
  local o t; t="task #${TASKNO:-1123} at $(now), from its sequence script (no model): $(status). Records: $C/seq.log, $C/<row>.results, $O/clips/index.jsonl"
  log "report: $t"
  for o in ${OBS:-o379 o408 o423 o425 o426}; do ttp obligation progress $o "$t" > /dev/null 2>&1 || log "report: obligation $o not recorded"; done
  ttp note "$t" > /dev/null 2>&1 || true
}
clean_row() { [ ${STATE[$1]} = ended ] && [ "$(cat $C/$1.done 2> /dev/null)" = 0 ] && exported ${LABEL[$1]} ${PLAN[$1]}; }
over() {  # the submit path refuses every FastH3 job right now (its disk check or a submit hold): prints the refusal, a
  local n l  # running chain's last log line, in the path's own words
  for n in $NAMES; do
    [ ${STATE[$n]} = running ] || continue
    l=$(tail -1 $C/$n.log 2> /dev/null | grep -a 'no FastH3 job until' | sed 's/.*submit refused ([^)]*): //' | cut -c1-300)
    [ -z "$l" ] || { echo "$l"; return 0; }
  done
  return 1
}
base_rows_open() {  # base: a row of it that is still to run or runs
  local n; for n in $NAMES; do [ ${BASE[$n]} = $1 ] && [ ${STATE[$n]} != ended ] && return 0; done; return 1; }
base_rows_clean() {  # base: every row of it ended 0 with its clips exported
  local n; for n in $NAMES; do [ ${BASE[$n]} != $1 ] && continue
    [ ${STATE[$n]} = ended ] && [ "$(cat $C/$n.done 2> /dev/null)" = 0 ] && exported ${LABEL[$n]} ${PLAN[$n]} || return 1; done; }

if [ -n "$GATE" ]; then  # read only: what the gate says now
  measure; echo "gate: ${FREE_G:-?} G free on /home, ${DATA_G:-unmeasured} G in $DATA, what runs still writes $(pending_g) G, margin $MARGIN_G G"
  for g in $LEAF_G $((FOLDER_G + LEAF_G)) $((FILE_G + FOLDER_G + LEAF_G)); do
    if room $g "gate test, $g G"; then echo "gate: $g G more: room"; else echo "gate: $g G more: no room"; fi; done
  exit 0
fi
tick=0
while :; do
  tick=$((tick + 1))
  stop=$(ls $C/*.safety_stop 2> /dev/null | head -1)
  # chains that ended
  for n in $NAMES; do
    [ ${STATE[$n]} = running ] || continue
    alive_pid "${PID[$n]}" && continue
    STATE[$n]=ended; rc=$(cat $C/$n.done 2> /dev/null); label=${LABEL[$n]}
    log "$n ended: chain code ${rc:-none}; $(tail -1 $C/$n.results 2> /dev/null)"
    if [ "$rc" = 0 ] && exported $label ${PLAN[$n]}; then
      remove "$(leafdir $label ${BASE[$n]})" "$n: clips exported, its leaf"
    else
      note "row $n (${label}) ended with chain code ${rc:-none}: $(tail -1 $C/$n.results 2> /dev/null | cut -c1-300). Its files stay; nothing starts it again by itself"
    fi
  done
  # a build that ended
  for b in "${!BSTATE[@]}"; do
    [ ${BSTATE[$b]} = building ] || continue
    alive_pid "${BPID[$b]}" && continue
    rc=$(cat $C/hybrid-$b.rc 2> /dev/null)
    if [ "$rc" = 0 ] && [ -e $R/h3-layout/$b/SOURCE.json ]; then
      BSTATE[$b]=ok; cp $R/h3-layout/$b/SOURCE.json $C/hybrid-$b.SOURCE.json
      w=$(tail -3 $C/hybrid-$b.log | grep -a 'HYBRID1140 ok' | sed 's/.*51 AdaLN linears, //' | cut -c1-160)
      log "base $b built: $w"
      note "base $b built as a regular H3 folder on the CPU for the step adapters: 106 tensors from base H3 (time embedder, AdaLN projections), the rest from the file; $w"
      ttp progress report result --key hybrid-$b "base $b as a regular H3 folder: $w" > /dev/null 2>&1 || true
    else
      BSTATE[$b]=failed
      e=$(grep -aE 'AssertionError|Error|HYBRID1123|HYBRID1140 stopped' $C/hybrid-$b.log | tail -2 | tr '\n' ' ' | cut -c1-500)
      log "base $b build failed rc=${rc:-none}: $e"
      note "base $b did not build as a regular H3 folder (rc ${rc:-none}): $e. Its LightX2V and HyperFlow rows are held"
    fi
  done
  # merged files nothing needs any more: the row ended 0 with its clips exported and no folder is still to be built from it
  for m in "${!ROWOF[@]}"; do
    [ -e $R/weights/$m.safetensors ] && clean_row ${ROWOF[$m]} || continue
    case ${BSTATE[$m]:-removed} in ok | removed | failed) ;; *) base_rows_open $m && continue ;; esac
    rm -f $R/weights/$m.safetensors
    log "$m: merged file removed (record $R/weights/$m.json and its sha256 stay; merge1123.py makes it again)"
  done
  # bases whose rows are all done: folder and cache folder removed
  for b in "${!BSTATE[@]}"; do
    [ ${BSTATE[$b]} = ok ] && base_rows_clean $b || continue
    BSTATE[$b]=removed
    remove $R/h3-layout/$b "base $b: both rows exported, its rebuilt folder"
    remove $R/dit_cache-$b "base $b: both rows exported, its cache folder"
  done
  if [ -n "$stop" ]; then
    [ -n "${HELD[stop]:-}" ] || { HELD[stop]=1; log "safety stop $stop: nothing more starts"; note "a chain stopped on a device fault ($(head -c 200 $stop)): nothing more starts"; }
  elif why=$(over); then
    [ -n "${HELD[over]:-}" ] || { HELD[over]=1; log "the submit path refuses FastH3 jobs ($why): nothing more starts until it admits one"
      note "blx04's submit path refuses FastH3 jobs ($why); $(free_g) G free on /home. This task starts nothing more until a job is admitted; its running chain retries by itself"; }
  else
    HELD[over]=
    # one base build at a time, for the first base that has a row to run
    busy=; for b in "${!BSTATE[@]}"; do [ ${BSTATE[$b]} != building ] || busy=1; done
    if [ -z "$busy" ]; then
      for n in $NAMES; do
        b=${BASE[$n]}; [ $b != - ] && [ ${STATE[$n]} = todo ] && [ ${BSTATE[$b]} = none ] || continue
        jobs_left "base $b" 2 $n || break
        need=$LEAF_G
        if [ ! -e $R/h3-layout/$b/SOURCE.json ]; then
          need=$((FOLDER_G + LEAF_G))
          if [ -n "${ROWOF[$b]:-}" ]; then  # built from a merged file of ours: removed after the build when its own row is done
            mem_ok || break
            if clean_row ${ROWOF[$b]}; then [ ! -e $R/weights/$b.safetensors ] || need=$((FOLDER_G + 1))
            elif [ ! -e $R/weights/$b.safetensors ]; then need=$((FILE_G + FOLDER_G + LEAF_G)); fi
          fi
        fi
        room $need "base $b" || break
        rm -f $C/hybrid-$b.rc
        ( { { [ -z "${ROWOF[$b]:-}" ] || ensure_file $b; } && bash $D/hybrid1123.sh $b; } > $C/hybrid-$b.log 2>&1; echo $? > $C/hybrid-$b.rc) &
        BPID[$b]=$!; echo $! > $C/hybrid-$b.pid; BSTATE[$b]=building
        log "base $b: build started (pid ${BPID[$b]})"
        break
      done
    fi
    # rows, in order
    for n in $NAMES; do
      [ ${STATE[$n]} = todo ] || continue
      [ "$(alive)" -lt 3 ] || break
      b=${BASE[$n]}; label=${LABEL[$n]}
      [ $b = - ] || [ ${BSTATE[$b]} = ok ] || continue
      if kept $label ${PLAN[$n]} && exported $label ${PLAN[$n]}; then STATE[$n]=ended; log "$n: its clips are there already"; continue; fi
      jobs_left "row $n" $(need_jobs $n) $n || continue
      m=${label%%.*}
      if [ $b = - ] && [ ! -e $R/weights/$m.safetensors ]; then  # its merged file was removed for room
        mem_ok || continue
        room $((FILE_G + LEAF_G)) "row $n" || continue
        ensure_file $m || { STATE[$n]=ended; note "row $n ($label) is not started: its merged file could not be made again ($(tail -1 $C/seq.log | cut -c1-200))"; continue; }
      else
        if ! written $label $b; then  # a new leaf: one at a time, and only with room for it
          if o=$(leaf_busy $n); then
            [ -n "${HELD[leaf-$n]:-}" ] || { HELD[leaf-$n]=1; log "row $n waits: it writes a new leaf and row $o has or writes one (one leaf at a time)"; }
            continue
          fi
          room $LEAF_G "row $n" || continue
        fi
      fi
      bash $D/chain1123s.sh $n $label "${PLAN[$n]}" - ${MAX[$n]} > $C/$n.out 2>&1 &
      PID[$n]=$!; STATE[$n]=running; echo "$n $!" >> $C/seq.pids
      log "$n started (pid ${PID[$n]}): $label, plan ${PLAN[$n]}, at most ${MAX[$n]} jobs"
    done
  fi
  left=0; for n in $NAMES; do [ ${STATE[$n]} = ended ] || left=$((left + 1)); done
  run=$(alive); busy=; for b in "${!BSTATE[@]}"; do [ ${BSTATE[$b]} != building ] || busy=1; done
  [ $left -gt 0 ] || break
  # rows that can never start any more: their base failed, or a safety stop
  if [ $run = 0 ] && [ -z "$busy" ]; then
    can=0
    for n in $NAMES; do
      [ ${STATE[$n]} = todo ] || continue; b=${BASE[$n]}
      [ -n "$stop" ] && continue
      [ $b = - ] || [ ${BSTATE[$b]} != failed ] || continue
      [ $(($(ran_all) + $(need_jobs $n))) -le $CAP ] || continue
      can=1
    done
    [ $can = 1 ] || { log "nothing runs and nothing can start: $(for n in $NAMES; do printf '%s=%s ' $n ${STATE[$n]}; done)"; break; }
  fi
  [ $((tick % 15)) -ne 0 ] || log "alive: $(for n in $NAMES; do [ ${STATE[$n]} = ended ] || printf '%s=%s ' $n ${STATE[$n]}; done)$(ran_all) of $CAP jobs ran, $(free_g) G free"
  [ $((tick % 90)) -ne 0 ] || report
  [ $tick -lt 2880 ] || { log "tick limit reached with $left rows not ended"; break; }
  sleep 60
done
wait
log "sequence ends: $(for n in $NAMES; do printf '%s=%s(%s) ' $n ${STATE[$n]} "$(cat $C/$n.done 2> /dev/null)"; done)free $(free_g) G"
