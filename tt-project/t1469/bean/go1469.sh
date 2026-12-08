#!/usr/bin/env bash
# Task 1469, blx04: the start of the shift 12 reference render and its watch, as one detached chain:
#   tt-project/harness/bin/ttp detach --resumable --step none --idle-ok "waits on a Beanfield box and on its render" \
#     go1469d -- bash /home/smarton/fasth3/tt-metal/tt-project/t1469/bean/go1469.sh
# 1. takes yyz2-d30u08, else yyz2-d26u02, once every check of check_box passes (Quad's row free and made with the box
#    answering, its `until` 2.5 h ahead or open, task 1437 ended on d26u02, occupancy, lock, the read-only look, memory,
#    disk, weka cores); 2. tells Quad, records the machine change, stages and starts the render; 3. guards it (Quad's
#    row, its `until`, the harness' should-stop; the box-side watchdog1469.sh looks for a tray soak or a serving-size
#    process) and watches it: clip (marker CLIP-POSTED), then all.
# Steps done are kept in go.state, so a relaunch goes on where it stopped. After a leave or a stop (exit 2) a launch
# with RESUME=1 checks the box again and restarts the job from its saved forwards.
# Exit 5 change record, staging or start failed; 6 a box that Quad's row gives us was refused 5 times, or the box of a
# resume is not free; 7 no box in 3 h; else the watcher's exit (1 died, 2 left or stopped).
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; E=$R/tt-project/t1469
D=/home/smarton/fasth3/data/t1469; T=/mnt/raid/smarton/fasth3-t1469; ST=$D/go.state
TSV=/home/smarton/quad/results/yyz2-803/box-status.tsv
mkdir -p "$D"; [ -n "${TTP_RUN_DIR:-}" ] && echo "$TTP_RUN_DIR" > "$D/chain.run"
say() { echo "[go1469 $(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*"; }
rsh() { timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=20 "$@" < /dev/null; }
look_at() { timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=20 "$1" bash -s < "$E/bean/busy1469.sh" 2>&1; }
has() { grep -q "^$1=" "$ST" 2> /dev/null; }
get() { sed -n "s/^$1=//p" "$ST" 2> /dev/null | tail -n 1; }
put() { echo "$1=$2" >> "$ST"; }
# Quad's row of a box: quad | until | others_device_ok | updated
quad_row() { awk -F'\t' -v b="$1" '$1 == b || "yyz2-" $1 == b {print $2 "|" $5 "|" $6 "|" $7; exit}' "$TSV" 2> /dev/null; }
until_epoch() {  # "04:05 PST 12-08" -> epoch; 0 when open, empty or not readable
  local s; s=$(echo "$1" | sed -n 's/^ *\([0-9][0-9]*:[0-9][0-9]\) P[SD]T \([0-9][0-9]\)-\([0-9][0-9]\) *$/\2-\3 \1/p')
  [ -n "$s" ] || { echo 0; return; }
  TZ=America/Los_Angeles date -d "$(TZ=America/Los_Angeles date +%Y)-$s" +%s 2> /dev/null || echo 0
}
check_box() {  # $1 box: prints why it is not taken (nothing when it may be), sets ROWOK=1 once Quad's row gives it to us
  local b=$1 row st un ot up u look lrc blocking f
  ROWOK=0; FACTS=
  "$TTP" config FastH3 machines.allowed 2> /dev/null | grep -q "\"$b\"" || { echo "machines.allowed does not name it"; return; }
  row=$(quad_row $b); [ -n "$row" ] || { echo "no row in Quad's file"; return; }
  IFS='|' read -r st un ot up <<< "$row"
  case "$st" in free*) ;; *) echo "Quad's row is not free ($st)"; return ;; esac
  case "$ot" in *"did not answer ssh"*) echo "Quad's row was made without the box answering ssh"; return ;; esac
  u=$(until_epoch "$un")
  [ "$u" = 0 ] || [ $((u - $(date +%s))) -ge 9000 ] || { echo "Quad's row gives the box only until $un"; return; }
  [ $b != yyz2-d26u02 ] || [ -e /home/smarton/fasth3/data/t1437/state/FINAL ] || { echo "task 1437 has not ended there"; return; }
  ROWOK=1
  timeout 60 "$TTP" occupancy $b --step test > "$D/occ-$b.txt" 2>&1 || { echo "ttp occupancy --step test: $(tail -n 1 "$D/occ-$b.txt" | cut -c1-200)"; return; }
  timeout 30 "$TTP" lock --probe $b > /dev/null 2>&1 || { echo "the box's lock is held or could not be read"; return; }
  look=$(look_at $b); lrc=$?
  [ $lrc = 0 ] || { echo "the look failed (rc $lrc): $(echo "$look" | head -n 1 | cut -c1-200)"; return; }
  echo "$look" > "$D/look-$b.txt"
  blocking=$(echo "$look" | grep -v -e '^info: ' -e '^$' | head -n 3 | cut -c1-200 | tr '\n' ';')
  [ -z "$blocking" ] || { echo "look: $blocking"; return; }
  # memory, tools, disk (never the root disk) and the cores weka polls on
  f=$(rsh $b 'echo "host=$(hostname -s) cpu=$(lscpu | sed -n "s/^Model name: *//p" | head -n 1 | tr -s " " "_") nproc=$(nproc) avail=$(awk "/MemAvailable/ {printf \"%d\", \$2 / 1048576}" /proc/meminfo) load=$(cut -d" " -f1 /proc/loadavg) uv=$(command -v uv > /dev/null && echo 1 || echo 0) py=$([ -x /usr/bin/python3.10 ] && echo 1 || echo 0) raid=$(df --output=source /mnt/raid/smarton 2> /dev/null | tail -n 1) root=$(df --output=source / | tail -n 1) free=$(df -BG --output=avail /mnt/raid/smarton 2> /dev/null | tail -n 1 | tr -dc 0-9) weka=$(ps -eo psr,pcpu,comm | awk "\$3 ~ /weka/ && \$2 > 20 {print \$1}" | sort -un | tr "\n" "," | sed "s/,\$//")"; lsblk -dno NAME,SIZE,TYPE 2> /dev/null | head -n 12; df -h /mnt/raid/smarton / 2> /dev/null') || { echo "the box did not answer the facts read"; return; }
  echo "$f" > "$D/disk-$b.txt"; f=$(echo "$f" | head -n 1)
  val() { echo "$f" | tr ' ' '\n' | sed -n "s/^$1=//p" | head -n 1; }
  [ "$(val avail)" -ge 220 ] 2> /dev/null || { echo "$(val avail) GB of memory available, 220 needed"; return; }
  [ "$(val uv)" = 1 ] && [ "$(val py)" = 1 ] || { echo "uv or /usr/bin/python3.10 is missing"; return; }
  [ -n "$(val raid)" ] && [ "$(val raid)" != "$(val root)" ] || { echo "/mnt/raid/smarton is missing or on the root disk"; return; }
  [ "$(val free)" -ge 150 ] 2> /dev/null || { echo "$(val free) GB free under /mnt/raid/smarton, 150 needed"; return; }
  for c in $(val weka | tr ',' ' '); do [ "$c" -ge 4 ] && [ "$c" -le 31 ] && { echo "weka polls on core $c, inside 4-31"; return; }; done
  FACTS="$f; Quad's row: $st, until ${un:-open}, read $up"
}
start_job() {  # $1 job name
  rsh $b "rm -f $T/LEAVE; mkdir -p $T/detach" || return 1
  "$TTP" detach --remote $b --dir $T/detach $1 -- env CPUS=4-31 THREADS=28 bash $T/bin/job1469.sh > "$D/start-$b.log" 2>&1; local rc=$?
  say "render start ($1): rc $rc: $(tail -n 3 "$D/start-$b.log" | cut -c1-300 | tr '\n' ' ')"
  return $rc
}

# 1. the box
fresh=0
if ! has box; then
  say "looking for a box: yyz2-d30u08, else yyz2-d26u02"; refused=0; t0=$(date +%s)
  while :; do
    for b in yyz2-d30u08 yyz2-d26u02; do
      why=$(check_box $b); check_box $b > /dev/null  # the second call sets ROWOK and FACTS in this shell
      [ -z "$why" ] && [ -n "$FACTS" ] && { put box $b; put facts "$FACTS"; fresh=1; break 2; }
      [ "$ROWOK" = 1 ] && { refused=$((refused + 1)); say "$b: Quad's row gives it, not taken ($refused): $why"; }
      echo "$b: ${why:-facts not read}" > "$D/wait-$b.txt"
    done
    [ $refused -ge 5 ] && { say "a box that Quad's row gives us was refused $refused times: stopping for a reader"; exit 6; }
    [ $(($(date +%s) - t0)) -lt 10800 ] || { say "no box in 3 h ($(cat "$D"/wait-*.txt 2> /dev/null | cut -c1-200 | tr '\n' ';')): stopping"; exit 7; }
    sleep 240
  done
fi
b=$(get box); say "box: $b ($(get facts))"
if [ $fresh = 0 ] && { ! has started || [ "${RESUME:-0}" = 1 ]; }; then
  why=$(check_box $b); check_box $b > /dev/null
  [ -z "$why" ] && [ -n "$FACTS" ] || { say "$b is not free now: ${why:-facts not read}: nothing started"; exit 6; }
fi
if ! has quad; then
  "$TTP" note --to Quad "FastH3 task 1469 starts one CPU-only reference render on $b now; your row for the box reads free. It uses 28 threads on cores 4-31 at nice 19 and idle I/O (the weka cores stay free), up to about 250 GB of RAM, for about 5 to 7 hours; files only under $T; no chip access, no reset. It stops by itself, at once, when your row for $b stops reading free, when your tray soak shows on the box, or 10 minutes before your row's until time (its state is saved after each forward, so nothing is lost). If you need the box sooner, tell FastH3. We tell you when it has gone. [Authored by AI]"
  put quad $?; say "note to Quad: rc $(get quad)"
fi
if ! has change; then
  "$TTP" machines change add $b "task 1469: one CPU-only float32 reference render of the authors' LightX2V pipeline at video shift 12 (175 frames, 1344x768) under $T, 28 threads on cores 4-31 at nice 19; removed when its files are on blx04" --undo "ssh $b rm -rf $T" --expires 3d > "$D/change-$b.txt" 2>&1; rc=$?
  say "machine change: rc $rc: $(tail -n 2 "$D/change-$b.txt" | cut -c1-200 | tr '\n' ' ')"
  [ $rc = 0 ] || { say "no change record: not staging"; exit 5; }
  put change "$(tr '\n' ' ' < "$D/change-$b.txt" | cut -c1-120)"
fi
if ! has staged; then
  "$TTP" lock $b -- bash "$E/bean/stage1469.sh" $b > "$D/stage-$b.log" 2>&1; rc=$?
  say "staging: rc $rc: $(tail -n 2 "$D/stage-$b.log" | cut -c1-300 | tr '\n' ' ')"
  [ $rc = 0 ] || exit 5
  put staged 1
fi
JOB=$(get job); JOB=${JOB:-bean1469}
if ! has started; then
  start_job $JOB || exit 5
  put started "$(TZ=America/Los_Angeles date +'%m-%d %H:%M PST')"
  "$TTP" note "task 1469: the float32 reference render at video shift 12 (LightX2V, first and last pictures, seed 44, 175 frames, 1344x768, the device twin's start noise; only the shift differs from task 1438's render) was started on $b ($(get facts | cut -c1-200)) at $(get started): first a set-up of about half an hour (Python environment, model files from Hugging Face checked against blx04's sha256 lists), then 4 forwards of about 78 min"
elif [ "${RESUME:-0}" = 1 ]; then
  JOB=bean1469r$(grep -c '^job=' "$ST"); put job $JOB
  rm -f "$D/LEAVE-REQUEST" "$D/STOPPED"; [ -f "$D/watch-$b.state" ] && sed -i 's/left=1/left=0/' "$D/watch-$b.state"
  start_job $JOB || exit 5
  "$TTP" note "task 1469: the reference render at video shift 12 was restarted on $b from its saved forwards (job $JOB)"
fi

# 2. the guard and the watch
stop_now() {  # $1 why: the render is stopped at once (its forwards so far are kept); the watcher then exits 2
  local w; w=$(echo "$1" | tr -d "'\"\`\$\\\\" | cut -c1-200)
  echo "$w" > "$D/STOPPED"
  rsh $b "echo '$w' > $T/LEAVE; p=\$(head -1 $T/ref-s44/pid 2> /dev/null); [ -n \"\$p\" ] && grep -q ref1438.py /proc/\$p/cmdline 2> /dev/null && kill \$p"
  say "guard: stopped at once (ssh rc $?): $w"
  "$TTP" note "task 1469: the reference render on $b was stopped at once ($w); its saved forwards stay in $T/ref-s44 and a relaunch with RESUME=1 goes on from them"
}
guard() {
  local row st un ot up u left
  while sleep 120; do
    if timeout 60 "$TTP" occupancy $b --should-stop bean1469 > /dev/null 2>&1 && [ ! -e "$D/LEAVE-REQUEST" ]; then
      echo "ttp occupancy $b --should-stop bean1469 said stop" > "$D/LEAVE-REQUEST"; say "guard: should-stop, leave asked"
    fi
    row=$(quad_row $b); [ -n "$row" ] || continue
    IFS='|' read -r st un ot up <<< "$row"
    case "$st" in
      free*) ;;
      *) stop_now "Quad's row for $b reads: $(echo "$st" | cut -c1-80)"; return ;;
    esac
    u=$(until_epoch "$un"); [ "$u" = 0 ] && continue
    left=$((u - $(date +%s)))
    if [ $left -lt 600 ]; then stop_now "Quad's row gives $b only until $un"; return; fi
    if [ $left -lt 5400 ] && [ ! -e "$D/LEAVE-REQUEST" ]; then
      echo "Quad's row gives $b only until $un" > "$D/LEAVE-REQUEST"; say "guard: until $un is under 90 min ahead: leave asked at the next saved forward"
    fi
  done
}
guard & gp=$!
rc=0
if [ ! -e "$D/CLIP-POSTED" ]; then
  JOB=$JOB bash "$E/bean/watch1469.sh" $b clip; rc=$?
  [ $rc = 0 ] && { touch "$D/CLIP-POSTED"; say "clip posted; watching on for the decodes after each forward"; }
fi
[ $rc = 0 ] && { JOB=$JOB bash "$E/bean/watch1469.sh" $b all; rc=$?; }
kill $gp 2> /dev/null
say "watch ended: rc $rc"; exit $rc
