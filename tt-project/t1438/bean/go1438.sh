#!/usr/bin/env bash
# Task 1438, blx04: the start of the reference render and its watch, as one detached chain:
#   tt-project/harness/bin/ttp detach --resumable --step none --idle-ok "waits on a Beanfield box and on its render" \
#     go1438d -- bash /home/smarton/fasth3/tt-metal/tt-project/t1438/bean/go1438.sh
# 1. waits for the small dry run's first forward (its end is checked in the background); 2. tries post1438.sh on the twin as a stand-in reference (in the
# background); 3. waits for yyz2-c31u02 or yyz2-c28u02 to be left by task 1417, looks at the box read-only, tells Quad,
# records the machine change, stages and starts the render; 4. watches it: clip (marker CLIP-POSTED), then all.
# Steps done are kept in go.state, so a relaunch goes on where it stopped. Exit 3 prep failed, 4 dry run not as expected,
# 5 change record, staging or start failed, 6 a free box refused 5 times, else the watcher's exit.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; E=$R/tt-project/t1438
D=/home/smarton/fasth3/data/t1438; T=/home/smarton/fasth3-ref1438; RUN=$R/tt-project/state/runs/5207; ST=$D/go.state
TWIN=/home/smarton/fasth3/data/t1205/out/lxhl/lxhl-ex4s-n175-f4-e-s44.yuv
say() { echo "[go1438 $(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*"; }
rsh() { timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=20 "$@" < /dev/null; }
look_at() { timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=20 "$1" bash -s < "$E/bean/busy1438.sh" 2>&1; }
has() { grep -q "^$1=" "$ST" 2> /dev/null; }
get() { sed -n "s/^$1=//p" "$ST" 2> /dev/null | tail -n 1; }
put() { echo "$1=$2" >> "$ST"; }

# 1. the small dry run on blx04 (at 4 threads it lasts hours): a box is taken once its first forward is through, or
#    after 09:05 PST without it; its end (x0 after each forward, the decodes, the decode check) is checked in the
#    background, and a miss leaves the marker DRY-FAILED, which the wait probe reads.
L=$D/dry-small/run.log; GATE_UNTIL=$(date -d "2026-12-07 17:05 UTC" +%s)
prep_rc() { head -c 8 "$RUN/prep1438.rc" 2> /dev/null | tr -d ' \n'; }
drycheck() {
  until [ -e "$D/prep.ok" ]; do
    rc=$(prep_rc)
    if [ -n "$rc" ] && [ "$rc" != 0 ]; then
      echo "prep chain rc $rc: $(tail -n 3 "$RUN/prep1438.log" | cut -c1-300)" > "$D/DRY-FAILED"; say "the prep chain failed (rc $rc)"; return
    fi
    sleep 60
  done
  nf=$(grep -c -E "forward [0-9]+: [0-9.]+ min" "$L"); ne=$(grep -c -E "noise [a-z-]+: .*, equal\)" "$L")
  grep -E "forward [0-9]+:|x0 after|decode check|decoded in" "$L" | cut -c1-420
  if [ "$nf" -lt 4 ] || [ "$ne" -lt 4 ] || ! grep -q "decode check: .*equals" "$L" || grep -q -E "DIFFERS|, differs" "$L"; then
    echo "forwards $nf, equal noise draws $ne, see $L" > "$D/DRY-FAILED"; say "the small dry run is NOT as expected (forwards $nf, equal noise draws $ne)"
  else
    put dry ok; say "small dry run as expected: $nf forwards, $ne noise draws equal, the last x0's decode equals the clip's frames"
  fi
}
# a relaunch does not start a second copy of a background step that an earlier launch still runs
bgalive() { p=$(head -c 12 "$D/$1.pid" 2> /dev/null | tr -d ' \n'); [ -n "$p" ] && grep -q go1438.sh "/proc/$p/cmdline" 2> /dev/null; }
has dry || [ -e "$D/DRY-FAILED" ] || bgalive drycheck || { drycheck & echo $! > "$D/drycheck.pid"; }

# 2. post1438.sh on the twin as a stand-in reference (its result is for the next reader; it holds nothing up)
if ! has posttest && ! bgalive posttest; then
  ( mkdir -p "$D/fake-fetch"; ln -sfn "$TWIN" "$D/fake-fetch/ref.yuv"
    OUT=$D/post-test bash "$E/post1438.sh" "$D/fake-fetch" > "$D/post-test.log" 2>&1; put posttest $?
    say "post1438.sh on the twin as a stand-in: rc $(get posttest): $(tail -n 2 "$D/post-test.log" | cut -c1-300 | tr '\n' ' ')" ) &
  echo $! > "$D/posttest.pid"
fi

# 3. the box
if ! has box; then
  say "waiting for a box that task 1417 has left"; refused=0
  while :; do
    if ! grep -q -E "forward 1: [0-9.]+ min" "$L" 2> /dev/null && [ ! -e "$D/prep.ok" ] && [ "$(date +%s)" -lt "$GATE_UNTIL" ]; then
      rc=$(prep_rc); [ -n "$rc" ] && [ "$rc" != 0 ] && { say "the prep chain failed (rc $rc) before the dry run's first forward: not starting"; exit 3; }
      sleep 60; continue
    fi
    [ -e "$D/DRY-FAILED" ] && { say "the small dry run failed ($(head -c 200 "$D/DRY-FAILED")): not starting"; exit 4; }
    for b in yyz2-c28u08 yyz2-c31u02 yyz2-c28u02; do  # yyz2-c28u08 first: the spec update of 08:57 PST 12-07
      rsh $b "test ! -d /home/smarton/fasth3-ref1417 && test ! -e $T/setup.ok" || continue
      why=
      "$TTP" config FastH3 machines.allowed 2> /dev/null | grep -q "\"$b\"" || why="machines.allowed does not name it"
      if [ -z "$why" ]; then
        timeout 60 "$TTP" occupancy $b --step test > "$D/occ-$b.txt" 2>&1; orc=$?
        [ $orc = 0 ] || why="ttp occupancy --step test rc $orc: $(tail -n 1 "$D/occ-$b.txt" | cut -c1-200)"
      fi
      if [ -z "$why" ]; then
        look=$(look_at $b); lrc=$?
        [ $lrc = 0 ] && [ -z "$look" ] || why="look rc $lrc: $(echo "$look" | head -n 3 | cut -c1-300 | tr '\n' ';')"
      fi
      if [ -n "$why" ]; then refused=$((refused + 1)); say "$b is free of task 1417 but not taken ($refused): $why"; continue; fi
      facts=$(rsh $b 'echo "$(hostname), $(nproc) threads, $(awk "/MemAvailable/ {printf \"%d\", \$2 / 1048576}" /proc/meminfo) GB available, load $(cut -d" " -f1-3 /proc/loadavg)"') || continue
      put box $b; put facts "$facts"; break 2
    done
    [ $refused -ge 5 ] && { say "a box free of task 1417 was refused $refused times: stopping for a reader"; exit 6; }
    sleep 240
  done
fi
b=$(get box); say "box: $b ($(get facts))"
if ! has quad; then
  "$TTP" note --to Quad "FastH3 task 1438 starts one CPU-only reference render on $b now, on the box task 1417 has just left: 28 threads on cores 4-31 (the weka cores and 4 more stay free), up to about 250 GB of RAM, for about 4 to 7 hours, files only under $T, no chip access. If you need the box or start a tray test on it, tell FastH3: the render leaves at its next saved forward (within about 80 minutes). We tell you when it has gone. [Authored by AI]"
  put quad $?; say "note to Quad: rc $(get quad)"
fi
if ! has change; then
  "$TTP" machines change add $b "task 1438: one CPU-only float32 reference render of the authors' LightX2V pipeline (175 frames, 1344x768) under $T, 28 threads on cores 4-31; removed when its files are on blx04" --undo "ssh $b rm -rf $T" --expires 3d > "$D/change-$b.txt" 2>&1; rc=$?
  say "machine change: rc $rc: $(tail -n 2 "$D/change-$b.txt" | cut -c1-200 | tr '\n' ' ')"
  [ $rc = 0 ] || { say "no change record: not staging"; exit 5; }
  put change "$(tr '\n' ' ' < "$D/change-$b.txt" | cut -c1-120)"
fi
if ! has staged; then
  bash "$E/bean/stage1438.sh" $b > "$D/stage-$b.log" 2>&1; rc=$?
  say "staging: rc $rc: $(tail -n 2 "$D/stage-$b.log" | cut -c1-300 | tr '\n' ' ')"
  [ $rc = 0 ] || exit 5
  put staged 1
fi
JOB=$(get job); JOB=${JOB:-bean1438}  # a restart by hand after a stop adds job=<new name> to go.state
if ! has started; then
  rsh $b "rm -f $T/LEAVE; mkdir -p $T/detach"
  "$TTP" detach --remote $b --dir $T/detach $JOB -- env CPUS=4-31 THREADS=28 bash $T/bin/job1438.sh > "$D/start-$b.log" 2>&1; rc=$?
  say "render start: rc $rc: $(tail -n 3 "$D/start-$b.log" | cut -c1-300 | tr '\n' ' ')"
  [ $rc = 0 ] || exit 5
  put started "$(TZ=America/Los_Angeles date +'%m-%d %H:%M PST')"
  "$TTP" note "task 1438: the float32 reference render (LightX2V, first and last pictures, seed 44, 175 frames, 1344x768, the device twin's start noise) was started on $b ($(get facts)) at $(get started): first a set-up of about half an hour (Python environment, model files from Hugging Face checked against blx04's sha256 lists), then 4 forwards; the RATE note follows the first forward"
fi

# 4. the guard and the watch
guard() {  # asks the render to leave when the box is wanted; on a reserve serving box a serving-size process stops it at once
  while sleep 120; do
    if timeout 60 "$TTP" occupancy $b --should-stop bean1438 > /dev/null 2>&1 && [ ! -e "$D/LEAVE-REQUEST" ]; then
      echo "ttp occupancy $b --should-stop bean1438 said stop" > "$D/LEAVE-REQUEST"; say "guard: should-stop, leave asked"
    fi
    [ $b = yyz2-c28u02 ] || [ $b = yyz2-c28u08 ] || continue  # both are reserve serving boxes
    look=$(look_at $b) || continue
    tray=$(echo "$look" | grep "^tray test sign" | head -n 1)
    if [ -n "$tray" ] && [ ! -e "$D/LEAVE-REQUEST" ]; then  # a tray test: leave at the next saved forward (the watcher passes it on)
      echo "$tray" > "$D/LEAVE-REQUEST"; say "guard: $tray on $b: leave asked at the next saved forward"
    fi
    hit=$(echo "$look" | grep "^process not ours" | head -n 1); [ -n "$hit" ] || continue
    # a second look 30 s later at the same pid: a short-lived tool (12-07 10:39 PST: Quad's log archive, gzip) is no serving worker
    hp=$(echo "$hit" | sed -n 's/^process not ours: pid \([0-9]*\),.*/\1/p'); sleep 30
    look=$(look_at $b) || continue
    hit=$(echo "$look" | grep "^process not ours: pid $hp," | head -n 1)
    [ -n "$hit" ] || { say "guard: pid $hp on $b was gone or small 30 s later: no stop"; continue; }
    rsh $b "echo 'serving guard' > $T/LEAVE; p=\$(head -1 $T/ref-s44/pid 2> /dev/null); [ -n \"\$p\" ] && grep -q ref1438.py /proc/\$p/cmdline 2> /dev/null && kill \$p"
    say "guard: $hit on $b (seen twice, 30 s apart): the render was stopped at once, its state is kept per forward"
    "$TTP" note "task 1438: a process that is not ours appeared on the reserve serving box $b ($hit; seen twice, 30 s apart); the reference render was stopped at once and its saved forwards stay in $T/ref-s44"
    return
  done
}
guard & gp=$!
rc=0
if [ ! -e "$D/CLIP-POSTED" ]; then
  JOB=$JOB bash "$E/bean/watch1438.sh" $b clip; rc=$?
  [ $rc = 0 ] && { touch "$D/CLIP-POSTED"; say "clip posted; watching on for the decodes after each forward"; }
fi
[ $rc = 0 ] && { JOB=$JOB bash "$E/bean/watch1438.sh" $b all; rc=$?; }
kill $gp 2> /dev/null
say "watch ended: rc $rc"; exit $rc
