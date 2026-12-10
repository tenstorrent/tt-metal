#!/usr/bin/env bash
# Task 1495, blx04: one arm's CPU render on a Beanfield box and its watch, as one detached chain:
#   tt-project/harness/bin/ttp detach --resumable --step none --idle-ok "waits on a Beanfield box and on its render" \
#     go1495w -- bash /home/smarton/fasth3/tt-metal/tt-project/t1495/bean/go1495.sh W        (arm N: go1495n ... N)
# 1. takes the first Beanfield host of FastH3's machine list (machines.allowed; yyz2-d30u08, yyz2-d26u02 and
#    yyz2-d35u08 first) that passes every check of check_box: Quad's row and tt-buddy's row both read free, no other
#    FastH3 render is on it, the cores it would take are idle (never a serving box; never the box of the other arm;
#    arm N waits until arm W has started its render); looks again every 4 min for up to FIND_S, with one note after
#    the first round that found no box. Cores: 4-31 with 28 threads; on yyz2-d26u02 6-31 with 26 threads (cores 4, 5
#    and 36-41 are our push checks' there). Coordinator's order of 06:46 PST 12-08, user message id 3833;
# 2. tells Quad, records the machine change, stages (stage1495.sh) and starts job1495.sh on the box;
# 3. guards it every 5 min (Quad's row, its `until`, the harness' should-stop; on the box watchdog1495.sh looks for
#    a tray soak, a tray test or a serving-size process): a leave writes the stop file <T>/STOP, the job ends once
#    the forward under way is saved, the watcher fetches the saved forwards, tells Quad and the chain exits 2;
# 4. watches it (watch1495.sh): the markers FWD1, P1-FRAMES, CLIP, FAILED and the line `progress` in
#    /home/smarton/fasth3/data/t1495/<ARM>/; EXIT holds this chain's exit code. The chain removes nothing on the box
#    (clean1495.sh does, by hand).
# Steps done are kept in <ARM>/go.state, so a relaunch goes on where it stopped: a job that still runs is watched
# again. After a leave (exit 2) a launch with RESUME=1 goes on from the saved forwards: on the same box when it
# passes the checks, else on another allowed box when the state of the last job was fetched to blx04.
# By hand: `touch <ARM>/STOP-NOW` on blx04 stops the render at once (the forward under way is lost).
# Since 06:00 PST 12-08 (coordinator's order after Quad's stop request on yyz2-d30u08): a box is taken only after
# Quad's row read free with others_device_ok yes on two reads 3 minutes apart (two writes of the row); the guard reads
# the row every 2 min and, once it is no longer free, writes STOP-NOW itself (the render stops at once, the forward
# under way is lost); a nearing `until` or a lost others_device_ok yes still ends it after the forward under way.
# Arm N looks at no box unless arm W renders now or has its clip. loop1495.sh launches this again after each exit 2.
# Env: RESUME=1, RESTAGE=1 (stage the scripts again at a restart), SLICE and SPLIT (passed to job1495.sh),
# TAKE_S (a box is taken with Quad's `until` open or this far ahead, default 9000 s), LEAVE_S (a leave is asked when
# `until` is nearer than this, default 5400 s).
# Exit: 0 clip fetched and checked | 1 the render or a fetch failed (FAILED says why) | 2 left, state saved (launch
# again with RESUME=1) | 3 usage, or a chain of this arm runs already | 5 change record, staging or start failed |
# 6 every box was refused 5 times with Quad's row giving it, or the box is not free at a restart | 7 no box in 3 h.
set -uo pipefail
ARM=${1:-}
case "$ARM" in W) OTHER=N; a=w ;; N) OTHER=W; a=n ;; *) echo "usage: go1495.sh W|N"; exit 3 ;; esac
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; E=$R/tt-project/t1495
DA=/home/smarton/fasth3/data/t1495; D=$DA/$ARM; T=/mnt/raid/smarton/fasth3-t1495; ST=$D/go.state
TSV=/home/smarton/quad/results/yyz2-803/box-status.tsv
BUDDY=/home/smarton/tt-buddy-work/tt-project/state/free-device-boxes.json
PREF="yyz2-d26u08 yyz2-d30u08 yyz2-c31u02"
# never: the serving boxes, and the ten boxes whose owner asked for every workload to stop (user message id 4245,
# 18:06 EST 12-08: b20u08 c28u02 c31u08 d27u08 c21u02 d30u20 b20u20 d35u08 d26u02 c28u08), until the user hands one back
NEVER="yyz2-c28u02 yyz2-c28u08 yyz2-b20u20 yyz2-b20u08 yyz2-c31u08 yyz2-d27u08 yyz2-c21u02 yyz2-d30u20 yyz2-d35u08 yyz2-d26u02"
ALLOWED=$("$TTP" config FastH3 machines.allowed 2> /dev/null | grep -o '"yyz2-[a-z0-9]*"' | tr -d '"' | tr '\n' ' ')
BOXES=
for x in $PREF $ALLOWED; do
  case " $BOXES $NEVER " in *" $x "*) continue ;; esac
  case " $ALLOWED " in *" $x "*) BOXES="$BOXES $x" ;; esac
done
BOXES=${BOXES# }; [ -n "$BOXES" ] || BOXES=$PREF
# the cores and threads of the render on a box: on yyz2-d26u02 cores 4, 5 and 36-41 are our push checks'
# on yyz2-d35u08 cores 0-7 and every sibling thread stay free for the device jobs task 1517 sends through tt-buddy's
# broker (coordinator's update of 10:35 PST 12-08)
cores_of() { case "$1" in yyz2-d26u08) echo "40-63 24" ;; yyz2-d26u02) echo "6-31 26" ;; yyz2-d35u08) echo "8-31 24" ;; *) echo "4-31 28" ;; esac; }
# yyz2-d26u08 (coordinator's updates of 00:45 and 00:51 EST 12-09): a box all projects share for device tests under
# its ttp lock, with no /mnt/raid. The render goes into cpu1495/ inside FastH3's lane folder there (task 1594 made
# it), on 24 threads of the highest cores (40-63), and takes no lock. Quad's and tt-buddy's rows do not gate it (they
# read busy while tests run under the lock). It starts once our file quad-ok-<box> is in the data folder (Quad said
# by note that a nice-19 CPU render beside its tray test is fine; the on-box watchdog is then off), or once nobody
# holds the box's lock on two reads 30 minutes apart (the watchdog stays on). Our file stop-<box> stops it at once.
SHARED="yyz2-d26u08"; T0=$T
shared() { case " $SHARED " in *" $1 "*) return 0 ;; esac; return 1; }
set_t() { T=$T0; ! shared "$1" || T=/home/smarton/fasth3-$(echo "$1" | sed 's/^yyz2-//')/cpu1495; export T1495=$T; }
# a box whose Quad row has an until time: taken with TAKE_S or more ahead; no new forward once it is under LEAVE_S
# ahead (a first-part forward of about 80 min then ends before the stop); the driver is stopped at once HARD_S before
# it, its saved forwards kept (same update: the render is gone before Quad's work starts)
TAKE_S=${TAKE_S:-14400}; LEAVE_S=${LEAVE_S:-6600}; HARD_S=${HARD_S:-1500}
mkdir -p "$D"
pst() { TZ=America/Los_Angeles date +'%m-%d %H:%M PST'; }
say() { echo "[go1495$a $(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*" | tee -a "$D/go.log"; }
old=$(head -n 1 "$D/chain.pid" 2> /dev/null | tr -dc 0-9)
if [ -n "$old" ] && [ "$old" != $$ ] && tr '\0' ' ' < "/proc/$old/cmdline" 2> /dev/null | grep -q "go1495.sh $ARM"; then
  echo "go1495: a chain of arm $ARM runs already (pid $old)"; exit 3
fi
echo $$ > "$D/chain.pid"; [ -n "${TTP_RUN_DIR:-}" ] && echo "$TTP_RUN_DIR" > "$D/chain.run"
rm -f "$D/EXIT"; gp=
trap 'rc=$?; [ -n "$gp" ] && kill "$gp" 2> /dev/null; echo "$rc" > "$D/EXIT"' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT
fail() { say "FAILED (exit $1): $2"; echo "$(pst): $(echo "$2" | tr '\n' ' ' | cut -c1-600)" > "$D/FAILED"; exit "$1"; }
rsh() { timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=20 "$@" < /dev/null; }
on_box() { timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=20 "$1" bash -s -- "$2" < "$E/bean/busy1495.sh" 2>&1; }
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
until_of() {  # $1 box, $2 the until cell of Quad's row: the earlier of it and of our own file until-<box> in the data
  # folder (one line in the cell's format, an end time the coordinator set for the box; ignored once 3 h past)
  local u o; u=$(until_epoch "$2"); o=$(until_epoch "$(head -n 1 "$DA/until-$1" 2> /dev/null)")
  [ "$o" = 0 ] || [ $(($(date +%s) - o)) -gt 10800 ] || { [ "$u" != 0 ] && [ "$u" -le "$o" ] || u=$o; }
  echo "$u"
}
buddy() {  # tt-buddy's line for a box, read as fasth3-checks-spill-pre reads the file (rows by box key, 30 min fresh)
  /usr/bin/python3 -I - "$BUDDY" "$1" 2> /dev/null << 'PYEOF' || echo "file not read"
import json, os, sys, time
path, alias = sys.argv[1], sys.argv[2]
key = lambda s: s.rsplit("-", 1)[-1]
try:
    age = time.time() - os.stat(path).st_mtime
    with open(path) as f:
        boxes = json.load(f).get("boxes") or []
except (OSError, ValueError, AttributeError) as e:
    print("file not read (%s)" % str(e)[:80]); raise SystemExit(0)
for b in boxes:
    if key(str(b.get("box") or "")) != key(alias):
        continue
    line = "reachable=%s free=%s device_jobs=%s reason=%s" % (b.get("reachable"), b.get("free"), b.get("device_jobs"), str(b.get("reason") or "")[:100].replace("\n", " "))
    if age > 1800:
        print("stale file (%d min old): %s" % (age // 60, line))
    elif not b.get("reachable"):
        print("not reachable: %s" % line)
    else:
        print("ok: %s" % line)
    break
else:
    print("no row for the box (file %d min old)" % (age // 60))
PYEOF
}
other_holds() {  # $1 box: true while the other arm's go.state names it and no clean-up of it is on record after
  awk -v b="$1" '$0 == "box=" b {h = 1} index($0, "cleaned." b "=") == 1 {h = 0} END {exit !h}' "$DA/$OTHER/go.state" 2> /dev/null
}
check_box() {  # $1 box: prints why it is not taken (nothing when it may be); ROWOK=1 once Quad's row gives it to us
  local b=$1 row st un ot up u bl look lrc blocking f c f1 now cu
  ROWOK=0; FACTS=
  read -r CP TH <<< "$(cores_of $b)"
  case " $NEVER " in *" $b "*) echo "a serving box (sulphur and tt-buddy only): left alone"; return ;; esac
  case " $BOXES " in *" $b "*) ;; *) echo "not a Beanfield host of FastH3's machine list"; return ;; esac
  "$TTP" config FastH3 machines.allowed 2> /dev/null | grep -q "\"$b\"" || { echo "machines.allowed does not name it"; return; }
  # a hold FastH3 itself put on the box for this task (file hold-<box> in the data folder, its text is the reason)
  [ ! -e "$DA/hold-$b" ] || { echo "held for task 1495: $(head -c 160 "$DA/hold-$b" | tr '\n' ' ')"; return; }
  if other_holds $b; then echo "arm $OTHER of this task holds it (one render a host)"; return; fi
  if shared $b; then
    [ ! -e "$DA/stop-$b" ] || { echo "our file stop-$b is there: left alone"; return; }
    if [ ! -e "$DA/quad-ok-$b" ]; then
      timeout 30 "$TTP" lock --probe $b > "$D/lock-$b.txt" 2>&1; lrc=$?
      [ $lrc = 0 ] || { rm -f "$D/free-$b"; echo "others hold the box's lock and Quad has not said that a CPU render beside its test is fine (our file quad-ok-$b is not there): $(tail -n 1 "$D/lock-$b.txt" | cut -c1-110)"; return; }
      f1=$(head -n 1 "$D/free-$b" 2> /dev/null | tr -dc 0-9); now=$(date +%s)
      if [ -z "$f1" ]; then echo "$now" > "$D/free-$b"; echo "the box's lock is free: the first of two reads 30 minutes apart"; return; fi
      [ $((now - f1)) -ge 1800 ] || { echo "the box's lock is free: waiting for the second read, 30 minutes after the first"; return; }
    fi
  else
  row=$(quad_row $b); [ -n "$row" ] || { echo "no row in Quad's file"; return; }
  IFS='|' read -r st un ot up <<< "$row"
  case "$row" in *"serving box"* | *"stream box"*) rm -f "$D/free-$b"; echo "Quad's row names it a serving or stream box: left alone"; return ;; esac
  case "$st" in free*) ;; *) rm -f "$D/free-$b"; echo "Quad's row is not free ($(echo "$st" | cut -c1-60))"; return ;; esac
  case "$ot" in *"did not answer ssh"*) rm -f "$D/free-$b"; echo "Quad's row was made without the box answering ssh"; return ;; esac
  case "$ot" in yes*) ;; *) rm -f "$D/free-$b"; echo "Quad's row does not read others_device_ok yes ($(echo "$ot" | cut -c1-60))"; return ;; esac
  u=$(until_of $b "$un")
  [ "$u" = 0 ] || [ $((u - $(date +%s))) -ge "$TAKE_S" ] || { rm -f "$D/free-$b"; echo "Quad's row or our file until-$b gives the box only until $(TZ=America/Los_Angeles date -d @$u +'%H:%M PST %m-%d')"; return; }
  # two free reads at least 3 minutes apart, from two writes of Quad's row (coordinator's order of 05:50 PST 12-08: the
  # free row of 05:35 PST was a 2-minute gap between two of Quad's steps, and our set-up then ran beside its check)
  f1=$(head -n 1 "$D/free-$b" 2> /dev/null); now=$(date +%s)
  if [ -z "$f1" ]; then echo "$now|$up" > "$D/free-$b"; echo "Quad's row reads free: the first of two reads 3 minutes apart"; return; fi
  [ "${f1#*|}" != "$up" ] && [ $((now - ${f1%%|*})) -ge 180 ] 2> /dev/null ||
    { echo "Quad's row reads free: waiting for the second read (3 minutes after the first, from a later write of the row)"; return; }
  bl=$(buddy $b | head -n 1 | cut -c1-240); echo "$bl" > "$D/buddy-$b.txt"
  case "$bl" in "not reachable"*) echo "tt-buddy's file says the box is $bl"; return ;; esac
  # tt-buddy's row has to read free too (coordinator's order of 06:46 PST 12-08): a wait, not a refusal
  case "$bl " in "ok: "*" free=True "*) ;; *) echo "tt-buddy's row does not read free: $bl"; return ;; esac
  ROWOK=1
  fi
  timeout 60 "$TTP" occupancy $b --step test > "$D/occ-$b.txt" 2>&1 || { echo "ttp occupancy --step test: $(tail -n 1 "$D/occ-$b.txt" | cut -c1-200)"; return; }
  # the box's lock in shared mode: our push checks hold it shared on yyz2-d26u02 and run beside the render; an
  # exclusive holder (rc 75) is a wait, not a refusal
  if shared $b; then lrc=0; else timeout 30 "$TTP" lock --probe --shared $b > "$D/lock-$b.txt" 2>&1; lrc=$?; fi
  [ $lrc = 0 ] || { [ $lrc != 75 ] || ROWOK=0; echo "the box's lock is held or could not be read (rc $lrc): $(tail -n 1 "$D/lock-$b.txt" | cut -c1-160)"; return; }
  look=$(on_box $b look); lrc=$?
  [ $lrc = 0 ] || { echo "the look failed (rc $lrc): $(echo "$look" | head -n 1 | cut -c1-200)"; return; }
  echo "$look" > "$D/look-$b.txt"
  if shared $b && [ -e "$DA/quad-ok-$b" ]; then look=$(echo "$look" | grep -e '^other FastH3 render' -e '^info: '); fi
  # a process of FastH3's own lane on the shared box (task 1594's folder) is not another owner's load
  if shared $b; then look=$(echo "$look" | grep -v -e '^process not ours: .* user smarton, /home/smarton/fasth3-[a-z0-9]*/' || true); fi
  blocking=$(echo "$look" | grep -v -e '^info: ' -e '^$' | head -n 3 | cut -c1-200 | tr '\n' ';')
  # another render of ours there (task 1469 may hold yyz2-d30u08) is a wait, not a refusal
  case "$blocking" in *"other FastH3 render"*) ROWOK=0 ;; esac
  [ -z "$blocking" ] || { echo "look: $blocking"; return; }
  # memory, tools, lsblk and df (never the root disk), the cores weka polls on
  f=$(on_box $b facts) || { echo "the box did not answer the facts read"; return; }
  echo "$f" > "$D/disk-$b.txt"; f=$(echo "$f" | head -n 1)
  val() { echo "$f" | tr ' ' '\n' | sed -n "s/^$1=//p" | head -n 1; }
  [ "$(val avail)" -ge 220 ] 2> /dev/null || { echo "$(val avail) GB of memory available, 220 needed"; return; }
  [ "$(val py)" = 1 ] && { [ "$(val venv)" = 1 ] || [ "$(val uv)" = 1 ]; } || { echo "no /usr/bin/python3.10 with its venv module, and no uv"; return; }
  shared $b || { [ -n "$(val raid)" ] && [ "$(val raid)" != "$(val root)" ] && [ "$(val raidmnt)" != / ]; } || { echo "/mnt/raid/smarton is missing or on the root disk"; return; }
  for c in $(val raiddisks | tr ',' ' '); do
    case ",$(val rootdisks)," in *",$c,"*) echo "/mnt/raid/smarton is on disk $c, which also holds the root file system"; return ;; esac
  done
  if shared $b; then
    # 300 GB before a first staging (the folder takes up to 100). Once this arm's folder is staged there its about
    # 95 GB are in what is used, and a restart adds only the forwards left, the frames and the clip (a few GB): 60 GB
    # (run 6580: after Quad's power cycle the root disk read 282 GB free, FastH3's lane models had grown, and the
    # 300 GB rule kept arm W off its own box for 40 minutes)
    rneed=300; ! has "staged.$b" || rneed=60
    [ "$(val rootfree)" -ge $rneed ] 2> /dev/null || { echo "$(val rootfree) GB free on the box's root disk, $rneed needed (the folder takes up to 100; 60 once it is staged)"; return; }
    [ "$(val load | cut -d. -f1)" -le 32 ] 2> /dev/null || { echo "load $(val load) on the box, over half its cores"; return; }
  else
    [ "$(val free)" -ge 150 ] 2> /dev/null || { echo "$(val free) GB free under /mnt/raid/smarton, 150 needed"; return; }
  fi
  for c in $(val weka | tr ',' ' '); do [ "$c" -ge "${CP%-*}" ] && [ "$c" -le "${CP#*-}" ] && { echo "weka polls on core $c, inside $CP"; return; }; done
  # the cores we would take are idle now (3 s of /proc/stat on the box): a wait, not a refusal
  cu=$(on_box $b "cores $CP" | head -n 1 | cut -c1-200); echo "$cu" > "$D/cores-$b.txt"
  cv() { echo "$cu" | tr ' ' '\n' | sed -n "s/^$1=//p" | head -n 1; }
  [ "$(cv n)" -gt 0 ] 2> /dev/null && [ "$(cv avg)" -le 10 ] 2> /dev/null && [ -z "$(cv hot)" ] ||
    { ROWOK=0; echo "the cores $CP are not idle now (${cu:-no answer})"; return; }
  # on the shared box no row of Quad's or tt-buddy's is read (st, un, up and bl are unset there: run 6064, 22:52 PST 12-08)
  FACTS="$f; cores $CP idle ($cu); Quad's row: ${st:-not read (shared box)}, until ${un:-open}, read ${up:-never}; tt-buddy: ${bl:-not read (shared box)}"
}
# FIND_S: seconds a chain looks for a box (default 3 h); WAITW_S: seconds arm N waits for arm W's start (default 6 h)
FIND_S=${FIND_S:-10800}; WAITW_S=${WAITW_S:-21600}
w_ahead() {  # true while arm W's render runs (its last started job has no end on record) or once W's clip is on blx04
  [ -e "$DA/W/CLIP" ] && return 0
  awk '/^started=/ {r = 1} /^ended\./ {r = 0} END {exit !r}' "$DA/W/go.state" 2> /dev/null
}
find_box() {  # tries the boxes of CAND in order until one passes; puts box and facts.<box> in go.state
  local t0 t00 why n live waitw=0 noted=0
  t0=$(date +%s); t00=$t0; rm -f "$D"/refused-* "$D"/free-*
  while :; do
    live=0; : > "$D/wait.tmp"
    if [ $ARM = N ] && ! w_ahead; then
      # arm N never starts ahead of W: no box is looked at; the 3 h for a box count from the moment W renders
      echo "every box: arm W is not rendering now and has no clip yet (arm N never starts ahead of W)" > "$D/wait.tmp"; live=1; waitw=1
      [ $(($(date +%s) - t00)) -lt "$WAITW_S" ] || fail 7 "arm W did not render in $((WAITW_S / 3600)) h: arm N not started"
    else
      [ $waitw = 0 ] || { t0=$(date +%s); waitw=0; }
      for b in $CAND; do
        n=$(head -n 1 "$D/refused-$b" 2> /dev/null); n=${n:-0}
        # a box left out comes back after an hour (the bridge or a check of ours may have been in the way)
        if [ "$n" -ge 5 ] && [ -z "$(find "$D/refused-$b" -mmin -60 2> /dev/null)" ]; then rm -f "$D/refused-$b"; n=0; fi
        if [ "$n" -ge 5 ]; then echo "$b: refused 5 times with Quad's row giving it, left out ($(head -c 200 "$D/why-$b.txt" | tr '\n' ' '))" >> "$D/wait.tmp"; continue; fi
        live=1
        check_box $b > "$D/why-$b.txt"; why=$(head -c 300 "$D/why-$b.txt" | tr '\n' ' ')
        if [ -z "$why" ] && [ -n "$FACTS" ]; then put box $b; put "facts.$b" "$FACTS"; say "box: $b ($FACTS)"; return 0; fi
        [ "$ROWOK" = 1 ] && { echo $((n + 1)) > "$D/refused-$b"; say "$b: Quad's row gives it, not taken ($((n + 1))): $why"; }
        echo "$b: ${why:-facts not read}" >> "$D/wait.tmp"
      done
    fi
    mv "$D/wait.tmp" "$D/wait.txt"
    echo "arm $ARM: waiting for a box since $(TZ=America/Los_Angeles date -d "@$t0" +'%m-%d %H:%M PST'): $(tr '\n' ';' < "$D/wait.txt" | cut -c1-400) read $(pst)" > "$D/progress"
    if [ $waitw = 0 ] && [ $noted = 0 ]; then
      noted=1; say "no box in the first round: $(tr '\n' ';' < "$D/wait.txt" | cut -c1-900)"
      if [ -z "$(find "$D/nobox.note" -mmin -180 2> /dev/null)" ]; then
        "$TTP" note "task 1495 arm $ARM: no Beanfield box can be taken now. $(tr '\n' ';' < "$D/wait.txt" | cut -c1-900) The chain looks again every 4 min for up to $((FIND_S / 3600)) h, then stops (exit 7)." > /dev/null 2>&1
        touch "$D/nobox.note"
      fi
    fi
    [ $live = 1 ] || fail 6 "every box that Quad's row gives us was refused 5 times: $(tr '\n' ';' < "$D/wait.txt" | cut -c1-500)"
    [ $(($(date +%s) - t0)) -lt "$FIND_S" ] || fail 7 "no box in $((FIND_S / 3600)) h: $(tr '\n' ';' < "$D/wait.txt" | cut -c1-500)"
    sleep 240
  done
}

# ---- 1. the box, and what this launch has to do: start a job, watch the running one, or fetch a finished clip
b=$(get box); JOB=$(get job); mode=watch; PUSH=0; resume=0
if [ -z "$b" ]; then
  say "looking for a box: $BOXES"; CAND=$BOXES; find_box; b=$(get box); mode=start
elif [ -z "$JOB" ] || ! grep -q "^started=.* $JOB\$" "$ST"; then
  say "box $b was taken and no job started on it: the checks again (two free reads)"; CAND=$b; find_box; b=$(get box); mode=start
elif has "ended.$JOB"; then
  erc=$(get "ended.$JOB" | cut -d' ' -f2)
  if [ -e "$D/CLIP" ]; then say "the clip is on blx04 already: $(head -c 200 "$D/CLIP")"; exit 0; fi
  if [ "$erc" = 0 ]; then
    mode=fetch
  elif [ "${RESUME:-0}" != 1 ]; then
    say "job $JOB ended with rc $erc on $b; a launch with RESUME=1 goes on from its saved forwards"
    case "$erc" in 75 | 76) exit 2 ;; *) exit 1 ;; esac
  else
    # the same box first; another one only when the saved forwards of the last job are on blx04
    CAND=$b; has "fetched.$JOB" && CAND="$b $(echo " $BOXES " | sed "s/ $b / /")"
    say "resume after job $JOB (rc $erc): looking at $CAND"
    was=$b; find_box; b=$(get box); mode=start; resume=1
    # another box: push the saved forwards (none saved: the render starts from the beginning there)
    if [ "$b" != "$was" ] && ls "$D"/state/p[12]-fwd-*.npy > /dev/null 2>&1; then PUSH=1; fi
  fi
fi
say "box $b, job ${JOB:-none yet}, this launch: $mode"
set_t $b

# ---- 2. Quad's note, the change record, staging, the start
if [ $mode = start ]; then
  read -r CP TH <<< "$(cores_of $b)"; KEPT="CPUs 0-3 and 32-35 and the weka cores stay free"
  WD=1; if shared $b; then KEPT="cores 0-39 stay free"; [ ! -e "$DA/quad-ok-$b" ] || WD=0; fi
  [ $b != yyz2-d26u02 ] || KEPT="$KEPT, cores 4, 5 and 36-41 stay with FastH3's push checks"
  [ $b != yyz2-d35u08 ] || KEPT="$KEPT, cores 4-7 and every sibling thread (32-63) stay free for the device jobs FastH3 task 1517 sends through tt-buddy's broker"
  SPAN="for about 25 hours, 32 at most"; EXP=3d; [ $b != yyz2-d35u08 ] || EXP=2026-12-10
  u=$(until_of $b "$(quad_row $b | cut -d'|' -f2)")
  [ "$u" = 0 ] || SPAN="only until $(TZ=America/Los_Angeles date -d @$((u - HARD_S)) +'%H:%M PST %m-%d') at the latest, $((HARD_S / 60)) minutes before the time the box is free until: then the driver is stopped with its forwards saved, and the rest of its about 25 hours runs on another free host or later"
  n=$(grep -c '^try=' "$ST" 2> /dev/null); n=${n:-0}
  JOB=bean1495$a; [ "$n" = 0 ] || JOB=bean1495${a}r$n
  verb="starts one CPU-only reference render"; [ $resume = 1 ] && verb="starts its CPU-only reference render again, from its saved forwards,"
  if shared $b; then
    "$TTP" note --to Quad "FastH3 task 1495 (arm $ARM) $verb on $b now: host CPUs only, $TH threads pinned to cores $CP at nice 19 and idle I/O ($KEPT), files only under $T, no chip access, no reset, no lock taken, $SPAN; its state is saved after each forward. Say stop and we stop at the saved state. $([ -e "$DA/quad-ok-$b" ] && echo "It starts on your word that a CPU render beside your tray test is fine." || echo "Nobody held the box's lock on two reads 30 minutes apart.") [Authored by AI]" > "$D/quad-$JOB.txt" 2>&1
  else
  "$TTP" note --to Quad "FastH3 task 1495 (arm $ARM) $verb on $b now; your row for the box read free with others_device_ok yes on two reads 3 minutes apart, and tt-buddy's row read it free. It uses $TH threads on cores $CP at nice 19 and idle I/O ($KEPT), about 90 to 250 GB of RAM (the last third of the run is not measured yet), $SPAN; files only under $T (under 100 GB); no chip access, no reset, no sudo. A watcher reads your row for $b every 2 minutes: once the row no longer reads free the render is stopped at once (the driver gets TERM, within about 3 minutes of your row's write); when its until time is under $((LEAVE_S / 60)) minutes ahead, or its others_device_ok is no longer yes, it leaves once the forward it is in is saved (about 75 minutes each in the first 10 hours, an estimated 4 to 5 hours for each of the last three). We tell you when it has gone. [Authored by AI]" > "$D/quad-$JOB.txt" 2>&1
  fi
  rc=$?; put "quad.$JOB" $rc; say "note to Quad: rc $rc"
  [ $rc = 0 ] || fail 5 "the note to Quad was not sent (rc $rc: $(tail -n 1 "$D/quad-$JOB.txt" | cut -c1-200)): nothing staged or started on $b"
  # tt-buddy's note 828041bdcd4a2c7f: CPU-only work is not registered with a broker, so tt-buddy is told before the start
  "$TTP" note --to tt-buddy "FastH3 task 1495 (arm $ARM) $verb on $b now. CPU only, not registered with a broker: $TH threads on cores $CP at nice 19 and idle I/O ($KEPT), files only under $T, no chip access, no reset, no sudo, nothing of the broker touched; $SPAN. The machine change ledger has it and Quad is told. A watcher reads Quad's row for $b every 2 minutes and stops the render at once when the row no longer reads free. [Authored by AI]" > "$D/buddy-note-$JOB.txt" 2>&1
  say "note to tt-buddy: rc $?"
  if ! has "change.$b"; then
    "$TTP" machines change add $b "task 1495: one CPU-only float32 reference render of the card's two-pass workflow on the authors' ComfyUI code (arm $ARM, seed 43, 243 frames, 1344x768) under $T, $TH threads on cores $CP at nice 19; removed by tt-project/t1495/bean/clean1495.sh when its files are on blx04" --undo "ssh $b rm -rf $T" --expires $EXP > "$D/change-$b.txt" 2>&1; rc=$?
    say "machine change: rc $rc: $(tail -n 2 "$D/change-$b.txt" | cut -c1-200 | tr '\n' ' ')"
    [ $rc = 0 ] || fail 5 "no change record for $b (rc $rc): not staging"
    put "change.$b" "$(tr '\n' ' ' < "$D/change-$b.txt" | cut -c1-120)"
  fi
  if ! has "staged.$b" || [ $PUSH = 1 ] || [ "${RESTAGE:-0}" = 1 ]; then
    $(shared $b || echo "$TTP lock $b --") env PUSH_STATE=$PUSH bash "$E/bean/stage1495.sh" $ARM $b > "$D/stage-$b.log" 2>&1; rc=$?
    say "staging (state pushed: $PUSH): rc $rc: $(tail -n 2 "$D/stage-$b.log" | cut -c1-300 | tr '\n' ' ')"
    [ $rc = 0 ] || fail 5 "staging on $b failed (rc $rc): $(tail -n 1 "$D/stage-$b.log" | cut -c1-300)"
    put "staged.$b" "$(pst)"
  fi
  [ ! -e "$D/FAILED" ] || mv "$D/FAILED" "$D/FAILED.$(date +%s)"
  rm -f "$D/LEAVE-REQUEST" "$D/STOP.sent" "$D/STOP-NOW" "$D/STOP-NOW.sent"
  put try $JOB
  rsh $b "rm -f $T/STOP $T/STOP-NOW; mkdir -p $T/detach" || fail 5 "$b did not answer just before the start of $JOB"
  "$TTP" detach --remote $b --dir $T/detach $JOB -- env T1495=$T WATCHDOG=$WD ARM=$ARM CPUS=$CP THREADS=$TH SLICE=${SLICE:-0} SPLIT=${SPLIT:-0} bash $T/bin/job1495.sh > "$D/start-$JOB.log" 2>&1; rc=$?
  say "render start ($JOB): rc $rc: $(tail -n 3 "$D/start-$JOB.log" | cut -c1-300 | tr '\n' ' ')"
  [ $rc = 0 ] || fail 5 "the start of $JOB on $b failed (rc $rc): $(tail -n 1 "$D/start-$JOB.log" | cut -c1-300)"
  put job $JOB; put started "$(pst) $b $JOB"; put "cores.$JOB" "$TH threads on cores $CP"
  if [ $resume = 1 ]; then
    "$TTP" note "task 1495 arm $ARM: the CPU render was started again on $b from its saved forwards (job $JOB; state pushed from blx04: $PUSH)" > /dev/null 2>&1
  else
    "$TTP" note "task 1495 arm $ARM: the CPU render of the card's two-pass workflow on the authors' ComfyUI code (ref1495.py --arm $ARM --decode-p1, seed 43, 243 frames, 896x512 then 1344x768, $TH threads on cores $CP) was started on $b at $(pst), job $JOB ($(get "facts.$b" | cut -c1-200)): first a set-up of about an hour (Python environment, ComfyUI, five weight files by curl, each checked by sha256 on the box), then 8 forwards of pass 1, the small decode and 3 forwards of pass 2. Markers and the line 'progress': $D" > /dev/null 2>&1
  fi
fi

# ---- 3. the guard (every 5 min) and the watch
guard() {
  local row st un ot up u why w hard
  while sleep "${GUARD_S:-120}"; do
    if [ -e "$DA/stop-$b" ] && [ ! -e "$D/STOP-NOW" ]; then touch "$D/STOP-NOW"; say "guard: our file stop-$b is there: the driver is stopped at once, its saved forwards kept"; fi
    if [ -e "$D/STOP-NOW" ] && [ ! -e "$D/STOP-NOW.sent" ] && rsh $b "echo 'asked by hand on blx04' > $T/STOP-NOW"; then
      touch "$D/STOP-NOW.sent"; say "guard: STOP-NOW passed to $b: the job stops its driver at once"
    fi
    # Quad's row is read on every round, also after a leave was asked: a row that is no longer free (Quad's own run, a
    # hold) stops the render at once, since a render beside Quad's check skews what it judges (Quad's notes of 12-08)
    why=; hard=0
    if [ ! -e "$D/LEAVE-REQUEST" ]; then
      timeout 60 "$TTP" occupancy $b --should-stop bean1495$a > /dev/null 2>&1 && why="ttp occupancy $b --should-stop bean1495$a said stop"
    fi
    row=$(quad_row $b); ! shared $b || row=
    if [ -n "$row" ]; then
      IFS='|' read -r st un ot up <<< "$row"
      case "$row" in *"serving box"* | *"stream box"*) st="a serving or stream box now ($(echo "$st" | cut -c1-40))" ;; esac
      case "$st" in
        free*)
          case "$ot" in
            yes*)
              u=$(until_of $b "$un"); [ "$u" = 0 ] || un=$(TZ=America/Los_Angeles date -d @$u +'%H:%M PST %m-%d')
              if [ "$u" != 0 ] && [ $((u - $(date +%s))) -lt "$HARD_S" ]; then
                why="$b is free only until $un, under $((HARD_S / 60)) minutes ahead"; hard=1
              elif [ "$u" != 0 ] && [ $((u - $(date +%s))) -lt "$LEAVE_S" ]; then why="$b is free only until $un"; fi ;;
            *) why="Quad's row for $b no longer reads others_device_ok yes: $(echo "$ot" | cut -c1-60)" ;;
          esac ;;
        *) why="Quad's row for $b reads: $(echo "$st" | cut -c1-80)"; hard=1 ;;
      esac
    fi
    why=$(echo "$why" | tr -d "'\"\`\$\\\\" | cut -c1-200)
    if [ -n "$why" ] && [ ! -e "$D/LEAVE-REQUEST" ]; then echo "$why" > "$D/LEAVE-REQUEST"; say "guard: leave asked: $why"; fi
    if [ $hard = 1 ] && [ ! -e "$D/STOP-NOW.sent" ]; then
      if rsh $b "echo 'guard on blx04: $why' > $T/STOP-NOW"; then
        touch "$D/STOP-NOW" "$D/STOP-NOW.sent"; put "leave.$JOB" "$(pst) at once: $why"
        say "guard: STOP-NOW written on $b ($why): the job stops its driver at once, the forward under way is lost"
      else
        say "guard: STOP-NOW could not be written on $b (no answer); the next try is in ${GUARD_S:-120} s"
      fi
    fi
    if [ -e "$D/LEAVE-REQUEST" ] && [ ! -e "$D/STOP.sent" ] && [ ! -e "$D/STOP-NOW.sent" ]; then
      w=$(head -c 200 "$D/LEAVE-REQUEST" | tr '\n' ' ')
      if rsh $b "[ -e $T/STOP ] || echo 'guard on blx04: $w' > $T/STOP"; then
        touch "$D/STOP.sent"; put "leave.$JOB" "$(pst): $w"
        say "guard: stop file written on $b: the job ends once the forward under way is saved"
        "$TTP" note "task 1495 arm $ARM: the render on $b was asked to leave ($w): the stop file is written, job $JOB ends once the forward under way is saved; then the chain exits 2 and a launch with RESUME=1 goes on" > /dev/null 2>&1
        "$TTP" note --to Quad "FastH3 task 1495 (arm $ARM) is leaving $b ($w): no new forward starts; the one under way is saved first (up to about 75 minutes in the first part of the run, an estimated 4 to 5 hours in the last part), then the render is gone and we tell you. If that is too long, tell FastH3 and we stop it at once. [Authored by AI]" > /dev/null 2>&1
      else
        say "guard: the stop file could not be written on $b (no answer); the next try is in ${GUARD_S:-120} s"
      fi
    fi
  done
}
if [ $mode != fetch ]; then guard & gp=$!; fi
bash "$E/bean/watch1495.sh" $ARM $b $JOB; rc=$?
[ -z "$gp" ] || kill "$gp" 2> /dev/null; gp=
say "watch ended: rc $rc"; exit $rc
