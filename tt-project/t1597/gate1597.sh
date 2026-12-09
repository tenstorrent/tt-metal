#!/bin/bash
# t1597: the gate before a FastH3 device job is sent to f201 (om-f2-gbh01), a box that goes into sulphur's LTX service
# once Quad's tray test passes (message id 4386: usable "as long as it's not actively serving"). Users come first.
#   gate1597.sh parse     broker status text on stdin -> one line, GO ... (exit 0) or BUSY ... (exit 75)
#   gate1597.sh check     blx04 side: live reads of f201's holders, broker rows and sulphur's idle check -> GO or BUSY
# Another owner's hold first (coordinator's update of 02:52 EST 12-09, Quad's note d46f1bdbf0d3f173: nothing is queued
# on f201's broker and no f201 lock is asked for until Quad's run is over). BUSY while any of these shows, each read
# live, none from a clock or a marker file:
#   - a hold of another task on f201 (`ttp machines activity f201`, any `holds f201:` line that is not this task's),
#   - a process of Quad's run on the box (traytest, run.sh --mode),
#   - a job of anyone but the serving worker in the broker's RUNNING or QUEUED rows, or the broker's own recovery hold.
# Every such line carries "Quad's" or "another task holds", the words chain1597.sh waits on with no lock asked for.
# Then the serving side: GO when the broker shows nothing, or only the serving worker (preemptable, past its limit)
# while sulphur's own idle check on the box exits 0 (no stream hold, no user job running or pending) and sulphur has
# been told before the first job (the note id in data/t1597/chain/route-asked, sent by the chain on a "no route"
# line; or `route=broker` in tt-project/t1597/ROUTE). The proof clip does not wait for sulphur's answer (update of
# 02:45 EST). Where the idle check is missing beside a serving worker, only `route=broker` opens the gate.
# Anything unreadable is BUSY. Read-only: it sends no job and writes nothing on the box. The parse function is
# t1598's (gate1598.sh).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
IDLE=/home/sulphur/ltx-server/deploy/host/ltx-idle-check
MODE=${1:?parse or check}

parse() {  # stdin: `tt-device-mcp status` text. Anything it cannot read is BUSY.
  sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | awk '
    function oi() { return ($2 ~ /^[A-Za-z0-9_.-]+$/) ? 2 : 3 }
    function hold(why) { if (why_busy == "") why_busy = why }
    function secs(s,   t) {   # 42s, 56m42s, 1h4m, 2d3h
      if (s == "" || s !~ /^([0-9]+d)?([0-9]+h)?([0-9]+m)?([0-9]+s)?$/) return -1
      t = 0
      if (match(s, /[0-9]+d/)) t += substr(s, RSTART, RLENGTH - 1) * 86400
      if (match(s, /[0-9]+h/)) t += substr(s, RSTART, RLENGTH - 1) * 3600
      if (match(s, /[0-9]+m/)) t += substr(s, RSTART, RLENGTH - 1) * 60
      if (match(s, /[0-9]+s/)) t += substr(s, RSTART, RLENGTH - 1)
      return t
    }
    /^RUNNING[ \t]*$/ { sec = "R"; seen_r = 1; next }
    /^QUEUED[ \t]*$/ { sec = "Q"; seen_q = 1; next }
    /^RECENT/ { sec = "X"; seen_x = 1; next }
    sec == "X" { next }
    /^[ \t]*$/ { next }
    $1 == "ID" || $1 == "(none)" { next }
    sec == "" { hold("status unreadable: a line before RUNNING"); next }
    /^[^ \t]/ || $1 !~ /^[0-9]+$/ { hold("status unreadable: " substr($0, 1, 60)); next }
    sec == "Q" { hold("job " $1 " of " $(oi()) " waits"); next }
    sec == "R" {
      o = oi()
      if ($o == "ltx-host" && match($0, /\[PREEMPTABLE [0-9]+min\]/)) {
        lim = substr($0, RSTART + 13, RLENGTH - 17) * 60; run = secs($(o + 1))
        if (run < 0) { hold("status unreadable: the runtime of job " $1); next }
        if (run < lim + 60) { hold("the serving worker (job " $1 ") is inside its own time limit, " $(o + 1) " of " lim / 60 " min: a job sent now would wait and take the box later"); next }
        workers = workers " " $1; next
      }
      hold("job " $1 " of " $o " runs"); next
    }
    END {
      if (!seen_r || !seen_q || !seen_x) hold("status unreadable: a section is missing")
      if (why_busy != "") { print "BUSY " why_busy; exit 75 }
      if (workers != "") print "GO only the serving worker runs (ltx-host, preemptable, past its limit, job" workers "), nothing queued"
      else print "GO nothing runs, nothing queued"
    }'
}

case $MODE in
parse) parse; exit $? ;;
check)
  D=/home/smarton/fasth3/data/t1597
  act=$($P/harness/bin/ttp machines activity $BOX 2> /dev/null) || { echo "BUSY the holders of $BOX could not be read (ttp machines activity)"; exit 75; }
  h=$(printf '%s\n' "$act" | grep -aE "^ *holds $BOX:" | grep -av "task #${TTP_TASK_ID:-1597} " | head -n 1 | sed 's/^ *//' | cut -c1-110)
  [ -z "$h" ] || { echo "BUSY another task holds the box: $h"; exit 75; }
  st=$($SSH $BOX "tt-device-mcp status 2>&1; if [ -x $IDLE ]; then timeout 20 $IDLE > /dev/null 2>&1; echo IDLE_RC \$?; else echo IDLE_RC none; fi; echo QUAD_RUN \$(ps -eo args | grep -cE '[t]raytest|[r]un\.sh --mode')" 2> /dev/null) || { echo "BUSY no status read from $BOX (ssh)"; exit 75; }
  q=$(printf '%s\n' "$st" | grep -a '^QUAD_RUN ' | tail -n 1 | cut -d' ' -f2)
  [ "${q:-x}" = 0 ] || { echo "BUSY Quad's run shows on the box (${q:-unread} processes)"; exit 75; }
  # the broker's own recovery hold: the newest hold row of RECENT still reads started
  rh=$(printf '%s\n' "$st" | sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | awk '/^RECENT/ { x = 1; next } x && $5 == "hold" { print $8 " " $3; exit }')
  case $rh in started*) echo "BUSY another task holds the box: the broker's own recovery hold is on (row ${rh#* })"; exit 75 ;; esac
  g=$(printf '%s\n' "$st" | parse)
  idle=$(printf '%s\n' "$st" | grep -a '^IDLE_RC ' | tail -n 1 | cut -d' ' -f2)
  case $g in
    "GO nothing runs, nothing queued") ;;
    "GO only the serving worker"*)
      if ! grep -qx 'route=broker' $P/t1597/ROUTE 2> /dev/null; then
        [ "${idle:-missing}" = 0 ] || { echo "BUSY the serving worker holds the box, sulphur's idle check is not there to read (rc ${idle:-missing}) and sulphur has given no route for a job beside it (tt-project/t1597/ROUTE)"; exit 75; }
        grep -qaE '[0-9a-f]{16}' $D/chain/route-asked 2> /dev/null || { echo "BUSY the serving worker holds the box and is idle, and sulphur has not been told yet: no route note is on file (data/t1597/chain/route-asked)"; exit 75; }
      fi ;;
    "BUSY job "*) echo "BUSY another task holds the box (Quad's run or another owner's job in the broker's rows): ${g#BUSY }"; exit 75 ;;
    "BUSY status unreadable"*|"") echo "BUSY no status read from $BOX: ${g:-nothing parsed}"; exit 75 ;;
    *) echo "$g"; exit 75 ;;
  esac
  case ${idle:-missing} in
    0|none) echo "$g; idle check: ${idle}"; exit 0 ;;
    *) echo "BUSY sulphur's idle check on the box says in use or unreadable (rc ${idle:-missing})"; exit 75 ;;
  esac ;;
*) echo "parse or check"; exit 2 ;;
esac
