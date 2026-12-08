#!/bin/bash
# Task 1437 wait probe (read-only on the box, under a minute; run from /home/smarton/fasth3/tt-metal).
# usage: probe1437.sh [render|twins|final]
#   render (default): exit 0 once the reference render on yyz2-d26u02 ended (DONE, FAILED or YIELD in results.txt) or its
#     driver is gone; 1 while it runs; 255 while ssh does not answer.
#   twins: also exit 0 once the detached device-twin chain (run 5201, twins1437: arm S, then arm O) has ended.
# Prints one line naming the wait (the same line while it waits); progress goes to $S/probe.txt (not tracked).
ROOT=/home/smarton/fasth3/tt-metal; S=/home/smarton/fasth3/data/t1437/state; mkdir -p "$S" 2>/dev/null
BOX=yyz2-d26u02; W="t1437 waits on the Mystic reference render on $BOX"
# WRUN: the run whose detached watcher (job watch1437b) is live. $S/since: ISO time of the driver's last restart on the box; FAILED and YIELD
# rows older than it are history, and the stall clock starts there (the guard's row reads "YIELD:", with a colon).
WRUN=5462; SINCE=$(cat "$S/since" 2>/dev/null || echo 0)
if [ "${1:-render}" = twins ]; then
  W="$W and on the device twins (blx04 broker)"
  "$ROOT/tt-project/harness/bin/ttp" detach --check "$ROOT/tt-project/state/runs/5201/twins1437" > /dev/null 2>&1; t=$?
  if [ "$t" = 0 ] || [ "$t" = 4 ]; then echo "t1437: the device-twin chain ended (detach check $t)"; exit 0; fi
fi
if [ "${1:-render}" = final ]; then
  # final: the detached watcher of run $WRUN (watch1437.sh) looks at the box every 5 minutes and, at DONE, encodes there,
  # copies the clip and measures it. Exit 0 once it wrote FINAL or WAKE, or it is gone, or it has not seen the box for
  # 100 minutes; 1 while it runs. No ssh from this mode (the watcher's last look is in $S/results.txt and rows.txt).
  for k in FINAL WAKE; do [ -e "$S/$k" ] && { echo "t1437: the watcher wrote $k: $(head -c 200 "$S/$k")"; exit 0; }; done
  "$ROOT/tt-project/harness/bin/ttp" detach --check "$ROOT/tt-project/state/runs/$WRUN/watch1437b.rc" > /dev/null 2>&1; t=$?
  [ "$t" = 1 ] || { echo "t1437: the watcher is gone without FINAL or WAKE (detach check $t)"; exit 0; }
  seen=$(cat "$S/box.seen" 2>/dev/null || echo 0); now=$(date +%s)
  # no route (the bridge to the Beanfield boxes) is no end of the wait: the watcher keeps looking and writes WAKE after
  # 14 hours without the box. The same line each time; the stall clock below runs only while the box is seen.
  if [ -e "$S/route.down" ] || [ $((now - seen)) -ge 1500 ]; then
    echo "t1437 waits on the route to $BOX (the bridge to the Beanfield boxes is down; the watcher of run $WRUN looks every 5 minutes)"; exit 1
  fi
  # DONE on the box: the watcher encodes, copies and measures (its own limits wake: 6 failed copies, 4 failed post steps)
  if awk -v s="$SINCE" '$1 >= s && $2 == "DONE"' "$S/results.txt" 2>/dev/null | grep -q .; then
    echo "$W (watcher of run $WRUN: the render is DONE; encode, copy, rows)"; exit 1
  fi
  # stall: the newest forward row or result the watcher copied from the box is older than 125 minutes (a forward takes
  # 70, the last piece also decodes): the driver may have died without a FAILED row. Named, not read as running.
  last=$( { cat "$S/rows.txt" "$S/results.txt" 2>/dev/null; echo "$SINCE"; } | grep -o '^20[0-9-]*T[0-9:]*Z' | sort | tail -n 1)
  if [ -n "$last" ]; then
    lt=$(date -u -d "$last" +%s 2>/dev/null || echo "$now")
    [ $((now - lt)) -lt 7500 ] || { echo "t1437: no new forward or result from $BOX for $(( (now - lt) / 60 )) minutes (a forward takes 70): stalled or dead"; exit 0; }
  fi
  echo "$W (watcher of run $WRUN: encode, copy, rows)"; exit 1
fi
r=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 "$BOX" 'B=/home/smarton/fasth3-ref1437; s='"$SINCE"'; p=$(cat $B/job/driver.pid 2>/dev/null); a=gone; [ -n "$p" ] && grep -qa bf1437 /proc/$p/cmdline 2>/dev/null && a=alive; e=$(awk -v s="$s" "\$1 >= s && \$2 ~ /^(DONE|FAILED|YIELD):?\$/" $B/results.txt 2>/dev/null | wc -l); f=$(ls $B/ref/mystic-s44 2>/dev/null | grep -c -- "-fwd-[0-9]*\.json$"); echo "driver=$a ended=${e:-0} forwards=$f"' 2> /dev/null | head -c 200)
case "$r" in
  driver=*) ;;
  *) echo "$W"; exit 255 ;;
esac
echo "$(date -u +%FT%TZ) $r" >> "$S/probe.txt" 2>/dev/null
case "$r" in
  driver=gone*|*ended=[1-9]*) echo "t1437: the reference render ended or stopped ($r)"; exit 0 ;;
esac
echo "$W"; exit 1
