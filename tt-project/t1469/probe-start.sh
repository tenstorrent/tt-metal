#!/bin/bash
# task 1469: the start wait (read-only, under a minute, no model). Exit 0 once a box can be checked for a start, or
# once the late time passed (then a model run decides); 1 while not. The reason of each read goes to
# probe-start.state; the printed not-yet line is the same each time.
#   yyz2-d30u08 (the bridge's forward 127.0.0.1:2251) first, then yyz2-d26u02 (:2254, only after task 1437's FINAL).
# The coordinator's pattern 225[2-4] misses 2251, the first-choice box's port: this probe reads the two ports itself.
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t1469; TSV=/home/smarton/quad/results/yyz2-803/box-status.tsv
LATE=${LATE:-1796736600}   # 05:30 PST 12-08: obligation o569 is due 12:00 PST and the render lasts about 5.6 h
mkdir -p "$D" 2> /dev/null; S=$D/probe-start.state
until_epoch() {  # "04:05 PST 12-08" -> epoch; 0 when open, empty or not readable
  local s; s=$(echo "$1" | sed -n 's/^ *\([0-9][0-9]*:[0-9][0-9]\) P[SD]T \([0-9][0-9]\)-\([0-9][0-9]\) *$/\2-\3 \1/p')
  [ -n "$s" ] || { echo 0; return; }
  TZ=America/Los_Angeles date -d "$(TZ=America/Los_Angeles date +%Y)-$s" +%s 2> /dev/null || echo 0
}
check() {  # ALIAS PORT: prints why the box cannot be taken now; nothing when it can be checked for a start
  local a=$1 port=$2 row st un ot u out
  ss -ltn 2> /dev/null | grep -Eq "127\.0\.0\.1:$port " || { echo "no listener on 127.0.0.1:$port (the bridge's forward)"; return; }
  row=$(awk -F'\t' -v b="$a" '$1 == b || "yyz2-" $1 == b {print $2 "|" $5 "|" $6; exit}' "$TSV" 2> /dev/null | cut -c1-300)
  [ -n "$row" ] || { echo "no row in Quad's file"; return; }
  IFS='|' read -r st un ot <<< "$row"
  case "$st" in free*) ;; *) echo "Quad's row is not free ($st)"; return ;; esac
  case "$ot" in *"did not answer ssh"*) echo "Quad's row was made without the box answering ssh"; return ;; esac
  u=$(until_epoch "$un")
  [ "$u" = 0 ] || [ $((u - $(date +%s))) -ge 9000 ] || { echo "Quad's row gives the box only until $un"; return; }
  [ "$a" = yyz2-d26u02 ] && [ ! -e /home/smarton/fasth3/data/t1437/state/FINAL ] \
    && { echo "task 1437's render has not ended there (no FINAL)"; return; }
  timeout 15 "$TTP" lock --probe "$a" > /dev/null 2>&1 || { echo "the box's lock is held or could not be read"; return; }
  out=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 "$a" 'soak=""
    if systemctl is-active --quiet tray-reliability.service 2> /dev/null; then soak="unit active"; fi
    for d in /proc/[0-9]*; do
      if tr "\0" " " 2> /dev/null < "$d/cmdline" | grep -q "reliabilit[y]\.sh"; then soak="$soak pid ${d#/proc/}"; break; fi
    done
    if [ -n "$soak" ]; then echo "STATE soak ($soak)"; else echo "STATE clear"; fi' 2>&1 | grep -m 1 '^STATE' | cut -c1-120)
  case "$out" in "STATE clear") ;; "STATE soak"*) echo "Quad's tray soak still runs ($out)" ;; *) echo "the box did not answer the read-only look" ;; esac
}
now=$(date +%s); stamp=$(TZ=America/Los_Angeles date +'%F %H:%M PST')
w1=$(check yyz2-d30u08 2251); w2=
[ -z "$w1" ] || w2=$(check yyz2-d26u02 2254)
if [ -z "$w1" ]; then echo "$stamp pass: yyz2-d30u08 can be checked for a start" > "$S.tmp"; mv "$S.tmp" "$S"
  echo "task 1469 start wait is over: yyz2-d30u08 reads free (route, Quad's row, lock, no soak)"; exit 0; fi
if [ -z "$w2" ]; then echo "$stamp pass: yyz2-d26u02 can be checked for a start (yyz2-d30u08: $w1)" > "$S.tmp"; mv "$S.tmp" "$S"
  echo "task 1469 start wait is over: yyz2-d26u02 reads free (route, Quad's row, task 1437 ended, lock, no soak)"; exit 0; fi
echo "$stamp not yet: yyz2-d30u08: $w1; yyz2-d26u02: $w2" > "$S.tmp"; mv "$S.tmp" "$S"
if [ "$now" -ge "$LATE" ]; then
  echo "task 1469 start wait is over: no box by $(TZ=America/Los_Angeles date -d @$LATE +'%H:%M PST %m-%d') (see $S)"; exit 0; fi
echo "waits on the route to the Beanfield boxes and a free box for task 1469 (yyz2-d30u08, then yyz2-d26u02)"
exit 1
