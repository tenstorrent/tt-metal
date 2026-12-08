#!/bin/bash
# task 1446: wait probe for the clean-up of our idle home folder on yyz2-d30u08 (change entry 7905).
# It changes nothing on the box; it only writes the reason of a not-yet to probe-d30u08.state on blx04.
# Exit 0 once the clean-up's own marker exists, once LATE has passed (a run then decides), or once all of these hold:
# Quad's row for d30u08 in its box-status file starts with "free" and was made with the box answering ssh, nobody
# holds the box's lock, the box answers our ssh, and no tray soak runs on it (unit tray-reliability.service inactive,
# no reliability.sh process). Quad's 12 h soak there is due to end about 04:00 PST 12-08.
# Exit 1 with one constant line otherwise. (At 20:19 PST 12-07 the row read free while the bridge to every yyz2 box
# was down and the soak still ran: a free row alone is not enough.)
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp
TSV=${T1446_TSV:-/home/smarton/quad/results/yyz2-803/box-status.tsv}  # the override is for the script's own test
D=/home/smarton/fasth3/data/t1446; A=yyz2-d30u08
LATE=${LATE:-1796846400}  # 15:00 EST 12-09 (12:00 PST); was 12-08 until run 5641
[ -e "$D/clean-d30u08.done" ] && { echo "t1446: the d30u08 clean-up is done ($D/clean-d30u08.done)"; exit 0; }
[ "$(date +%s)" -ge "$LATE" ] && { echo "t1446: 15:00 EST 12-09 has passed and the d30u08 clean-up has not run"; exit 0; }
why=""
# the bridge's forward to the box (ssh alias yyz2-d30u08 = 127.0.0.1 port 2251); down for every yyz2 box since about 20:19 PST 12-07
ss -ltn 2> /dev/null | grep -Eq '127\.0\.0\.1:2251 ' || why="the bridge's forward to the box (127.0.0.1:2251) has no listener"
q=$(awk -F'\t' '$1 == "d30u08" || $1 == "yyz2-d30u08" {print $2 " | " $6; exit}' "$TSV" 2> /dev/null)
if [ -z "$why" ]; then
  case "$q" in free*) ;; *) why="Quad's row is not free ($q)" ;; esac
  case "$q" in *"did not answer ssh"*) why="Quad's row was made without the box answering ssh" ;; esac
fi
if [ -z "$why" ]; then
  timeout 15 "$TTP" lock --probe "$A" > /dev/null 2>&1 || why="the box's lock is held or could not be read"
fi
if [ -z "$why" ]; then
  out=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 "$A" 'soak=""
    if systemctl is-active --quiet tray-reliability.service 2> /dev/null; then soak="unit active"; fi
    for d in /proc/[0-9]*; do
      if tr "\0" " " 2> /dev/null < "$d/cmdline" | grep -q "reliabilit[y]\.sh"; then soak="$soak pid ${d#/proc/}"; break; fi
    done
    if [ -n "$soak" ]; then echo "STATE soak ($soak)"; else echo "STATE clear"; fi' 2>&1)
  case "$out" in
    *"STATE clear"*) echo "t1446: yyz2-d30u08 answers, Quad's row for it is free and no tray soak runs: tt-project/t1446/final-d30u08.sh removes our folder"; exit 0 ;;
    *"STATE soak"*) why="a tray soak still runs on the box ($(echo "$out" | tail -n 1 | cut -c1-120))" ;;
    *) why="the box did not answer ssh ($(echo "$out" | tail -n 1 | cut -c1-120))" ;;
  esac
fi
printf '%s %s\n' "$(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')" "$why" > "$D/probe-d30u08.state.tmp" 2> /dev/null \
  && mv -f "$D/probe-d30u08.state.tmp" "$D/probe-d30u08.state" 2> /dev/null
echo "t1446: waiting until Quad's box-status row for yyz2-d30u08 reads free (its tray-test run holds the box) before our idle folder there is removed"
exit 1
