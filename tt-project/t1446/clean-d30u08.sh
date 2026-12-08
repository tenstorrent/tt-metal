#!/bin/bash
# task 1446: remove our idle folder on yyz2-d30u08 (change entry 7905) once Quad's row for the box is free.
# Safe to run twice. Touches only the literal path /home/smarton/fasth3-ref1446 on that box, at nice 19, idle io.
# Seed 44's reference (107 frames, clip, rows) has been on blx04 since 14:06 PST 12-07 with equal sha256.
# It removes nothing unless (1) Quad's row is free and was made with the box answering ssh, and (2) a read on the
# box itself finds no tray soak (unit tray-reliability.service inactive, no reliability.sh process) and no process
# of ours in the folder. (At 20:19 PST 12-07 the row read free while the bridge to every yyz2 box was down.)
# Exit 0: removed (or already gone), entry closed, Quad told. Exit 3: not done, the reason is printed.
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t1446; A=yyz2-d30u08; P=/home/smarton/fasth3-ref1446
TSV=/home/smarton/quad/results/yyz2-803/box-status.tsv
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
cd "$R" || exit 3
[ -e "$D/clean-d30u08.done" ] && { echo "already done: $(head -c 300 "$D/clean-d30u08.done")"; exit 0; }
[ -d "$D/ref-$A-s44/frames" ] && [ "$(ls "$D/ref-$A-s44/frames" | wc -l)" -ge 107 ] || { echo "not done: seed 44's frames are not on blx04 ($D/ref-$A-s44/frames)"; exit 3; }
q=$(awk -F'\t' '$1 == "d30u08" || $1 == "yyz2-d30u08" {print $2 " | " $3 " | " $6; exit}' "$TSV" 2> /dev/null)
case "$q" in free*) ;; *) echo "not done: Quad's row for d30u08 is not free ($q)"; exit 3 ;; esac
case "$q" in *"did not answer ssh"*) echo "not done: Quad's row for d30u08 was made without the box answering ssh ($q)"; exit 3 ;; esac
out=$(timeout 240 $SSH "$A" 'P=/home/smarton/fasth3-ref1446
  soak=""
  if systemctl is-active --quiet tray-reliability.service 2> /dev/null; then soak="unit tray-reliability.service is active"; fi
  for d in /proc/[0-9]*; do
    if tr "\0" " " 2> /dev/null < "$d/cmdline" | grep -q "reliabilit[y]\.sh"; then soak="$soak pid ${d#/proc/} runs the tray soak script"; break; fi
  done
  if [ -n "$soak" ]; then echo "STATE soak ($soak)"; exit 0; fi
  ours=""; for d in /proc/[0-9]*; do [ -O "$d" ] || continue; c=$(readlink "$d/cwd" 2> /dev/null); e=$(readlink "$d/exe" 2> /dev/null)
    case "$c $e" in *"$P"*) ours="$ours ${d#/proc/}" ;; esac; done
  if [ -n "$ours" ]; then for p in $ours; do ps -o pid=,args= -p "$p" | cut -c1-120; done; echo "STATE busy"; exit 0; fi
  if [ -e "$P" ]; then nice -n 19 ionice -c 3 rm -rf /home/smarton/fasth3-ref1446; fi
  if [ -e "$P" ]; then echo "STATE left"; else echo "STATE gone"; fi; hostname; df -h /home | tail -n 1' 2>&1)
rc=$?
case "$out" in
  *"STATE gone"*) ;;
  *) echo "not done (ssh rc $rc): $(echo "$out" | tail -c 400 | tr '\n' ' ')"; exit 3 ;;
esac
now=$(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')
"$TTP" machines change close 7905 > "$D/clean-d30u08.close.log" 2>&1 || { echo "not done: the folder is gone but entry 7905 did not close: $(tail -c 200 "$D/clean-d30u08.close.log" | tr '\n' ' ')"; exit 3; }
"$TTP" note --to Quad "FastH3 task 1446 is off yyz2-d30u08: at $now, with your row for the box free and no tray soak running there, our idle folder /home/smarton/fasth3-ref1446 was removed (nice 19; nothing else touched) and change entry 7905 is closed. Nothing of ours runs or starts on that box. No answer needed. [Authored by AI]" > "$D/clean-d30u08.note.log" 2>&1
printf '%s: %s removed on %s, entry 7905 closed, Quad told (note rc %s). %s\n' "$now" "$P" "$A" "$?" "$(echo "$out" | tail -n 2 | tr '\n' ' ')" > "$D/clean-d30u08.done"
cat "$D/clean-d30u08.done"
