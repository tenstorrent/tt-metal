#!/bin/bash
# Task 1495, by hand on blx04 at the end of arm W (run 6645): removes our folder on yyz2-d26u08, the undo of machine
# change 8478. clean1495.sh refuses this box (its list is from before the coordinator moved the render there).
# Touches only the literal path /home/smarton/fasth3-d26u08/cpu1495, at nice 19, idle I/O. Removes nothing while a
# tray soak runs on the box or a process of ours has the folder as cwd, exe or argument. Safe to run twice.
# Prints one STATE line: gone | busy | soak | left. Exit 0 only on gone; 255 when ssh did not get through.
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
out=$(timeout 280 $SSH yyz2-d26u08 bash -s 2>&1 << 'EOF'
P=/home/smarton/fasth3-d26u08/cpu1495
soak=""
if systemctl is-active --quiet tray-reliability.service 2> /dev/null; then soak="unit tray-reliability.service is active"; fi
for d in /proc/[0-9]*; do
  if tr "\0" " " 2> /dev/null < "$d/cmdline" | grep -q "reliabilit[y]\.sh"; then soak="$soak pid ${d#/proc/} runs reliability.sh"; break; fi
done
if [ -n "$soak" ]; then echo "STATE soak ($soak)"; exit 0; fi
ours=""
for d in /proc/[0-9]*; do
  [ -O "$d" ] || continue
  c=$(readlink "$d/cwd" 2> /dev/null); e=$(readlink "$d/exe" 2> /dev/null); a=$(tr "\0" " " 2> /dev/null < "$d/cmdline")
  case "$c $e $a" in *"$P"*) ours="$ours ${d#/proc/}" ;; esac
done
if [ -n "$ours" ]; then for p in $ours; do ps -o pid=,args= -p "$p" | cut -c1-120; done; echo "STATE busy"; exit 0; fi
if [ -e "$P" ]; then nohup nice -n 19 ionice -c 3 rm -rf /home/smarton/fasth3-d26u08/cpu1495 > /dev/null 2>&1; fi
if [ -e "$P" ]; then echo "STATE left"; else echo "STATE gone"; fi
hostname -s; date -u +%FT%TZ; ls /home/smarton/fasth3-d26u08 | tr '\n' ' '; echo; df -h /home/smarton/fasth3-d26u08 | tail -n 1
EOF
); rc=$?
echo "$out" | tail -n 8 | cut -c1-300
case "$out" in *"STATE gone"*) exit 0 ;; *"STATE "*) exit 3 ;; esac
echo "ssh rc $rc: no STATE line"; exit 255
