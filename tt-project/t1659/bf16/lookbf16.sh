#!/bin/bash
# lookbf16.sh: one read-only look at a CPU host, run as `ssh HOST bash -s < lookbf16.sh`. It touches no process.
# otherref: FastH3 reference renders that are not task 1659's: a ref1NNN.py process, or any process whose command line
# or working folder is under another task's /mnt/raid/smarton/fasth3-tNNNN or fasth3-refNNNN (its set-up, its guard, its
# staging), so a host another FastH3 chain has just taken does not read free. Scoring (fasth3-score) is not one. big: processes over 6 GB that are neither
# FastH3's (command line or working folder under /mnt/raid/smarton/fasth3-*, /home/smarton/fasth3-ref*) nor weka's.
r=0; [ -d /mnt/raid/smarton ] && [ -w /mnt/raid/smarton ] && mountpoint -q /mnt/raid && r=1
mem=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
disk=$(df -BG --output=avail /mnt/raid 2> /dev/null | tail -n 1 | tr -dc 0-9)
ref=0; big=
for d in /proc/[0-9]*; do
  c=$( { tr "\\0" " " < $d/cmdline; } 2> /dev/null) || continue
  [ -n "$c" ] || continue
  case $c in *cpubf16*) continue ;; esac  # the bf16 job itself; task 1659's HyperFlow job (cpu1659) counts as another render
  w=$(readlink $d/cwd 2> /dev/null)
  if [[ $c =~ ref1[0-9]{3}\.py ]] || [[ $c == "bash "*cpu1659/bin/job1659.sh* ]] || [[ "$c $w" =~ /mnt/raid/smarton/fasth3-(t|ref)[0-9]+ ]]; then ref=$((ref + 1)); fi
  rss=$(awk '/^VmRSS:/ {print $2}' $d/status 2> /dev/null)
  [ "${rss:-0}" -gt 6000000 ] || continue
  case "$c $w" in */mnt/raid/smarton/fasth3-*|*/home/smarton/fasth3-ref*) continue ;; esac
  n=$(cat $d/comm 2> /dev/null); case $n in weka*) continue ;; esac
  big="$big${d#/proc/}:$n "
done
# soak: Quad's soak unit is active. chip: processes outside FastH3's folders that hold a chip file. load: the 1-minute
# load (read before the render starts).
soak=0; [ "$(systemctl is-active tray-reliability 2> /dev/null)" = active ] && soak=1
chip=0
for p in $(find /proc/[0-9]*/fd -maxdepth 1 -lname '/dev/tenstorrent*' 2> /dev/null | cut -d/ -f3 | sort -u); do
  case "$(tr "\\0" " " < /proc/$p/cmdline 2> /dev/null) $(readlink /proc/$p/cwd 2> /dev/null)" in */mnt/raid/smarton/fasth3-*) ;; *) chip=$((chip + 1)) ;; esac
done
load=$(awk '{print int($1)}' /proc/loadavg)
echo "host=$(hostname -s) raid=$r mem=${mem:-0} disk=${disk:-0} otherref=$ref cpus=$(nproc --all) soak=$soak chip=$chip load=$load big=[$big]"
