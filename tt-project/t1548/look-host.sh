#!/bin/bash
# t1548: read-only, fed to `bash -s` on yyz2-d30u08 or yyz2-c31u02: cores, memory, disk, load and FastH3's own
# folders and processes there (for the scoring host of step 5 and the CHECKS-OVERFLOW line).
echo "host $(hostname) at $(date -u +%H:%M:%SZ) nproc=$(nproc) load=$(cut -d' ' -f1-3 /proc/loadavg)"
free -g | sed -n '1,2p' | cut -c1-80
df -h /mnt/raid 2>/dev/null | tail -1 | cut -c1-80
echo "folders: $(ls -d /mnt/raid/smarton/fasth3-* 2>/dev/null | tr '\n' ' ')"
for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null) || continue
  case "$c" in *"/mnt/raid/smarton/fasth3-"*)
    echo "ours: ${p#/proc/} cpus=$(grep -s Cpus_allowed_list "$p/status" | cut -f2) rss_gb=$(( $(grep -s VmRSS "$p/status" | tr -dc 0-9) / 1048576 )) $(echo "$c" | cut -c1-110)";;
  esac
done
echo "top memory holders:"; ps -eo user:12,rss,pcpu,comm --sort=-rss | head -6 | awk '{printf "%s %d GB %s%% %s\n",$1,$2/1048576,$3,$4}'
