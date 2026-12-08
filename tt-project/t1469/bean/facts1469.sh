# Task 1469: the facts of a box the start check reads (read-only). Run from blx04 as: ssh BOX bash -s < facts1469.sh
# Line 1: host, cpu, nproc, available memory (GB), load, uv and python3.10 present, the volume of /mnt/raid/smarton and
# of /, GB free there, and the cores weka's busy-poll processes sit on (over 20 % cpu since their start; read from
# /proc/PID/stat, no process list by pattern). Then the disks and the two volumes for the record.
weka=$(awk -v up="$(cut -d' ' -f1 /proc/uptime)" -v hz="$(getconf CLK_TCK)" '
  FNR == 1 { c = $0; sub(/^[0-9]+ \(/, "", c); sub(/\) .*$/, "", c); r = $0; sub(/^.*\) /, "", r); split(r, a, " ")
    el = up - a[20] / hz
    if (c ~ /weka/ && el > 0 && (a[12] + a[13]) / hz / el * 100 > 20) print a[37] }' /proc/[0-9]*/stat 2> /dev/null |
  sort -un | tr '\n' ',' | sed 's/,$//')
echo "host=$(hostname -s) cpu=$(lscpu | sed -n 's/^Model name: *//p' | head -n 1 | tr -s ' ' '_') nproc=$(nproc) avail=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo) load=$(cut -d' ' -f1 /proc/loadavg) uv=$(command -v uv > /dev/null && echo 1 || echo 0) py=$([ -x /usr/bin/python3.10 ] && echo 1 || echo 0) raid=$(df --output=source /mnt/raid/smarton 2> /dev/null | tail -n 1) root=$(df --output=source / | tail -n 1) free=$(df -BG --output=avail /mnt/raid/smarton 2> /dev/null | tail -n 1 | tr -dc 0-9) weka=$weka"
lsblk -dno NAME,SIZE,TYPE 2> /dev/null | head -n 12
df -h /mnt/raid/smarton / 2> /dev/null
exit 0
