# Task 1495: a read-only look at a Beanfield box (after task 1469's busy1469.sh). Always exits 0.
#   ssh BOX bash -s -- look  < busy1495.sh   from blx04 before a start: what is on the box that is not this start
#   ssh BOX bash -s -- facts < busy1495.sh   from blx04 before a start: one line of facts, then lsblk and df
#   bash busy1495.sh run                     on the box, by the job's watchdog: our own folder's processes are left out
# Lines of look and run that keep us off the box (up to 6):
#   quad soak: ...            (Quad's tray soak: unit tray-reliability.service or reliability.sh)
#   other FastH3 render: ...  (a render of ours runs here: a ref1NNN.py process, a process of a fasth3-tNNNN or
#                              fasth3-refNNNN folder, or a live pid in such a folder under /mnt/raid/smarton; in mode
#                              look that includes task 1495's own folder: one render a host)
#   tray test sign: ...       (tt-smi, pytest, burnin, stress-ng)
#   process not ours: ...     (over 4 GB of memory, or over 100 % cpu and not an archive or copy tool)
# Lines that only inform (prefix "info:"): our scoring (fasth3-score), the broker's validator, a checks run of ours
# (a process of /mnt/raid/smarton/fasth3-checks or with a ttp-check.* folder as cwd: push checks spilled to the box).
#   ssh BOX bash -s -- cores 6-31 < busy1495.sh   one line: how busy those CPUs are over 3 s
T=${T1495:-/mnt/raid/smarton/fasth3-t1495}; MODE=${1:-look}
if [ "$MODE" = facts ]; then
  # memory, tools, the disk under /mnt/raid/smarton against the root disk, the cores weka polls on
  disks() { lsblk -nslo NAME,TYPE "$1" 2> /dev/null | awk '$2 == "disk" {print $1}' | sort -u | tr '\n' ',' | sed 's/,$//'; }
  raid=$(df --output=source /mnt/raid/smarton 2> /dev/null | tail -n 1); root=$(df --output=source / | tail -n 1)
  echo "host=$(hostname -s) cpu=$(lscpu | sed -n 's/^Model name: *//p' | head -n 1 | tr -s ' ' '_') nproc=$(nproc)" \
    "avail=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo) load=$(cut -d' ' -f1 /proc/loadavg)" \
    "uv=$(command -v uv > /dev/null && echo 1 || echo 0) py=$([ -x /usr/bin/python3.10 ] && echo 1 || echo 0)" \
    "venv=$(/usr/bin/python3.10 -I -c 'import ensurepip, venv' > /dev/null 2>&1 && echo 1 || echo 0)" \
    "raid=$raid raidmnt=$(df --output=target /mnt/raid/smarton 2> /dev/null | tail -n 1) root=$root" \
    "raiddisks=$(disks "$raid") rootdisks=$(disks "$root")" \
    "free=$(df -BG --output=avail /mnt/raid/smarton 2> /dev/null | tail -n 1 | tr -dc 0-9)" \
    "rootfree=$(df -BG --output=avail / | tail -n 1 | tr -dc 0-9)" \
    "weka=$(ps -eo psr,pcpu,comm | awk '$3 ~ /weka/ && $2 > 20 {print $1}' | sort -un | tr '\n' ',' | sed 's/,$//')"
  echo "--- lsblk"; lsblk -o NAME,SIZE,TYPE,MOUNTPOINT 2> /dev/null | head -n 40
  echo "--- df"; df -h /mnt/raid/smarton / 2> /dev/null
  exit 0
fi
if [ "$MODE" = cores ]; then
  # use of each CPU of the list (e.g. 6-31) over 3 s, from /proc/stat: n, the average and highest in percent, CPUs over 50 %
  snap() { awk '/^cpu[0-9]/ {t = 0; for (i = 2; i <= 9; i++) t += $i; print substr($1, 4), t, $5 + $6}' /proc/stat; }
  s1=$(snap); sleep 3; s2=$(snap)
  { echo "$s1"; echo ---; echo "$s2"; } | awk -v list="${2:-4-31}" '
    BEGIN { n = split(list, part, ","); for (i = 1; i <= n; i++) { m = split(part[i], r, "-"); for (c = r[1] + 0; c <= (m > 1 ? r[2] : r[1]) + 0; c++) want[c] = 1 } }
    $1 == "---" { two = 1; next }
    !two { t0[$1] = $2; i0[$1] = $3; next }
    ($1 in want) { dt = $2 - t0[$1]; u = (dt > 0 ? 100 * (dt - ($3 - i0[$1])) / dt : 0); sum += u; k++; if (u > mx) mx = u; if (u > 50) hot = hot (hot == "" ? "" : ",") $1 }
    END { printf "cores=%s n=%d avg=%d max=%d hot=%s load=", list, k, (k ? sum / k : 0), mx, hot }'
  cut -d' ' -f1 /proc/loadavg
  exit 0
fi
systemctl is-active --quiet tray-reliability.service 2> /dev/null && echo "quad soak: unit tray-reliability.service is active"
for f in /mnt/raid/smarton/fasth3-t[0-9]*/pid /mnt/raid/smarton/fasth3-t[0-9]*/*/pid /mnt/raid/smarton/fasth3-ref[0-9]*/pid /mnt/raid/smarton/fasth3-ref[0-9]*/*/pid; do
  [ -f "$f" ] || continue
  case "$MODE:$f" in run:$T/*) continue ;; esac
  p=$(head -n 1 "$f" 2> /dev/null | tr -dc 0-9)
  [ -n "$p" ] && [ -O "/proc/$p" ] && grep -q -e fasth3 -e 'ref1[0-9][0-9][0-9]' "/proc/$p/cmdline" && echo "other FastH3 render: pid $p of $f is alive"
done 2> /dev/null | head -n 2
ps -eo pid,pcpu,rss,user,args --sort=-rss | awk -v own="$T" -v mode="$MODE" '
  NR > 1 && (mode != "run" || index($0, own) == 0) && $5 !~ /weka/ && $5 !~ /^(awk|ps)$/ {
    name = $5; sub(/.*\//, "", name); kind = ""
    if ($0 ~ /reliability\.sh/) kind = "quad soak"
    else if ($0 ~ /\/mnt\/raid\/smarton\/fasth3-score/) { if (!sc++) kind = "info: our scoring"; else next }
    else if ($0 ~ /run_cluster_validation/) { if (!va++) kind = "info: broker validator"; else next }
    else if ($0 ~ /ref1[0-9][0-9][0-9]\.py/ || $0 ~ /\/fasth3-(t|ref)[0-9]+/) kind = "other FastH3 render"
    else if ($0 ~ /tt-smi|pytest|burnin|stress-ng/) kind = "tray test sign"
    else if ($3 > 4194304) kind = "process not ours"
    else if ($2 > 100 && name !~ /^(gzip|pigz|tar|xz|zstd|bzip2|zip|rsync|scp|sftp-server|sshd|cp|dd|find|du|sha256sum|md5sum|journalctl|logrotate)$/) kind = "process not ours"
    if (kind == "") next
    printf "%s: pid %s, %s %% cpu, %d GB, user %s, %s\n", kind, $1, $2, $3 / 1048576, $4, substr($5 " " $6 " " $7, 1, 80)
    if (++n >= 5) exit
  }' | while IFS= read -r line; do
  # our own push checks and tt-project's spilled checks (their folder or a ttp-check.* folder as cwd) only inform
  case "$line" in "tray test sign: pid "* | "process not ours: pid "*)
    p=${line#*: pid }; p=${p%%,*}; c=$(readlink "/proc/$p/cwd" 2> /dev/null); a=$(tr '\0' ' ' < "/proc/$p/cmdline" 2> /dev/null)
    case "$c/ $a" in /mnt/raid/smarton/fasth3-checks/* | *" /mnt/raid/smarton/fasth3-checks/"* | */ttp-check.*)
      [ -n "${ck:-}" ] || echo "info: a checks run of ours: ${line#*: }"; ck=1; continue ;;
    esac ;;
  esac
  echo "$line"
done
exit 0
