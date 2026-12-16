# Task 1939 step 3b: last checks, df, remove only this folder (literal absolute path), df.
echo "host=$(hostname) $(TZ=America/Los_Angeles date '+%F %T %Z') remove step"
[ "$F" = /mnt/raid/smarton/fasth3-t1792 ] && [ -d "$F" ] && [ ! -L "$F" ] && [ "$(realpath "$F")" = "$F" ] || { echo "STOP: $F is not the plain directory expected"; exit 3; }
usecheck; h=$?; [ "$h" = 0 ] || { echo "STOP: in use ($h hits), nothing removed"; exit 4; }
a=$(find "$F" -xdev ! -user smarton -print 2>/dev/null | wc -l)
b=$(awk -v f="$F" '$5==f || index($5, f"/")==1' /proc/self/mountinfo | wc -l)
c=$(outside_links direct | wc -l); d=$(outside_links full | wc -l)
d0=$(stat -c %d "$F"); e=$(find "$F" ! -type l -exec stat -c '%d' {} + 2>/dev/null | awk -v d="$d0" '$1!=d' | wc -l)
echo "before removal: not-owned=$a mounts=$b outside-direct=$c outside-full=$d other-device=$e"
[ "$a$b$c$d$e" = 00000 ] || { echo "STOP: a check is not 0, nothing removed"; exit 5; }
echo "entries: $(find "$F" -xdev 2>/dev/null | wc -l); apparent bytes: $(find "$F" -xdev -type f -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}'); files with more than one name: $(find "$F" -xdev -type f -links +1 2>/dev/null | wc -l)"
echo "df before: $(df -B1 --output=used,avail /mnt/raid | tail -1) | $(df -h /mnt/raid | tail -1)"
nice -n 19 ionice -c3 rm -rf --one-file-system -- /mnt/raid/smarton/fasth3-t1792; rc=$?
sync -f /mnt/raid 2>/dev/null
echo "rm rc=$rc; folder now: $(ls -d /mnt/raid/smarton/fasth3-t1792 2>&1 | cut -c1-120)"
echo "df after: $(df -B1 --output=used,avail /mnt/raid | tail -1) | $(df -h /mnt/raid | tail -1)"
echo "neighbours untouched: $(ls -d /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/vae /mnt/raid/smarton/fasth3-c21u08/models/flash/fl2va_bf16 /usr/bin/python3.10 /mnt/raid/smarton/fasth3-c21u08/t1847/job.env /mnt/raid/smarton/fasth3-c21u08/t1847/tree-bd5ff4ccf50e 2>&1 | tr '\n' ' ')"
echo "== end"
