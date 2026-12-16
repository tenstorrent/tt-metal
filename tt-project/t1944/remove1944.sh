# Task 1944 step 4: last checks, df, remove only this folder, df.
echo "host=$(hostname) $(TZ=America/Los_Angeles date '+%F %T %Z') step 4"
[ "$F" = /mnt/raid/smarton/fasth3-t1841 ] && [ -d "$F" ] && [ ! -L "$F" ] && [ "$(realpath "$F")" = "$F" ] || { echo "STOP: $F is not the plain directory expected"; exit 3; }
usecheck; h=$?; [ "$h" = 0 ] || { echo "STOP: in use ($h hits), nothing removed"; exit 4; }
a=$(find "$F" -xdev ! -user smarton -print 2>/dev/null | wc -l)
b=$(awk -v f="$F" '$5==f || index($5, f"/")==1' /proc/self/mountinfo | wc -l)
c=$(outside_links direct | wc -l); d=$(outside_links full | wc -l)
d0=$(stat -c %d "$F"); e=$(find "$F" ! -type l -exec stat -c '%d' {} + 2>/dev/null | awk -v d="$d0" '$1!=d' | wc -l)
echo "before removal: not-owned=$a mounts=$b outside-direct=$c outside-full=$d other-device=$e"
[ "$a$b$c$d$e" = 00000 ] || { echo "STOP: a check is not 0, nothing removed"; exit 5; }
sz=$(timeout 60 du -sxB1 "$F" 2>/dev/null | cut -f1)
echo "size before: $sz bytes"
echo "df before: $(df -B1 --output=used,avail /mnt/raid | tail -1) | $(df -h /mnt/raid | tail -1)"
rm -rf --one-file-system -- "$F"; rc=$?
sync -f /mnt/raid 2>/dev/null
echo "rm rc=$rc; folder now: $(ls -d "$F" 2>&1 | cut -c1-120)"
echo "df after: $(df -B1 --output=used,avail /mnt/raid | tail -1) | $(df -h /mnt/raid | tail -1)"
echo "neighbours untouched: $(ls -d /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/vae /usr/bin/python3.10 2>&1 | tr '\n' ' ')"
echo "== end"
