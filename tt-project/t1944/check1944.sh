# Task 1944 step 1 (read-only): use check and inventory of the folder.
echo "host=$(hostname) $(TZ=America/Los_Angeles date '+%F %T %Z')"
[ -d "$F" ] && [ ! -L "$F" ] || { echo "STOP: $F is not a plain directory"; exit 3; }
usecheck; echo "use-hits=$?"
folder_facts
echo "size: $(timeout 60 du -sxh "$F" 2>/dev/null | cut -f1) ($(timeout 60 du -sxB1 "$F" 2>/dev/null | cut -f1) bytes)"
echo "== symlinks whose own target is outside (direct):"; outside_links direct | cut -c1-200
echo "== symlinks that end outside when followed to the end (full):"; outside_links full | cut -c1-200
echo "== links into it from our other folders on /mnt/raid/smarton:"
timeout 60 find /mnt/raid/smarton/fasth3-* -maxdepth 5 -xdev -type l -lname "*fasth3-t1841*" 2>/dev/null | grep -v "^$F/" | head -8
echo "== top level:"; ls -la "$F" | cut -c1-120 | head -30
echo "== df:"; df -h /mnt/raid | tail -1
echo "== end"
