# Task 1939 steps 1 and 3a: last use check, then unlink the 9 symlinks that point outside (the link names only), then verify.
# Fed through stdin after lib1939.sh. Every rm names a literal absolute path.
echo "host=$(hostname) $(TZ=America/Los_Angeles date '+%F %T %Z') unlink step"
[ "$F" = /mnt/raid/smarton/fasth3-t1792 ] && [ -d "$F" ] && [ ! -L "$F" ] && [ "$(realpath "$F")" = "$F" ] || { echo "STOP: $F is not the plain directory expected"; exit 3; }
usecheck; h=$?; [ "$h" = 0 ] || { echo "STOP: in use ($h hits), nothing removed"; exit 4; }
echo "keep files naming it: $(grep -l -e 't179[2]' /mnt/raid/smarton/*/KEEP.txt 2>/dev/null | wc -l)"
[ "$(grep -l -e 't179[2]' /mnt/raid/smarton/*/KEEP.txt 2>/dev/null | wc -l)" = 0 ] || { echo "STOP: a keep list names it"; exit 4; }
echo "written in the last 24 h (mtime or ctime): $(find "$F" -xdev \( -mmin -1440 -o -cmin -1440 \) 2>/dev/null | wc -l)"
find "$F" -xdev \( -mmin -1440 -o -cmin -1440 \) -printf '  recent %TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | head -8
if command -v docker >/dev/null 2>&1; then d=$(timeout 15 docker ps --no-trunc --format '{{.Names}} {{.Mounts}}' 2>&1); case "$d" in *"permission denied"*|*"Cannot connect"*) echo "containers: list not readable by this account";; *) echo "containers that mount it: $(echo "$d" | grep -c -e "$FX")";; esac; else echo "containers: no docker here"; fi
echo "broker (read-only): $(timeout 30 tt-device-mcp status 2>&1 | head -12 | cut -c1-200 | tr '\n' '|')"
WANT="model/audio_scheduler
model/audio_vae
model/model_index.json
model/processor
model/scheduler
model/tokenizer
model/vae
venv/bin/python
weights"
HAVE=$(outside_links direct | cut -f1 | LC_ALL=C sort)
[ "$HAVE" = "$(echo "$WANT" | LC_ALL=C sort)" ] || { echo "STOP: the outside links are not the 9 expected; nothing removed. Found:"; outside_links direct; exit 5; }
outside_links direct | sed 's/^/  outside link: /'
for p in /mnt/raid/smarton/fasth3-t1792/model/audio_scheduler /mnt/raid/smarton/fasth3-t1792/model/audio_vae /mnt/raid/smarton/fasth3-t1792/model/model_index.json /mnt/raid/smarton/fasth3-t1792/model/processor /mnt/raid/smarton/fasth3-t1792/model/scheduler /mnt/raid/smarton/fasth3-t1792/model/tokenizer /mnt/raid/smarton/fasth3-t1792/model/vae /mnt/raid/smarton/fasth3-t1792/venv/bin/python /mnt/raid/smarton/fasth3-t1792/weights; do
  [ -L "$p" ] || { echo "STOP: $p is not a symlink"; exit 6; }
done
n=0
rm -- /mnt/raid/smarton/fasth3-t1792/model/audio_scheduler && n=$((n+1)) || { echo "STOP: rm failed after $n"; exit 7; }
rm -- /mnt/raid/smarton/fasth3-t1792/model/audio_vae && n=$((n+1)) || { echo "STOP: rm failed after $n"; exit 7; }
rm -- /mnt/raid/smarton/fasth3-t1792/model/model_index.json && n=$((n+1)) || { echo "STOP: rm failed after $n"; exit 7; }
rm -- /mnt/raid/smarton/fasth3-t1792/model/processor && n=$((n+1)) || { echo "STOP: rm failed after $n"; exit 7; }
rm -- /mnt/raid/smarton/fasth3-t1792/model/scheduler && n=$((n+1)) || { echo "STOP: rm failed after $n"; exit 7; }
rm -- /mnt/raid/smarton/fasth3-t1792/model/tokenizer && n=$((n+1)) || { echo "STOP: rm failed after $n"; exit 7; }
rm -- /mnt/raid/smarton/fasth3-t1792/model/vae && n=$((n+1)) || { echo "STOP: rm failed after $n"; exit 7; }
rm -- /mnt/raid/smarton/fasth3-t1792/venv/bin/python && n=$((n+1)) || { echo "STOP: rm failed after $n"; exit 7; }
rm -- /mnt/raid/smarton/fasth3-t1792/weights && n=$((n+1)) || { echo "STOP: rm failed after $n"; exit 7; }
echo "unlinked=$n"
echo "== re-check"
folder_facts
echo "symlinks whose own target is outside (direct): $(outside_links direct | wc -l)"
echo "symlinks that end outside when followed (full): $(outside_links full | wc -l)"
outside_links direct | head -5; outside_links full | head -5
echo "targets untouched: $(ls -d /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/vae /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/model_index.json /mnt/raid/smarton/fasth3-c21u08/models/flash/fl2va_bf16 /usr/bin/python3.10 2>&1 | tr '\n' ' ')"
echo "== end"
