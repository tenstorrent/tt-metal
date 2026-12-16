# Task 1944 steps 2 and 3: unlink the 13 symlinks that point outside (the link names only), then verify.
echo "host=$(hostname) $(TZ=America/Los_Angeles date '+%F %T %Z') step 2+3"
[ "$F" = /mnt/raid/smarton/fasth3-t1841 ] && [ -d "$F" ] && [ ! -L "$F" ] && [ "$(realpath "$F")" = "$F" ] || { echo "STOP: $F is not the plain directory expected"; exit 3; }
usecheck; h=$?; [ "$h" = 0 ] || { echo "STOP: in use ($h hits), nothing removed"; exit 4; }
echo "written in the last 24 h (mtime or ctime): $(find "$F" -xdev \( -mmin -1440 -o -cmin -1440 \) 2>/dev/null | wc -l)"
if command -v docker >/dev/null 2>&1; then d=$(timeout 15 docker ps --no-trunc --format '{{.Names}} {{.Mounts}}' 2>&1); case "$d" in *"permission denied"*|*"Cannot connect"*) echo "containers: list not readable by this account";; *) echo "containers that mount it: $(echo "$d" | grep -c -e "$FX")";; esac; else echo "containers: no docker here"; fi
WANT="model/audio_scheduler
model/audio_vae
model/model_index.json
model/processor
model/scheduler
model/tokenizer
model/vae
snd/work/ecapa-run/classifier.ckpt
snd/work/ecapa-run/embedding_model.ckpt
snd/work/ecapa-run/hyperparams.yaml
snd/work/ecapa-run/label_encoder.ckpt
snd/work/ecapa-run/mean_var_norm_emb.ckpt
venv/bin/python"
HAVE=$(outside_links direct | cut -f1 | LC_ALL=C sort)
[ "$HAVE" = "$(echo "$WANT" | LC_ALL=C sort)" ] || { echo "STOP: the outside links are not the 13 expected; nothing removed. Found:"; echo "$HAVE"; exit 5; }
n=0
while IFS= read -r rel; do
  p="$F/$rel"
  [ -L "$p" ] || { echo "STOP: $rel is not a symlink (after $n unlinked)"; exit 6; }
  t=$(readlink -- "$p")
  rm -- "$p" && { n=$((n+1)); echo "unlinked $rel (was -> $(echo "$t" | cut -c1-110))"; } || { echo "STOP: rm failed on $rel"; exit 7; }
done <<EOL
$WANT
EOL
echo "unlinked=$n"
echo "== step 3"
folder_facts
echo "symlinks whose own target is outside (direct): $(outside_links direct | wc -l)"
echo "symlinks that end outside when followed (full): $(outside_links full | wc -l)"
outside_links direct | head -5; outside_links full | head -5
echo "targets untouched: $(ls -d /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/vae /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/model_index.json /usr/bin/python3.10 2>&1 | tr '\n' ' ')"
echo "== end"
