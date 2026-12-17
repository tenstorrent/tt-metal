#!/bin/bash
# task 2031, read-only look on yyz2-c21u08 (piped to `ssh yyz2-c21u08 bash -s`, one login).
# Prints: df in MiB, the mount's atime option, the raw text-encoder folder file by file (size, atime, mtime),
# the shards that hold the vision tower, who has files open under the lane, the lane's running jobs,
# the newest job logs with their text-encoder lines, and the sizes of FastH3's folders outside the lane.
main() {
  local L=/mnt/raid/smarton/fasth3-c21u08 TE now
  TE=$L/models/minimax-h3/text_encoder
  now=$(date +%s)
  echo "DF avail_mib=$(df -BM --output=avail /mnt/raid | tail -1 | tr -dc 0-9) epoch=$now $(date '+%F %T %Z')"
  echo "MNT $(findmnt -rn -o SOURCE,FSTYPE,OPTIONS -T /mnt/raid | cut -c1-200)"
  echo "== text_encoder files: bytes atime_age_min mtime name"
  find "$TE" -xdev -maxdepth 2 -printf '%y %s %A@ %T@ %P\n' 2> /dev/null | sort -k5 |
    awk -v now="$now" '{printf "TE %s %d a=%dmin m=%s %s\n", $1, $2, (now-$3)/60, strftime("%F", $4), $5}'
  echo "TE_LINKS $(find "$TE" -xdev -type l | wc -l) TE_MIB $(find "$TE" -xdev -type f -printf '%b\n' | awk '{s+=$1} END {printf "%d", s*512/1048576}')"
  echo "== shards by tower (model.safetensors.index.json)"
  python3 -I - "$TE/model.safetensors.index.json" <<'PY'
import json, sys, collections
m = json.load(open(sys.argv[1]))["weight_map"]
vis, other = collections.Counter(), collections.Counter()
for k, f in m.items():
    (vis if ".visual." in k or k.startswith("visual.") else other)[f] += 1
for f in sorted(set(vis) | set(other)):
    print(f"SHARD {f} visual={vis[f]} other={other[f]}")
PY
  echo "== sibling folders of the raw weights"
  ls -la "$L/models/minimax-h3" | cut -c1-160 | sed 's/^/MP /'
  echo "== open files under the lane's raw weights and caches (lsof, every visible process)"
  timeout 120 lsof -Fpcn 2> /dev/null | awk '/^p/ {p=$0} /^c/ {c=$0} /^n\/mnt\/raid\/smarton\// {print p, c, substr($0,2)}' > /tmp/look2031.$$.open
  echo "OPEN total=$(wc -l < /tmp/look2031.$$.open) text_encoder_raw=$(grep -c "$TE" /tmp/look2031.$$.open)"
  grep -e "$L/models/" -e "$L/cache/dit" /tmp/look2031.$$.open | awk '{print $3}' | cut -d/ -f1-8 | sort | uniq -c | sort -rn | head -12 | sed 's/^/OPENDIR /'
  rm -f /tmp/look2031.$$.open
  echo "== processes that name the lane (args only)"
  ps -eo pid=,etimes=,user=,args= | grep -F "$L" | grep -v -e 'grep -F' | cut -c1-230 | head -12 | sed 's/^/PS /'
  echo "== device caches: MiB, newest atime and mtime age"
  for d in "$L"/cache/dit/*/* "$L"/cache/dit/*; do
    [ -d "$d" ] || continue
    case "$d" in "$L"/cache/dit/*/*/*) continue;; esac
    nice -n 19 find "$d" -xdev -type f -printf '%b %A@ %T@\n' 2> /dev/null |
      awk -v now="$now" -v d="${d#"$L"/}" '{s+=$1; if ($2>a) a=$2; if ($3>m) m=$3} END {if (NR) printf "CACHE %s mib=%d files=%d a=%dmin m=%dmin\n", d, s*512/1048576, NR, (now-a)/60, (now-m)/60}'
  done 2> /dev/null | sort -t= -k2 -rn | head -30
  echo "== newest job logs under the lane (age min, bytes, path)"
  find "$L" -xdev -maxdepth 4 -type f -name '*.log' -mmin -1440 -size +2k -printf '%T@ %s %p\n' 2> /dev/null | sort -rn | head -400 > /tmp/look2031.$$.logs
  echo "LOGS last24h=$(wc -l < /tmp/look2031.$$.logs)"
  # per log: does it show a text-encode on the device, a cache load of the text encoder, a raw shard read, a host encode
  n=0
  while read -r t s p; do
    te=$(grep -c -i -e 'text_encoder' -e 'text encoder' "$p" 2> /dev/null)
    [ "$te" -gt 0 ] || continue
    raw=$(grep -c -i -e 'tensors from' -e 'safetensors' -e 'shard' "$p")
    hostenc=$(grep -c -i -e 'on the HOST' -e 'from_pretrained' "$p")
    miss=$(grep -c -i -e 'cache miss' -e 'saving cache' -e 'writing cache' -e 'no cache' "$p")
    hit=$(grep -c -i -e 'loading cache' -e 'cache hit' -e 'loaded cache' "$p")
    pc=$(grep -c -i -e 'prompt cache' -e 'embeds cache' -e 'cached prompt' -e 'encode_prompt' -e 'prompt_embeds' "$p")
    echo "LOG age=$(( (now - ${t%.*}) / 60 ))min kib=$((s/1024)) te=$te raw=$raw host=$hostenc miss=$miss hit=$hit prompt=$pc ${p#"$L"/}"
    n=$((n+1)); [ "$n" -ge 14 ] && break
  done < /tmp/look2031.$$.logs
  rm -f /tmp/look2031.$$.logs
  echo "== FastH3 folders outside the lane"
  for d in /mnt/raid/smarton/*; do
    [ -d "$d" ] || continue
    nice -n 19 timeout 60 find "$d" -xdev -printf '%b %T@ %u\n' 2> /dev/null |
      awk -v now="$now" -v d="$d" -v me="$(id -un)" '{s+=$1; if ($2>m) m=$2; if ($3!=me) o++} END {printf "OUT %s mib=%d entries=%d newest=%dmin notours=%d\n", d, s*512/1048576, NR, (now-m)/60, o}'
  done
  for d in "$L"/uv-cache "$L"/t1758 "$L"/t1758/cache/jit "$L"/cache/jit "$L"/home "$L"/venv "$L"/out "$L"/tmp; do
    [ -d "$d" ] || continue
    nice -n 19 timeout 60 find "$d" -xdev -printf '%b %T@ %A@\n' 2> /dev/null |
      awk -v now="$now" -v d="$d" '{s+=$1; if ($2>m) m=$2; if ($3>a) a=$3} END {printf "IN %s mib=%d entries=%d newest_m=%dmin newest_a=%dmin\n", d, s*512/1048576, NR, (now-m)/60, (now-a)/60}'
  done
  echo LOOK_DONE
}
main < /dev/null
