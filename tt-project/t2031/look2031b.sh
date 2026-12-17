#!/bin/bash
# task 2031, read-only: the text-encoder, shard, cache and prompt lines of named lane job logs (paths relative to the lane).
L=/mnt/raid/smarton/fasth3-c21u08
for p in "$@"; do
  f=$L/$p
  [ -f "$f" ] || { echo "NOFILE $p"; continue; }
  echo "=== $p lines=$(wc -l < "$f")"
  grep -n -i -e 'text_encoder' -e 'text encoder' -e 'tensors from' -e 'shard' -e 'safetensors' -e 'vision' -e 'qwen' -e 'encode_prompt' \
    -e 'prompt' -e 'tokeniz' -e 'conditioner' "$f" | grep -v -i -e 'negative_prompt=' | cut -c1-260 | awk '!s[substr($0, index($0,":")+1, 60)]++' | head -${N:-26}
done
echo "=== trees and job env of the newest jobs"
ls -dt "$L"/tree-* 2> /dev/null | head -6 | sed 's/^/TREE /'
grep -h -o -e 'tree-[0-9a-f]\{12\}' "$L"/t1971/*.sh "$L"/t1971/*.env 2> /dev/null | sort | uniq -c | head -5 | sed 's/^/T1971TREE /'
echo LOOKB_DONE
