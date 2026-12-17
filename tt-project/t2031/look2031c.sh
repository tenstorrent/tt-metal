#!/bin/bash
# task 2031, read-only: per tree on the lane, how the loader reaches the raw text-encoder files; lane scripts that name them;
# the variants of the text-encoder device cache; the download records of the raw folder.
L=/mnt/raid/smarton/fasth3-c21u08
TE=$L/models/minimax-h3/text_encoder
for W in "$L"/tree-*; do
  f=$W/models/tt_dit/encoders/qwen3vl/loader_minimax_h3.py; p=$W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py
  [ -f "$f" ] || { echo "TREE ${W##*/} no-loader"; continue; }
  echo "TREE ${W##*/} loader=$(sha256sum < "$f" | cut -c1-10) text_sources=$(grep -c -e 'minimax_h3_text_sources' -e 'def minimax_h3_text_encoder_spec' "$f") vision_sources=$(grep -c 'def minimax_h3_vision_sources' "$f") host_enc_calls=$(grep -r -l 'encode_prompt_host' "$W/models" "$W/tests" 2> /dev/null | grep -v pipeline_minimax_h3.py | wc -l) spec_sources=$(awk '/def minimax_h3_text_encoder_spec/,/^def minimax_h3_vision|^def _vision/' "$f" | grep -c '"sources"') mtime=$(date -r "$W" +%m-%d)"
done
echo "== lane scripts that name the raw text encoder"
find "$L" -xdev -maxdepth 3 -type f \( -name '*.sh' -o -name '*.py' -o -name '*.env' \) -size -1024k -not -path '*/tree-*' -not -path '*/venv/*' -not -path '*/build-*' 2> /dev/null |
  xargs -r -d '\n' grep -n -H -e 'text_encoder' -e 'encode_prompt_host' 2> /dev/null | grep -v -e 'cache/dit' -e 'LEAFS' | cut -c1-230 | sed "s#$L/##" | head -30
echo "== text-encoder device cache variants"
ls -la "$L/cache/dit/minimax-h3/text_encoder" | cut -c1-140
ls -la "$L/cache/dit/minimax-h3/vision_tower" | cut -c1-140
echo "== download records of the raw folder"
find "$L/models/minimax-h3/.cache" -xdev -maxdepth 5 | grep -c . 
find "$L/models/minimax-h3/.cache" -xdev -maxdepth 5 -path '*text_encoder*' | sed "s#$L/##" | head -30
m=$(find "$L/models/minimax-h3/.cache" -xdev -name 'model-00001-of-00014.safetensors.metadata' | head -1); [ -n "$m" ] && { echo "META $m"; cat "$m" | cut -c1-120; }
echo "== tools"; command -v sha256sum dd ionice nice | tr '\n' ' '; echo; nproc; uptime | cut -c1-120
echo "== jobs of the last 3 h by task folder and tree"
find "$L" -xdev -maxdepth 4 -type f -name 'run-*.log' -mmin -180 2> /dev/null | while read -r f; do echo "$(echo "${f#"$L"/}" | cut -d/ -f1) $(grep -m1 -o 'tree-[0-9a-f]\{12\}' "$f")"; done | sort | uniq -c
echo LOOKC_DONE
