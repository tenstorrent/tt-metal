#!/bin/bash
# t1030: the other seed-6 ladder renders as the pipeline exports them (x264 ultrafast crf 20), so every ladder row has a
# shimmer number that compares with the shift table's and the chat agent's. Same output file as post_enc.sh.
# Run: fasth3-cpu bash post_enc2.sh  (CPU only, one process)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1030; O=$R/look/enc
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
J=/home/smarton/fasth3/private/dense-parity-v1t/ladder/shimmer_by_encode.jsonl
mkdir -p $O
for s in served/served_s6_f8 exact/exact_s6_f4 exact/exact_s6_f8 served/served_s6_f8_lcm exact/exact_s6_f8_lcm exact/exact_s6_f4_hoststate \
         exact/exact_ex4_f4 exact/exact_ex4_f12; do
  src=$R/out/4dd5215c522c-$s.mp4; n=$(basename $s)
  u=$O/${n}_ultrafast20.mp4
  [ -s $u ] || { ffmpeg -v error -y -i $src -an -c:v libx264 -preset ultrafast -crf 20 -pix_fmt yuv420p $u.part.mp4 && mv $u.part.mp4 $u; }
  grep -q "\"$n ultrafast crf 20\"" $J 2>/dev/null || $PY $D/shimmer.py $u | tail -1 | sed "s/^{/{\"what\": \"$n ultrafast crf 20\", /" >> $J
done
echo "[post_enc2] done $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
