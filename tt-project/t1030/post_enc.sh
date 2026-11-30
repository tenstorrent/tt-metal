#!/bin/bash
# t1030: what the export encoder does to the shimmer number. The same lossless renders measured three ways: as rendered
# (lossless), as the pipeline exports them (x264 ultrafast crf 20, models/tt_dit/utils/video.py) and as the ladder page
# shows them (x264 medium crf 20, measured by post_exact.py clips). Run: fasth3-cpu bash post_enc.sh  (CPU only, one process)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1030; O=$R/look/enc
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
J=/home/smarton/fasth3/private/dense-parity-v1t/ladder/shimmer_by_encode.jsonl
mkdir -p $O
for s in served/served_s6_f4 served/served_s6_f12 exact/exact_s6_f12; do
  src=$R/out/4dd5215c522c-$s.mp4; n=$(basename $s)
  grep -q "\"$n lossless\"" $J 2>/dev/null || $PY $D/shimmer.py $src | tail -1 | sed "s/^{/{\"what\": \"$n lossless\", /" >> $J
  u=$O/${n}_ultrafast20.mp4
  [ -s $u ] || { ffmpeg -v error -y -i $src -an -c:v libx264 -preset ultrafast -crf 20 -pix_fmt yuv420p $u.part.mp4 && mv $u.part.mp4 $u; }
  grep -q "\"$n ultrafast crf 20\"" $J 2>/dev/null || $PY $D/shimmer.py $u | tail -1 | sed "s/^{/{\"what\": \"$n ultrafast crf 20\", /" >> $J
done
# item a3 (bf16 latents updated on the device): the exact 4-forward render against the same with the state in fp32 on the host
H=/home/smarton/fasth3/private/dense-parity-v1t/ladder/psnr_exact_4f_device_state_vs_host_state.txt
[ -s $H ] || ffmpeg -v info -i $R/out/4dd5215c522c-exact/exact_s6_f4.mp4 -i $R/out/4dd5215c522c-exact/exact_s6_f4_hoststate.mp4 \
  -lavfi "[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]psnr" -f null - 2>&1 | grep -o "PSNR.*" | tail -1 > $H || true
echo "[post_enc] done $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
