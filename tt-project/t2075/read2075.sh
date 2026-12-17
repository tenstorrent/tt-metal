#!/usr/bin/env bash
# t2075: the host reads of the decoder-only device arms, one process at a time through fasth3-cpu.
# Each read writes its own file under $R/reads and is skipped when that file is there, so a second
# call only does what is missing. The rows end up in $R/rows2075.txt. No device, no render.
set -u
Q=/home/smarton/fasth3/data/t2075
R=$Q/out
K=$Q/kit
S=$K/scratch
P=/home/smarton/fasth3/private/t2075-phase17
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CTL=/home/smarton/fasth3/data/t2069/out/coarse1/frames/control-s42.yuv
mkdir -p "$R/reads" "$P"

step() { # step <name> <command...>: run once, keep the output
    local out="$R/reads/$1.txt"
    shift
    [ -s "$out" ] && return 0
    "$@" > "$out.tmp" 2>&1 && mv "$out.tmp" "$out" || { echo "read failed: $out.tmp" >&2; return 1; }
}

for y in "$R"/dec1/*.yuv "$R"/float1/*.yuv; do
    [ -e "$y" ] || continue
    a=$(basename "$y" .yuv)
    [ -e "${y%.yuv}.json" ] || continue # the arm's json is written after its yuv: no json, not finished
    step "phase17-$a" "$CPU" "$PY" "$S/phase17.py" "$y" --size 1344x768 --brief
    case $a in v6-asrun | t6-asrun | au-asrun | v6-float | v6-ov32)
        [ -e "$P/$a-rail.png" ] || "$CPU" "$PY" "$S/crops2075.py" "$y" "$a" "$P" > "$R/reads/crops-$a.txt" 2>&1
        ;;
    esac
done
if [ -e "$R/dec1/v6-asrun.yuv" ]; then
    step same-as-job432 bash -c "cmp '$R/dec1/v6-asrun.yuv' '$CTL' && echo 'v6-asrun.yuv is byte-equal to job 432 control-s42.yuv' || echo 'v6-asrun.yuv differs from job 432 control-s42.yuv'"
fi
for a in v6-asrun t6-asrun au-asrun v6-ov32; do
    [ -e "$R/dec1/$a-clips.npy" ] && [ -e "$R/dec1/$a.yuv" ] || continue
    if [ "$a" = v6-asrun ]; then
        step "joins-$a" "$CPU" "$PY" "$S/joins2075.py" "$R/dec1/$a-clips.npy" "$R/dec1/$a.yuv" --ref "$CTL"
    else
        step "joins-$a" "$CPU" "$PY" "$S/joins2075.py" "$R/dec1/$a-clips.npy" "$R/dec1/$a.yuv"
    fi
done
if [ -e "$R/dec1/au-asrun.yuv" ]; then
    step psnr-au "$CPU" "$PY" - "$R/dec1/au-asrun.yuv" "$Q/refs/authors-cpu-flash-s42.yuv" <<'PYEOF'
import sys

import numpy as np

W, H = 1344, 768
fs = W * H * 3 // 2
a = np.memmap(sys.argv[1], np.uint8, "r")
b = np.memmap(sys.argv[2], np.uint8, "r")
n = min(a.size, b.size) // fs
ps = []
for i in range(n):
    x = a[i * fs : i * fs + W * H].astype(np.float32)
    y = b[i * fs : i * fs + W * H].astype(np.float32)
    ps.append(10 * np.log10(255.0**2 / max(float(((x - y) ** 2).mean()), 1e-9)))
ps = np.array(ps)
print(
    "luma PSNR of our device decode of the authors' latents (au-asrun, raw) against the authors' own export (mp4 decoded):",
    f"frames {n}, mean {ps.mean():.2f} dB, min {ps.min():.2f} dB at frame {int(ps.argmin())}",
)
PYEOF
fi
# the authors' VAE on v6's latents (yyz2-d26u08, host CPUs): the region crops of its 4 windows
A=$R/authors-v6-regions.npz
if [ ! -s "$A" ] && timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d26u08 'test -e /home/smarton/fasth3-t2075/out/v6/DONE'; then
    timeout 120 scp -q -o BatchMode=yes -o ConnectTimeout=12 yyz2-d26u08:/home/smarton/fasth3-t2075/out/v6/regions.npz "$A.tmp" && mv "$A.tmp" "$A"
fi
if [ -s "$A" ] && [ -e "$R/dec1/v6-asrun.json" ]; then
    step authors-vae-on-v6 "$CPU" "$PY" "$S/cmp2075.py" "$A" "$R/dec1/v6-asrun.yuv"
fi
( cd "$P" && sha256sum -- *.png *.mp4 *.jpg 2>/dev/null > SHA256SUMS.new && mv SHA256SUMS.new SHA256SUMS )
{
    echo "t2075 host reads, $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')"
    for f in "$R"/reads/*.txt; do
        echo "== $(basename "$f" .txt)"
        cut -c1-600 "$f"
    done
} > "$R/rows2075.txt.new" && mv "$R/rows2075.txt.new" "$R/rows2075.txt"
echo "rows: $R/rows2075.txt ($(wc -l < "$R/rows2075.txt") lines)"
