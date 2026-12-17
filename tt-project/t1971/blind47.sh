#!/bin/bash
# blind47.sh: the blind pair of st10p4 seed 47 for the swim look (message id 6938).
# From the first render's off and on clips (job j14) it makes A.mp4 and B.mp4 by a coin (the export's own
# video stream copied, no sound, no metadata: the same encode for both) and AB.mp4, A | B side by side,
# 1280 px wide. The key goes to tt-project/t1971/st10p4-seed47-blind.key.tsv, never into the pair's folder.
# Run as: tt-project/harness/bin/fasth3-cpu bash tt-project/t1971/blind47.sh
set -eu
D=/home/smarton/fasth3/data/t1971
T=/home/smarton/fasth3/tt-metal/tt-project/t1971
O=/home/smarton/fasth3/private/lcm-device-step-picker/st10p4-seed47-blind
FONT=$(sed -n 's/^FONT = "\(.*\)"$/\1/p' "$T/pic1971.py" | head -1)
KEY=$T/st10p4-seed47-blind.key.tsv
[ -s "$KEY" ] && { echo "key exists: not drawn again" >&2; exit 3; }
mkdir -p "$O"
python3 - "$D" > "$KEY" <<'PY'
import secrets, sys
arms = ["off", "on"]
if secrets.randbelow(2):
    arms.reverse()
for name, arm in zip("AB", arms):
    print(f"{name}\t{arm}\t{sys.argv[1]}/out/j14/clip-st10p4n-{arm}-s47.mp4")
PY
while IFS=$'\t' read -r name arm clip; do
    [ -s "$clip" ] || { echo "missing clip" >&2; exit 3; }
    ffmpeg -v error -y -i "$clip" -map 0:v:0 -c copy -an -map_metadata -1 -fflags +bitexact "$O/$name.mp4" < /dev/null
    touch -d "2026-12-17 01:45:00 UTC" "$O/$name.mp4"
done < "$KEY"
lab() { echo "scale=640:-2,drawtext=fontfile=$FONT:text='$1':x=10:y=10:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4"; }
ffmpeg -v error -y -i "$O/A.mp4" -i "$O/B.mp4" -filter_complex "[0:v]$(lab A)[l];[1:v]$(lab B)[r];[l][r]hstack" \
    -c:v libx264 -crf 12 -preset medium -pix_fmt yuv420p -an -map_metadata -1 "$O/AB.mp4" < /dev/null
ls -la "$O" | awk 'NR>1 {print $5, $9}'
