#!/bin/bash
# lampsheets1971.sh: blind time sheets of the 18 fl5 clips (seeds 42-44 of j3, 45-50 of j13, both arms)
# for the lamp count of the nine-seed rule (09:47 PST): every 9th frame of a clip, 5 x 3 tiles, named by
# a shuffled id; the key (id -> arm, seed) goes to a file beside the sheets' folder, not into it.
# Run as: tt-project/harness/bin/fasth3-cpu bash tt-project/t1971/lampsheets1971.sh
set -eu
D=/home/smarton/fasth3/data/t1971
O=$D/lamps/sheets; mkdir -p "$O"
python3 - "$D" > "$D/lamps/key.tsv" <<'PY'
import random, sys
d = sys.argv[1]
rows = [(f"{d}/out/j3/clip-fl5-{a}-s{s}.mp4", a, s) for s in (42, 43, 44) for a in ("off", "on")]
rows += [(f"{d}/out/j13/clip-fl5n-{a}-s{s}.mp4", a, s) for s in range(45, 51) for a in ("off", "on")]
random.Random(1971).shuffle(rows)
for i, (p, a, s) in enumerate(rows, 1):
    print(f"c{i:02d}\t{a}\t{s}\t{p}")
PY
while IFS=$'\t' read -r id arm seed clip; do
    ffmpeg -v error -y -i "$clip" -vf "select='not(mod(n,9))',scale=448:-1,tile=5x3" -frames:v 1 "$O/$id.png" < /dev/null
done < "$D/lamps/key.tsv"
ls "$O" | wc -l
