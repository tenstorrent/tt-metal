#!/bin/bash
# lampsheets1971.sh: blind time sheets of the 18 clips of a first + last cell (seeds 42-44 and 45-50, both
# arms) for the lamp count of the nine-seed rule (09:47 PST): every 9th frame of a clip, 5 x 3 tiles, named
# by a shuffled id; the key (id -> arm, seed) goes to a file beside the sheets' folder, not into it.
# Run as: tt-project/harness/bin/fasth3-cpu bash tt-project/t1971/lampsheets1971.sh [cell jobA jobB]
# With no arguments: fl5 (j3, j13) into lamps/; with a cell (e.g. fl5p4 j4 j16) into lamps-<cell>/.
set -eu
D=/home/smarton/fasth3/data/t1971
CELL=${1:-fl5}; JA=${2:-j3}; JB=${3:-j13}
L=$D/lamps; [ "$CELL" = fl5 ] || L=$D/lamps-$CELL
O=$L/sheets; mkdir -p "$O"
python3 - "$D" "$CELL" "$JA" "$JB" > "$L/key.tsv" <<'PY'
import random, sys
d, cell, ja, jb = sys.argv[1:5]
rows = [(f"{d}/out/{ja}/clip-{cell}-{a}-s{s}.mp4", a, s) for s in (42, 43, 44) for a in ("off", "on")]
rows += [(f"{d}/out/{jb}/clip-{cell}n-{a}-s{s}.mp4", a, s) for s in range(45, 51) for a in ("off", "on")]
random.Random(1971 if cell == "fl5" else cell).shuffle(rows)
for i, (p, a, s) in enumerate(rows, 1):
    print(f"c{i:02d}\t{a}\t{s}\t{p}")
PY
while IFS=$'\t' read -r id arm seed clip; do
    ffmpeg -v error -y -i "$clip" -vf "select='not(mod(n,9))',scale=448:-1,tile=5x3" -frames:v 1 "$O/$id.png" < /dev/null
done < "$L/key.tsv"
ls "$O" | wc -l
