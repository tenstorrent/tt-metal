#!/bin/bash
# blindpairs1971.sh NAME CELL JOB_A JOB_B "SEEDS" "FRAMES;FRAMES;...": label-free pair sheets for a blind look.
# One pair id a seed (ids shuffled), the two arms side by side with the side drawn at random a seed and kept
# over that seed's sheets; a sheet a frame group (frames comma separated, groups split by ';'), one row a
# frame, 640 px a side. Nothing is written on the sheets. The key (id, seed, left arm, right arm) goes to
# look/blind-NAME.key.tsv beside the sheets' folder, not into it.
# Run as: tt-project/harness/bin/fasth3-cpu bash tt-project/t1971/blindpairs1971.sh st5p4 st5p4 j4 j14 "42 43 ... 50" "8,24,72,123"
set -eu
D=/home/smarton/fasth3/data/t1971
NAME=$1; CELL=$2; JA=$3; JB=$4; SEEDS=$5; GROUPS_=$6
O=$D/look/blind-$NAME; mkdir -p "$O"
python3 - "$D" "$NAME" "$CELL" "$JA" "$JB" "$SEEDS" > "$D/look/blind-$NAME.key.tsv" <<'PY'
import random, sys
d, name, cell, ja, jb = sys.argv[1:6]
seeds = [int(s) for s in sys.argv[6].split()]
rnd = random.Random("blind-" + name)
rows = []
for s in seeds:
    job, lab = (ja, cell) if s <= 44 else (jb, cell + "n")
    arms = ["off", "on"]
    rnd.shuffle(arms)
    rows.append((s, arms, [f"{d}/out/{job}/clip-{lab}-{a}-s{s}.mp4" for a in arms]))
rnd.shuffle(rows)
for i, (s, arms, clips) in enumerate(rows, 1):
    print(f"p{i:02d}\t{s}\t{arms[0]}\t{arms[1]}\t{clips[0]}\t{clips[1]}")
PY
while IFS=$'\t' read -r id seed la ra lclip rclip; do
    [ -s "$lclip" ] && [ -s "$rclip" ] || { echo "missing clip for seed $seed" >&2; exit 3; }
    g=0
    IFS=';' read -ra GR <<< "$GROUPS_"
    for frames in "${GR[@]}"; do
        g=$((g + 1)); n=$(echo "$frames" | tr ',' '\n' | wc -l)
        sel=$(echo "$frames" | sed 's/\([0-9]\+\)/eq(n\\,\1)/g; s/,eq/+eq/g')
        f="select='$sel',scale=636:-2,pad=640:ih+4:2:2:white,tile=1x$n"
        ffmpeg -v error -y -i "$lclip" -i "$rclip" -filter_complex "[0:v]$f[l];[1:v]$f[r];[l][r]hstack" \
            -frames:v 1 "$O/$id-g$g.png" < /dev/null
    done
done < "$D/look/blind-$NAME.key.tsv"
ls "$O" | wc -l
