#!/bin/bash
# postface1448.sh: the read step of the face scene (chain 'face', blx04 job 641): post1448.sh with the windows of
# RULE-headturn.txt ('FACE WINDOWS'), then the rule's two-seed tables (seeds 44 and 42) beside the all-seed ones.
# CPU only, idempotent (post1448.sh skips what exists). Marker: $R/postface.done.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
D=tt-project/t1448
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export OUT=/home/smarton/fasth3/data/t1448/out/srv
export R=/home/smarton/fasth3/private/fast-vs-full/headturn/face
export PAT='srv-fafl-10-*' FIRST=$OUT/fa-first.png PIC=$OUT/fa-first.png
export WINS='cheek=740,405,170,160 mouth=490,600,330,140' EYES=370,270,440,110 CROPF=8,24,48,120
export HEDGE=0 FLABEL=F GB=$R/grain REF=- EZOOM=3
# grain1448.py's windows on the face: FUR = cheek (line FG), SIGN = mouth, LEAVES = flat wall, EYES = eyes
export GRAIN_FUR=740,405,170,160 GRAIN_SIGN=490,600,330,140 GRAIN_LEAVES=1180,420,140,192 GRAIN_EYES=370,270,440,110
rm -f "$R/postface.done"
bash "$D/post1448.sh" face || exit 1
cp "$R/ROWS.txt" "$R/ROWS-all-seeds.txt" && cp "$R/rows.json" "$R/rows-all-seeds.json" \
    && cp "$R/grain.txt" "$R/grain-all-seeds.txt" && cp "$R/grain.json" "$R/grain-all-seeds.json" || exit 1
SEEDS=44,42 "$PY" -I "$D/grain1448.py" table "$GB" S S F X A B L R > "$R/grain-s44-42.txt" 2>> "$R/log/err.log" \
    && cp "$GB/table.json" "$R/grain.json" || exit 1
SEEDS=44,42 "$PY" -I "$D/table1448.py" > "$R/ROWS-s44-42.txt" 2>> "$R/log/err.log" || exit 1
cp "$R/rows.json" "$R/rows-s44-42.json"
echo "postface done $(TZ=America/Los_Angeles date '+%H:%M %Z')" > "$R/postface.done"
echo "POSTFACE1448 DONE"
