#!/bin/bash
# t1419: once the first post step (post1) has ended, write the 10 s table of S, S under serving's filter and O beside
# the relayer's cb/b4 rows (HyperFlow through the front door, TT Console, chili) and post it as a ROWS note marked
# "not yet looked at". CPU only, reads only.
T=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1419/post
RUN=$T/state/runs/5118; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; TTP=$T/harness/bin/ttp
while [ ! -e "$RUN/post1.rc" ]; do sleep 30; done
"$PY" -I $T/t1419/table1419.py n243 > "$R/table-stage0-n243.txt" 2>&1
{
    echo "ROWS hyperflow-trees 10 s cross-check (243 frames; measured by the post step, crops and diff videos not yet looked at): ltx-rt as served (S, tree 3170ed33b257, rendered 23:10-23:25 PST 12-06 on blx04), S under serving's export filter and speed defaults off (O), beside the relayer's clips of /home/smarton/chat-run/cb/b4 read with the same scripts in this run (HyperFlow through the front door, TT Console LightX2V, chili). Export of our rows: raw x264 crf 17. Per arm: flicker sign / leaves / fur window | fur detail f8 / f24 / f120 | luma offset f0 / f24, mean at last | kept_min | near-copy % | warm s per clip."
    "$PY" -I $T/t1419/table1419.py n243 --note 2>&1
    echo "Full table: $R/table-stage0-n243.txt. Crops: $R/crops/fur-n243-s44.jpg (also s42, s43). Page clips (colour over diff video): $R/clips/hfs-ex4s-n243-f8-a-s44-page.mp4 (also s42, s43; hfo- for O)."
} > "$R/note-stage0-n243.txt"
"$TTP" note "$(cut -c1-1900 "$R/note-stage0-n243.txt" | head -c 3800)" > /dev/null 2>&1
"$TTP" progress report result --key stage0 "10 s table of S, O and the relayer's rows: $R/table-stage0-n243.txt" > /dev/null 2>&1
touch "$R/stage0.done"
