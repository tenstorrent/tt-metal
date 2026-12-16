#!/bin/bash
# Task 1952: picture rows of the card's ref2va file against the hybrid twin from the same noise (clip-only measures,
# host CPU through fasth3-cpu). pic1952.sh > out/pic-rows.jsonl. Luma lines are read on raw clips; the serving host
# corrects them for users.
Q=/home/smarton/fasth3/data/t1952/out; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1952
M=$W/models/tt_dit/tests/models/ltx/tools/h3_clip_measures.py; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
HOME_PIC=/home/smarton/fasth3/data/t1912/in/home.png; WOMAN=/home/smarton/fasth3/private/voice-ref/set-woman/first.jpg
run() { local pic=$1; shift; for m in first_frames still_flicker cadence; do
  if [ $m = first_frames ]; then $PY -I $M $m --pic $pic "$@"; else $PY -I $M $m "$@"; fi; done; }
run $HOME_PIC $Q/b2-r/voice/clip-st-s4[234].mp4 $Q/b2-a/voice/clip-st-s4[234].mp4 $Q/b1-r/voice/clip-s4l-s4[234].mp4 $Q/b1-a/voice/clip-s4l-s4[234].mp4
run $WOMAN $Q/b2-r/voice/clip-wo-af-s4[234].mp4 $Q/b2-a/voice/clip-wo-af-s4[234].mp4
