#!/bin/bash
# mtest1203.sh: measure1203.py tried on task #1205's two finished LightX2V clips (not a chain: two single clips, each used
# twice), to check every mode before the chain clips exist. Run through harness/bin/fasth3-cpu.
set -e
P=/home/smarton/fasth3/tt-metal/python_env/bin/python; M=/home/smarton/fasth3/tt-metal/tt-project/t1203/measure1203.py
S=/home/smarton/fasth3/data/t1205/out/lxh; O=/home/smarton/fasth3/data/t1203/mtest; mkdir -p $O
Y="$S/lxh-ex4s-n243-f4-e-s44.yuv $S/lxh-ex4s-n243-f4-a-s44.yuv $S/lxh-ex4s-n243-f4-e-s44.yuv $S/lxh-ex4s-n243-f4-a-s44.yuv"
date; $P -I $M read t-raw $O/t-raw.json --yuv $Y
date; $P -I $M read t-pin $O/t-pin.json --yuv $Y --pin
date; $P -I $M export $O/t-pin.mp4 --yuv $Y --pin
date; $P -I $M read t-pin-x264 $O/t-pin-x264.json --mp4 $O/t-pin.mp4
date; $P -I $M stills t-raw $O --yuv $Y
date; $P -I $M diffvid t-raw $O --yuv $Y
date; $P -I $M compare $O/t-raw.json $O/t-pin.json
date; $P -I $M plot $O/t.png $O/t-raw.json $O/t-pin.json $O/t-pin-x264.json
date; echo MTEST DONE
