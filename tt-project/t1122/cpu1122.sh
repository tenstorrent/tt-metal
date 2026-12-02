#!/bin/bash
# cpu1122.sh: the CPU steps after jobs 120 to 122, one process at a time (fasth3-cpu inside each step): first.py rows and TABLE.txt
# again, first.py on task 1108's two main start-frame clips of ex4 seed 44 (same start noise as this task's ex4s seed 44 clips:
# their records' noise sha256 are equal), then tcrop.py sheets of the two start-frame sets with the main clip beside them.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1122
O=/home/smarton/fasth3/private/served-vs-dense
M=/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/clips
bash $D/measure1122.sh > $D/measure.log 2>&1; echo "measure rc=$?"
( cd /home/smarton/fasth3/data/t1122/tmp && $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/chat-run/first.py \
    $M/main-hf-ex4-s44.mp4 $M/main-lx-ex4-s44.mp4 > $O/measures/first-main-1108.txt.tmp 2>> $O/measures/first.err && mv $O/measures/first-main-1108.txt.tmp $O/measures/first-main-1108.txt )
echo "first main rc=$?"; cat $O/measures/first-main-1108.txt
bash $D/tcrop1122.sh hf-ex4s-10-f8-s44-with-main hf-ex4s-10-f8-c-s44 hf-ex4s-10-f8-cp-s44 hf-ex4s-10-f8-d-s44 hf-ex4s-10-f8-dp-s44 $M/main-hf-ex4-s44.mp4; echo "tcrop hf rc=$?"
bash $D/tcrop1122.sh lx-ex4s-10-f4-s44-with-main lx-ex4s-10-f4-d-s44 lx-ex4s-10-f4-dp-s44 $M/main-lx-ex4-s44.mp4; echo "tcrop lx rc=$?"
