#!/bin/bash
# t1059: re-measure the reference clips (Chili, our Mystic 8 dense control, our exact + dense) with the chat agent's tools,
# to show they reproduce the reference numbers. Fur windows: the corners of the chat agent's sheet tn/fur.png found by
# findwin.py (Chili 300,480; ours 330,510), 128x128 (the size that reproduces 2.13 / 3.27 and 3.62 / 5.68 exactly).
# Run as: fasth3-cpu bash meas-refs.sh   (output in /home/smarton/fasth3/data/t1059/meas)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; C=/home/smarton/chat-run; X=/home/smarton/fasth3/private/dense-parity-v1t
A=$C/ref/chili-slo-ex4-t2v-10s_42.mp4; B=$X/refine-switch/mysticd-ctl-c4-s42.mp4
E=$X/slow-camera-switches/clips/mystic-euler-exact-dense-c4-s42.mp4
cd /home/smarton/fasth3/data/t1059/meas || exit 3
$PY -I $C/bandnoise.py $A@300:480:128:128 $B@330:510:128:128 $E@330:510:128:128 $A $B $E > refs-bandnoise.jsonl 2> refs-bandnoise.err
$PY -I $C/finenoise.py $A $B $E > refs-finenoise.jsonl 2> refs-finenoise.err
echo done > refs.done
