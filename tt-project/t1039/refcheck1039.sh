#!/bin/bash
# t1039: the chat agent's reference clips (read in place, never written) through the same two tools as our arms:
# floor.py on the 12 served-Euler clips turbo8e-ex<case>-t2v-10s_<seed>.mp4 and cropboil.py (box 920 430 240 190) on
# case 1. One fasth3-cpu call a clip, so the chain's own post step is never held long. Output:
# /home/smarton/fasth3/data/t1039/post/ref/{floor.jsonl,crop.txt,probe.txt}, sheet in lcm-sampler/logo/.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
REF=/home/smarton/chat-run/ref; O=/home/smarton/fasth3/data/t1039/post/ref; D=/home/smarton/fasth3/private/lcm-sampler/logo
mkdir -p $O $D
for c in 1 2 3 4; do for s in 42 43 44; do
  f=$REF/turbo8e-ex$c-t2v-10s_$s.mp4
  grep -q "\"turbo8e-ex$c-t2v-10s_$s.mp4\"" $O/floor.jsonl 2>/dev/null || $P/harness/bin/fasth3-cpu $PY /home/smarton/chat-run/floor.py $f >> $O/floor.jsonl
  echo "$(basename $f) $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_read_packets,bit_rate -count_packets -of csv=p=0 $f)" >> $O/probe.txt
  sleep 2
done; done
$P/harness/bin/fasth3-cpu $PY /home/smarton/chat-run/cropboil.py $D/crop_ref_served-euler_ex1.jpg 920 430 240 190 \
  served-euler-s42=$REF/turbo8e-ex1-t2v-10s_42.mp4 served-euler-s43=$REF/turbo8e-ex1-t2v-10s_43.mp4 \
  served-euler-s44=$REF/turbo8e-ex1-t2v-10s_44.mp4 chili-s42=$REF/chili-ex1-t2v-10s_42.mp4 > $O/crop.txt
echo "REFCHECK done $(TZ=America/Los_Angeles date '+%H:%M PST')"
