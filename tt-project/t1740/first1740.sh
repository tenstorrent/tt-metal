#!/bin/bash
# first1740.sh: lines A and B2 of tt-project/t1712/RULE.txt (first.py, read only) on the reference clips made with the
# authors' code and on their twins of the same noise. One clip at a time through fasth3-cpu. Output: $O; a clip
# already in $O is skipped, so a rerun resumes.
cd /home/smarton/fasth3/tt-metal || exit 1
D=/home/smarton/fasth3/data; O=$D/t1740/first-ref.txt
PIC=$D/t1431/frames/ex4-first.png; PY=python_env/bin/python; CPU=tt-project/harness/bin/fasth3-cpu
touch $O
while read -r tag clip; do
  [ -n "$tag" ] || continue
  grep -q "^$tag " $O && continue
  r=$($CPU $PY -I /home/smarton/chat-run/first.py $PIC $D/$clip 2>>$O.err | tail -1)
  echo "$tag $r" >> $O
done <<'L'
hf8-ref-s44 t1420/post-yyz2-d30u08-s44/ref-s44.mp4
hf8-ours-s44 t1419/post/clips/hfs-ex4s-n107-f8-a-s44-raw.mp4
hf8-ref-s42 t1420/post2-yyz2-d30u08-s42/ref-s42.mp4
hf8-ours-s42 t1419/post/clips/hfs-ex4s-n107-f8-a-s42-raw.mp4
hf8-ref-s43 t1420/post-yyz2-d35u02-s43/ref-s43.mp4
hf8-ours-s43 t1419/post/clips/hfs-ex4s-n107-f8-a-s43-raw.mp4
flash-ref-s44 t1446/post-yyz2-d30u08-s44/ref-s44.mp4
flash-ours-s44 t1446/twins/hfa-ex4s-n107-f6-a-s44-raw.mp4
flash-ref-s42 t1446/post-yyz2-c28u02-s42/ref-s42.mp4
flash-ours-s42 t1446/twins/hfa-ex4s-n107-f6-a-s42-raw.mp4
flash-ref-s43 t1446/post-yyz2-b20u20-s43/ref-s43.mp4
flash-ours-s43 t1446/twins/hfa-ex4s-n107-f6-a-s43-raw.mp4
lx-ref39-s44 t1740/lx39/ref-lx-n39-s44.mp4
L
echo DONE >> $O
