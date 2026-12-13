# Task 1786 notes (ErosMax cells: first + last with a reference)

## State at 13:38 PST 12-13 (run 7057)
- Reads done. RULE.txt written before any clip (here and /home/smarton/fasth3/data/ref-cells-erosmax/RULE.txt).
- ErosMax as served for these kinds: v1t, one pass, 6 forwards (/home/smarton/fasth3/private/fl2v-ref/TABLE.md
  rows 33-35; task 1761's eros arm, tt-project/t1761/jobda1761.sh).
- Code (tip b5fe2096ada7): references beside image=/last_image= raise (policy.py:779-781), so start and last
  ride as anchored reference pictures. A video clip with anchors is accepted (limits packing_ref2va.py:192-206;
  job kind policy.py:322-329). A video conditions VAE rows (pipeline_minimax_h3.py:3149-3168) and vision tokens
  (packing_ref2va.py:545-567); trimmed to 17n+5 frames (packing_ref2va.py:659-671).
- Design: cell 1 = ex4 case of /home/smarton/fasth3/data/t1543/lxr-rfl (sheet, first, last; prompt.txt);
  cell 2 = video (73 frames, 672x384 crop around the cat of task 1762's st3 clip), first, last; own prompt.
  Each job: ref2va process (seed 41 untimed, then 42-44), then t2va twin process (41 untimed, 42-44); resumable.
- Box: yyz2-d30u08 (T=/mnt/raid/smarton/fasth3-d30u08, build-a29b7b89691c, v1t at $T/models/v1/v1t.safetensors),
  no ffmpeg there: read raw frames with numpy on the box (ttp lock --cpu), fetch half-size JPEG frames for pairs.

## Next step
1. inputs to /home/smarton/fasth3/data/ref-cells-erosmax/in/; 2. drive1786.py, job1786.sh, send1786.sh here;
3. note FIRST; 4. send cell 1 (pictures), then cell 2 (video); 5. read, ROWS and PATHS notes, pairs, table.
