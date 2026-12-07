#!/bin/bash
# t1422: crops beside the thin-line rows (crisp.py band c windows): quill 250,328,200,72 and eyes 310,395,140,70 at 3x,
# rows S, F, 5, K8, E8, K12, 50, O; and the close head sheet of seed 44 (rows S, K8, E8) for the K8 head dip.
# usage: look_crisp.sh  -> R/ladder/quill3-s<seed>.jpg, eyes3-s<seed>.jpg, dip-s44.jpg
ROOT=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/private/fast-vs-full; C=$R/clips
look() { "$ROOT/tt-project/harness/bin/fasth3-cpu" "$ROOT/python_env/bin/python" -I "$ROOT/tt-project/t1422/look1422.py" "$@"; }
look frames "$R/ladder/dip-s44.jpg" 0,2,4,5,6,7,8,10 220,270,330,260 1 "$C/srv-ex4fl-10-f4-eu-s44-raw.mp4" "$C/srv-ex4fl-10-f8-lc-s44-raw.mp4" "$C/srv-ex4fl-10-f8-eu-s44-raw.mp4" || exit 1
for s in 44 42 43; do
  clips=""
  for a in srv-ex4fl-10-f4-eu srv-ex4fl-10-f3r1-2e srv-ex4fl-10-f5-eu srv-ex4fl-10-f8-lc srv-ex4fl-10-f8-eu srv-ex4fl-10-f12-lc v1n-ex4fl-10-f49-eu off-ex4fl-10-f4-eu; do clips="$clips $C/$a-s$s-raw.mp4"; done
  look frames "$R/ladder/quill3-s$s.jpg" 0,24,120,200 250,328,200,72 3 $clips || exit 1
  look frames "$R/ladder/eyes3-s$s.jpg" 0,24,60,200 310,395,140,70 3 $clips || exit 1
done
echo done
