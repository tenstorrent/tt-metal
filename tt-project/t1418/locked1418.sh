#!/bin/bash
# locked1418.sh: task #1418's camera-still table (coordinator updates of 02:45 and 03:28 PST 12-07): the locked-camera
# Chili re-renders (chlk, chle, chno; read only) beside our pinned arm without the drift sentence (Q), the
# start-picture arm NT, the pinned arm with the drift sentence (Sk), the locked-text arms (LK, LKs, LKN) once
# rendered, Chili's pinned clip of the original text (chilifl) and the service's pinned clip (servedfl), with
# swim.py's camera numbers. Reads rows only; writes rows/LOCKED.txt by renaming a temp file over it.
cd /home/smarton/fasth3/tt-metal || exit 2
R=/home/smarton/fasth3/private/mystic-chili
P="python_env/bin/python -I"
S="44 42 43"
tags() { for s in $S; do printf '%s ' "$1$s$2"; done; }
{
echo "LOCKED.txt written $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') by tt-project/t1418/locked1418.sh"
echo "Export: every row is measured on x264 crf 17 frames with no filter. Ours: the lossless frames of our own blx04"
echo "renders. Chili (chlk, chle, chno, chilifl) and the service (servedfl): the delivered mp4, decoded and encoded"
echo "again the same way (-re); Chili's own encoder and the service's hqdn3d filter are already in those pictures."
echo "Fur detail (det8..det120) rewards grain. sign/leaves/fur_flicker: mean change of still windows, grey levels a frame."
echo
echo "== Chili, locked camera in the prompt (chlk rewrite off, chle rewrite on, chno original text rewrite off) =="
$P tt-project/t1418/table1418.py $R/rows/basech $(tags chlk-s -re) chle-s44-re chno-s44-re 2>&1
echo
echo "== Chili and the service, pinned, original request =="
$P tt-project/t1418/table1418.py $R/rows/basefl $(tags chilifl-s -re) $(tags servedfl-s -re) 2>&1
echo
echo "== ours on blx04 (Q = ex4fs Sk, NT = ex4ncst S, Sk with the drift sentence = ex4fl Sk, S = ex4 S; LK arms when rendered) =="
A="$(tags mys-ex4fs-10-Sk-s) $(tags mys-ex4ncst-10-S-s) $(tags mys-ex4fl-10-Sk-s) $(tags mys-ex4-10-S-s)"
for c in ex4lk-10-Sk ex4lks-10-S ex4lkn-10-S; do for s in $S; do test -e $R/rows/arms/mys-$c-s$s.first.txt && A="$A mys-$c-s$s"; done; done
$P tt-project/t1418/table1418.py $R/rows/arms $A 2>&1
echo
echo "== swim.py (672 px wide frame): camera path px/s, net px over the clip, zoom %/s, pan px/s, swim px/s, wobble px/s =="
python3 -I - <<'PY'
import json, glob, os
R = '/home/smarton/fasth3/private/mystic-chili/rows/swim'
print('%-34s %8s %8s %8s %8s %8s %8s' % ('clip', 'cam_px_s', 'net_px', 'zoom%/s', 'pan', 'swim', 'wobble'))
for f in sorted(glob.glob(R + '/*.json')):
    d = json.load(open(f))
    print('%-34s %8s %8s %8s %8s %8s %8s' % (os.path.basename(f)[:-5], d.get('cam_px_s'), d.get('cam_net_px'),
          d.get('zoom_pct_s'), d.get('pan_px_s'), d.get('swim_px_s'), d.get('wobble_px_s')))
PY
} > $R/rows/LOCKED.tmp && mv $R/rows/LOCKED.tmp $R/rows/LOCKED.txt
wc -l $R/rows/LOCKED.txt
