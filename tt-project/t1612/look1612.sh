#!/bin/bash
# task 1612: stills of the 8-step start-picture clips (as served / low-res / Sol), seeds 42 and 43, and the frame-to-frame luma jump
set -u
M=/home/smarton/fasth3/data/t1612/measure
for s in 42 43; do
  i=0
  for a in "" "-l" "-a"; do
    ffmpeg -v error -y -i $M/crf17/t1612-hf-hex4s-n243-f8-a-s$s$a-crf17.mp4 \
      -vf "select='eq(n,0)+eq(n,40)+eq(n,80)+eq(n,120)+eq(n,160)+eq(n,200)+eq(n,240)',scale=384:-2,tile=7x1" -frames:v 1 $M/look/row-s$s-$i.png
    i=$((i+1))
  done
  ffmpeg -v error -y -i $M/look/row-s$s-0.png -i $M/look/row-s$s-1.png -i $M/look/row-s$s-2.png -filter_complex vstack=3 $M/look/sheet-hf8-pic-s$s.png
done
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - <<'PY'
import av, numpy as np, glob, os
M='/home/smarton/fasth3/data/t1612/measure/crf17/'
for f in sorted(glob.glob(M+'t1612-hf-hex4s-*')+glob.glob(M+'t1612-flash-ex4s-*')):
    c=av.open(f); prev=None; d=[]
    for fr in c.decode(video=0):
        y=fr.to_ndarray(format='gray')[::4,::4].astype(np.float32)
        if prev is not None: d.append(float(np.abs(y-prev).mean()))
        prev=y
    d=np.array(d); k=int(d.argmax())
    big=[int(i)+1 for i in np.where(d>4*np.median(d))[0]]
    print('JUMP', os.path.basename(f)[:-10], 'median %.2f max %.2f at f%d'%(np.median(d), d.max(), k+1), 'frames over 4x median:', big[:12], len(big))
PY
echo LOOK_DONE
