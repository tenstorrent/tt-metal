#!/bin/bash
# cal1895v2.sh: calibration of acc1895v2.py (the corrected rule's tool) on the control bytes only: task 1882's
# dense control clip, its lossless frames, the mp4 its job delivered and the three encodes of the first calibration.
# No cohort file is opened. CPU only, no device. Output under t1895/cal-v2/ (new folder; cal/ stays as it is).
B=/mnt/raid/smarton/fasth3-d30u08; T=$B/t1895; O=$T/cal-v2; PY="$B/venv/bin/python -I"
C=$B/t1882/out/t1882af-served; CLIP=t1882af-served-ex4s-n243-f6-e-s42-d5
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p $O; exec > $O/cal.log 2>&1
date -u '+start %F %T UTC'; cut -d' ' -f1-3 /proc/loadavg
sha256sum $T/acc1895v2.py $T/eps0-v2.json $C/frames/$CLIP.yuv $C/$CLIP.mp4 $T/cal/enc[123].mp4
echo "== decoders, delivered"; $PY $T/acc1895v2.py decoders $C/$CLIP.mp4
echo "== decoders, lossless"; $PY $T/acc1895v2.py decoders $C/frames/$CLIP.yuv
for i in 1 2 3; do
    echo "== single run $i, delivered = encode $i"
    $PY $T/acc1895v2.py single $C/frames/$CLIP.yuv $T/cal/enc$i.mp4 $O/single$i.json || echo "FAILED single $i"
    echo "== pair run $i: the control as D and as A (lossless twice; the job's mp4 against encode $i)"
    $PY $T/acc1895v2.py pair CAL $C/frames/$CLIP.yuv $C/frames/$CLIP.yuv $C/$CLIP.mp4 $T/cal/enc$i.mp4 $O/pair$i.json $T/eps0-v2.json || echo "FAILED pair $i"
done
grep -h '"rows_sha256"' $O/single[123].json $O/pair[123].json
date -u '+end %F %T UTC'
echo CAL1895V2-DONE
