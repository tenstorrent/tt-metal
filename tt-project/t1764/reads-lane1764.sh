#!/bin/sh
# task 1764, on the lane (CPU only, called under the CPU lock at nice 19): the hiss read and the fair detail read.
#   reads-lane1764.sh hedgehog   the 12 clips of task 1757 (read only)
#   reads-lane1764.sh owl        this task's scene-2 clips
T=/mnt/raid/smarton/fasth3-c21u08; L=$T/t1764; PY=$T/venv/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
case ${1:?hedgehog or owl} in
  hedgehog) O=$T/t1757/out; A=t1757v13-served; B=t1757v12-served; SUB=256,464,176,176; STILL=1150,300,192,192
            PIC=$T/in/frames/ex4-first.png; [ -e $PIC ] || PIC=$T/t1757/in/frames/ex4-first.png ;;
  owl)      O=$L/out; A=t1764v13-served; B=t1764v12-served; SUB=404,296,176,176; STILL=600,8,384,112
            PIC=$L/frames/ow-first.png ;;
  *) echo "hedgehog or owl"; exit 2 ;;
esac
echo "READS $1 $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') load $(cut -d' ' -f1 /proc/loadavg) pic $PIC"
sha256sum $PIC | cut -c1-16
echo "HISS-START"
$PY -I $L/hiss1764.py $(ls $O/$A/$A-l*.mp4 $O/$B/$B-l*.mp4 2>/dev/null)
echo "DETAIL-START"
$PY -I $L/detail1764.py --pic $PIC --sub $SUB --still $STILL $(ls $O/$A/frames/$A-l*.yuv $O/$B/frames/$B-l*.yuv 2>/dev/null)
echo "READS-END $1 rc $?"
