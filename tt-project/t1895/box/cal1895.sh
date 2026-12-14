#!/bin/bash
# cal1895.sh: task 1895's calibration on yyz2-d30u08's host CPUs (no device, no model): the dense control clip of
# task 1882 (lossless frames + sound, and the mp4 its job delivered) encoded three times with the tree's exporter
# and analysed three times per encode. Writes only under t1895/cal. Start at nice 19.
set -u
B=/mnt/raid/smarton/fasth3-d30u08
T=$B/t1895
O=$T/cal
PY="$B/venv/bin/python -I"
TREE=$B/t1847/tree-bd5ff4ccf50e
C=$B/t1882/out/t1882af-served
CLIP=t1882af-served-ex4s-n243-f6-e-s42-d5
mkdir -p "$O"
cd "$O" || exit 1
{
    echo "start $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg) tree $(cat $TREE/COMMIT)"
    sha256sum "$T/acc1895.py" "$T/enc1895.py" "$TREE/models/tt_dit/utils/video.py" "$C/frames/$CLIP.yuv" \
        "$C/frames/$CLIP.audio.npy" "$C/$CLIP.mp4"
    for i in 1 2 3; do
        env -u LTX_EXPORT_PRESET -u LTX_EXPORT_CRF -u LTX_EXPORT_LOSSLESS $PY "$T/enc1895.py" "$TREE" \
            "$C/frames/$CLIP.yuv" "$C/frames/$CLIP.audio.npy" "$O/enc$i.mp4" || echo "ENCODE $i FAILED rc $?"
    done
    sha256sum "$O"/enc[123].mp4
    $PY "$T/acc1895.py" hash "$C/frames/$CLIP.yuv" "$C/$CLIP.mp4" "$O"/enc[123].mp4 | tee "$O/hash.txt"
    # analysis three times on identical bytes: the job's own delivered mp4 (runs a1..a3), then each new encode once
    for i in 1 2 3; do
        $PY "$T/acc1895.py" single "$C/frames/$CLIP.yuv" "$C/$CLIP.mp4" "$O/job-a$i.json" || echo "ANALYSIS a$i FAILED rc $?"
    done
    for i in 1 2 3; do
        $PY "$T/acc1895.py" single "$C/frames/$CLIP.yuv" "$O/enc$i.mp4" "$O/enc$i.json" || echo "ANALYSIS enc$i FAILED rc $?"
    done
    sha256sum "$O"/job-a[123].json "$O"/enc[123].json
    echo "end $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)"
    echo CAL1895-DONE
} > "$O/cal.log" 2>&1
