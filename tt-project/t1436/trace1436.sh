#!/bin/bash
# task 1436, on blx04, CPU only (fasth3-cpu: 4 threads, nice 19): the background trace of the old Eros clips, seeds 44 and 42.
# The CPU clip of the authors' code (task 1417, our start noise) against the device arms of task 1424 from the same noise:
# S as served, O speed defaults off, T1115 the 11-15 tree, sdpa2 attention matmul at HiFi2, K0 prompt keyframes off.
# Output: /home/smarton/fasth3/data/t1436/trace/trace-s<seed>.txt (one JSON line a clip, then the table), diff-s<seed>.png.
set -u
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1436; D=/home/smarton/fasth3/data/t1436; O=$D/trace
C=/home/smarton/fasth3/private/blur-olderos/regress/clips; P=/home/smarton/fasth3/data/t1417/bf
mkdir -p "$O" "$D/home"
rc=0
for s in ${*:-44 42}; do
  env -i PATH=/usr/bin:/bin HOME="$D/home" LANG=C.UTF-8 TTP_TASK_ID=1436 TT_VISIBLE_DEVICES="${TT_VISIBLE_DEVICES-}" \
    TTP_NO_DEVICE="${TTP_NO_DEVICE-1}" TTP_DEVICE_MASK="${TTP_DEVICE_MASK-}" \
    $R/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I $T/trace1436.py "$O" s$s \
    CPU=$P/ex4-s$s-f107-served4-olderos/ex4-s$s-f107-served4-olderos.mp4 S=$C/S-ex4-4-srv-s$s.mp4 O=$C/O-ex4-4-srv-s$s.mp4 \
    T1115=$C/T1115-ex4-4-srv-s$s.mp4 sdpa2=$C/sdpa2-ex4-4-srv-s$s.mp4 K0=$C/S-ex4-4-tx-s$s.mp4 > "$O/trace-s$s.txt.new" 2> "$O/trace-s$s.err" \
    && mv "$O/trace-s$s.txt.new" "$O/trace-s$s.txt" || { rc=1; echo "seed $s failed: $(tail -n 2 "$O/trace-s$s.err" | tr '\n' ' ')"; }
  grep '^#' "$O/trace-s$s.txt" 2>/dev/null
done
exit $rc
