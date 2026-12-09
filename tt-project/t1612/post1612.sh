#!/bin/bash
# Task 1612 (run 6165): the rest of the lossless frames across from the two lanes as lossless x264 (lane1612.py:
# 3.7 s and 100 MB a clip instead of 376 MB at 1 to 1.7 MB/s), PSNR on the lane hosts' CPUs, then on blx04 the
# measures of task 1605 (measure1612.py measure, its children through fasth3-cpu) and VBench through fasth3-score.
# No device. A rerun skips what exists. Ends with POST_DONE (exit 0) or POST_FAIL (exit 1).
#   ttp detach post1612 --idle-ok "waits on lane transfers and the scoring host" -- bash tt-project/t1612/post1612.sh
set -u
R=/home/smarton/fasth3/tt-metal
H=$R/tt-project/t1612
D=/home/smarton/fasth3/data
M=$D/t1612/measure
PY=$R/python_env/bin/python
CPU=$R/tt-project/harness/bin/fasth3-cpu
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
HFS=$(for s in 42 43; do for a in "" -l -a; do echo t1612-hf-hex4s-n243-f8-a-s$s$a; done; done
      for s in 42 44; do for a in "" -l -a; do echo t1612-hf-hmos-n243-f8-t-s$s$a; done; done)
FLS=$(for s in 42 43 44 44-l; do echo t1612-flash-ex4s-n243-f6-a-s$s; done
      for s in 42 44; do for a in "" -r -d; do echo t1612-flash-mos-n243-f6-t-s$s$a; done; done
      echo t1612-flash-mos-n243-f6-t-s44-l)
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

lane() { # <alias> <lane folder> <label> <local out folder> <stems>: pack, psnr there, fetch, unpack here
    local box=$1 T=$2 L=$3 out=$4 need="" s try
    shift 4
    for s in "$@"; do [ "$(stat -c %s "$out/frames/$s.yuv" 2>/dev/null)" = 376233984 ] || need="$need $s"; done
    local env="cd $T/tmp/m1612 && export PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp OMP_NUM_THREADS=4 &&"
    $SSH "$box" "mkdir -p $T/tmp/m1612" && rsync -a -e "$SSH" "$H/lane1612.py" "$H/measure1612.py" "$box:$T/tmp/m1612/" \
        || { say "$box: copy of the scripts failed"; return 1; }
    timeout 900 $SSH "$box" "$env HF1612_DIR=$T/out/t1612-hf FL1612_DIR=$T/out/t1612-flash ROOT1612=$T/tmp/m1612/out \
        nice -n 19 $T/venv/bin/python -I measure1612.py psnr" > "$M/psnr-$box.log" 2>&1 &
    local psnr=$!
    if [ -n "$need" ]; then
        timeout 900 $SSH "$box" "$env nice -n 19 $T/venv/bin/python -I lane1612.py pack $T/out/$L/frames $T/out/$L/ll $need" 2>&1 | sed "s/^/$box: /"
        mkdir -p "$out/ll" "$out/frames"
        for try in 1 2 3 4; do
            nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" \
                --include='t1612-*.mkv' --include='t1612-*.sha256' --exclude='*' "$box:$T/out/$L/ll/" "$out/ll/" && break
            say "$box: rsync of $L/ll rc=$? (try $try)"
            sleep 20
        done
        say "$box: $(ls "$out/ll" | grep -c '\.mkv$') packed clips here, $(du -sm "$out/ll" | cut -f1) MB"
        "$CPU" "$PY" -I "$H/lane1612.py" unpack "$out/ll" "$out/frames" $need 2>&1 | sed "s/^/$box: /"
    fi
    wait $psnr
    say "$box: psnr rc=$? $(tail -1 "$M/psnr-$box.log")"
    rsync -a -e "$SSH" "$box:$T/tmp/m1612/out/psnr.json" "$M/psnr-$box.json" || say "$box: no psnr.json"
}

mkdir -p "$M"
say "POST_START"
lane yyz2-d30u08 /mnt/raid/smarton/fasth3-d30u08 t1612-hf "$D/t1612-d30/out/t1612-hf" $HFS &
lane yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08 t1612-flash "$D/t1612/out/t1612-flash" $FLS &
wait
miss=0
for s in $HFS; do [ "$(stat -c %s "$D/t1612-d30/out/t1612-hf/frames/$s.yuv" 2>/dev/null)" = 376233984 ] || { say "MISSING $s"; miss=$((miss + 1)); }; done
for s in $FLS; do [ "$(stat -c %s "$D/t1612/out/t1612-flash/frames/$s.yuv" 2>/dev/null)" = 376233984 ] || { say "MISSING $s"; miss=$((miss + 1)); }; done
say "FRAMES_HERE missing=$miss"

nice -n 19 "$PY" "$H/measure1612.py" measure > "$M/measure.log" 2>&1 &
mpid=$!
while kill -0 $mpid 2>/dev/null && ! grep -q '^VBLIST' "$M/measure.log"; do sleep 10; done
say "$(grep -c '^ROW' "$M/measure.log") rows, $(wc -l < "$M/vb.list" 2>/dev/null) clips to score"
"$R/tt-project/harness/bin/fasth3-score" --list "$M/vb.list" > "$M/score.log" 2>&1
say "SCORE rc=$? $(tail -1 "$M/score.log" | cut -c1-200)"
wait $mpid
mrc=$?
say "MEASURE rc=$mrc $(tail -1 "$M/measure.log" | cut -c1-200)"

"$PY" -I - "$M" <<'EOF'
import json, sys
from pathlib import Path
m, out = Path(sys.argv[1]), {}
for box in ("yyz2-c21u08", "yyz2-d30u08"):  # Flash rows of the quiet lane beside those of yyz2-c21u08, under their own key
    f = m / ("psnr-%s.json" % box)
    for k, v in (json.loads(f.read_text()) if f.exists() else {}).items():
        out[k if k not in out else k + "@" + box] = dict(v, box=box)
(m / "psnr.json").write_text(json.dumps(out, indent=1))
print("PSNR_MERGED", len(out))
EOF
if [ $miss = 0 ] && [ $mrc = 0 ] && grep -q '^MEASURE1612_DONE' "$M/measure.log"; then say "POST_DONE"; exit 0; fi
say "POST_FAIL missing=$miss measure rc=$mrc"
exit 1
