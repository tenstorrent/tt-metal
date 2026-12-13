#!/bin/bash
# jobx4s1740.sh (copy of xdec/jobx1740.sh for folder xdec4s and the 4 s clip of the swap job): task 1740's cross-decode on the host CPUs of yyz2-c31u02 (no chip access): the kept rows of our device
# clip lxs-ex4s-n243-f4-a-s44 (LightX2V 4, seed 44, 243 frames, 12-07 tree) decoded with the authors' VAE in fp32
# (xdec1740.py). Started detached from xdec/bin as `bash jobx1740.sh` by gox1740.sh. It writes only under
# /mnt/raid/smarton/fasth3-t1740/xdec. Task 1659's folder (venv, the VAE) is read only. nice 19, CPUs 40-63, 24 threads.
# It signals no process but its own decode: `touch stop` in xdec/ ends it. Exits: 0 done (out/DONE), 75 stop file.
set -u
X=$(cd "$(dirname "$0")/.." && pwd)
case $X in /mnt/raid/smarton/fasth3-t1740/xdec4s) ;; *) echo "jobx1740: wrong folder $X"; exit 2 ;; esac
[ "$(hostname -s)" = bh-glx-803-c31u02 ] || { echo "jobx1740: wrong host $(hostname -s)"; exit 2; }
T=/mnt/raid/smarton/fasth3-t1740
S=/mnt/raid/smarton/fasth3-t1659/cpubf16  # task 1659's: read only
CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}; FLOOR_GB=${FLOOR_GB:-40}
cd "$X" || exit 2
mkdir -p out home
exec >> job.log 2>&1 < /dev/null
say() { echo "[jobx1740 $(date -u +%FT%TZ)] $*"; }
st() { echo "$1" > state.tmp && mv state.tmp state; }
end() { st "$2"; say "$3"; exit "$1"; }
exec 9> job.lock
flock -n 9 || { say "another jobx1740 holds job.lock: this one leaves"; exit 0; }
[ -e out/DONE ] && end 0 done "the decode is kept already (out/DONE)"
[ -e stop ] && end 75 "failed (stop file)" "the stop file is here: leaving"
sha256sum -c --quiet MANIFEST.sha256 > manifest.log 2>&1 || end 3 "failed (a staged file differs)" "STOP: a staged file differs: $(head -n 1 manifest.log | cut -c1-120)"
[ -e $T/out/DONE ] && [ -e $T/out/forward03.pt ] && [ -e $T/out/final-latents.pt ] || end 3 "failed (no reference)" "STOP: the reference's files are not in $T/out"
[ -e $S/dl-minimax-h3/vae/config.json ] || end 3 "failed (no VAE)" "STOP: $S/dl-minimax-h3/vae is missing"
PY=$T/lnk/venv/bin/python; [ -x $PY ] || PY=$S/venv/bin/python
avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
[ "${avail:-0}" -ge 100 ] || end 6 "failed (memory)" "STOP: $avail GB of memory available, under 100: not starting"
say "start: cross-decode of in/t1740lx-served-lex4s-n107-f4-a-s44.rows.npy, $THREADS threads on CPUs $CPUS, $avail GB available, load $(cut -d' ' -f1-3 /proc/loadavg)"
st running
nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$X/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  HF_HUB_OFFLINE=1 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $PY -I -B $X/bin/xdec1740.py --vae $S/dl-minimax-h3/vae --ref $T/out \
  --rows $X/in/t1740lx-served-lex4s-n107-f4-a-s44.rows.npy --out $X/out --threads $THREADS --keep 107 > out/xdec.log 2>&1 &
child=$!
echo $child > out/pid
(  # the memory floor and the stop file end our own decode only, by its pid
  while [ -d /proc/$child ]; do
    a=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
    if [ "${a:-999}" -lt "$FLOOR_GB" ]; then say "STOP: $a GB of memory available, under $FLOOR_GB: ending our decode (pid $child)"; kill $child; break; fi
    if [ -e stop ]; then say "the stop file is here: ending our decode (pid $child)"; kill $child; break; fi
    sleep 20
  done
) &
wait $child; rc=$?
rm -f out/pid
[ -e stop ] && end 75 "failed (stop file)" "xdec1740.py left for the stop file"
[ $rc = 0 ] && [ -e out/DONE ] && end 0 done "done: $(ls out/frames | wc -l) frames, $(du -s --block-size=1M out/frames-keep.tar | cut -f1) MB in frames-keep.tar"
[ $rc = 0 ] && rc=1
end $rc "failed (xdec1740.py ended with $rc)" "STOP: xdec1740.py ended with $rc: $(tail -n 2 out/xdec.log | tr '\n' ' ' | cut -c1-300)"
