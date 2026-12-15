#!/bin/bash
# Task 1927, project host: fetch the 30 exports of export1927.sh from yyz2-d30u08 (seed 42 first, sha256 against
# the box's SHA256SUMS), then the measures under fasth3-cpu: rows1927.py (S, F, F23, knit, mouth, luma) and the
# detail rows (h3_clip_measures.py first_frames against the start picture). fetch1923.sh's form.
#   ttp detach t1927-fetch --step none -- bash tt-project/t1927/fetch1927.sh
set -u
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1927/clips
Q=/mnt/raid/smarton/fasth3-d30u08/t1927/out/export
TTP=$R/tt-project/harness/bin/ttp
CPU=$R/tt-project/harness/bin/fasth3-cpu
PY=$R/python_env/bin/python
TOOLS=/home/smarton/fasth3/data/t1923/tools
PIC=/home/smarton/fasth3/data/t1927/in/home.png
cd $R || exit 2
mkdir -p $D
get() {
  local pat=$1 n
  for n in 1 2; do
    timeout 1500 $TTP copy -- rsync -a --partial-dir=.part -e "ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15" \
      --include "$pat" --include SHA256SUMS --exclude '*' yyz2-d30u08:$Q/ $D/ && return 0
    echo "fetch1927: try $n of $pat failed"
  done
  return 1
}
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "tail -n 40 /mnt/raid/smarton/fasth3-d30u08/t1927/export.log" > $D/export.log.tmp && mv $D/export.log.tmp $D/export.log
grep -q "export1927 ends at" $D/export.log || { echo "fetch1927: the export has not ended"; exit 75; }
for s in 42 43 44; do
  get "*-s$s-*.mp4" || exit 6
  $CPU $PY tt-project/t1927/rows1927.py $D | tail -n 1
done
n=$(ls $D/*-s4?-???.mp4 | wc -l)
(cd $D && sha256sum --quiet -c SHA256SUMS) || { echo "fetch1927: sha256 differs"; exit 6; }
echo "fetch1927 files $n, sha256 equal the box's"
[ "$n" = 30 ] || exit 6
$CPU $PY $TOOLS/h3_clip_measures.py first_frames --pic $PIC $D/*-s4?-???.mp4 > $D/first_frames.jsonl.tmp && mv $D/first_frames.jsonl.tmp $D/first_frames.jsonl
echo "fetch1927 detail rows $(wc -l < $D/first_frames.jsonl)"
echo "fetch1927 done at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
