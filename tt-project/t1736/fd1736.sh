#!/usr/bin/env bash
# task 1736, project host: the order of the 00:22 PST update (message id 5154). The first-forward-dense arm (D, sol5d1)
# first: job f on first+last seeds 44, 42, 43 with stock in the same job, its rule table against stock from the same
# noise; then the all-6 arm's first+last table (job e's clips), the pairs, the scoring clips (raw, by rawget: the other
# videos stay on the lane) and VBench of D on text and first+last and of the all-6 arm on first+last (fasth3-score only).
# Run detached; markers FD1736_<STEP>. A run again resumes: a re-sent job renders only missing clips, the rows jobs
# adopt, fasth3-score skips scored clips.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/t1736; D=/home/smarton/fasth3/data/flash-sol
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; BOX=yyz2-d35u02; RD=/mnt/raid/smarton/fasth3-d35u02/t1736
FL=ex4s-n243-f6-e; TX=mos-n243-f6-t
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') fd1736: $*"; }
cd /home/smarton/fasth3/tt-metal || exit 2
mkdir -p $D/post/vb $D/post/vbclips
touch $D/rows1700/NOVID          # tables first: a rows job leaves its videos on the lane
rc=75; for try in 1 2 3; do
  bash $T/send1736.sh f 570 stock=w$FL-s44-r4,$FL-s44-r4 sol5d1=w$FL-s44-r4,$FL-s44,$FL-s42,$FL-s43 > $D/post/fd-job-f-$try.out 2>&1; rc=$?
  [ $rc -eq 75 ] || break
done; say "FD1736_JOB_F rc=$rc"
if [ $rc -eq 0 ]; then
  bash $T/fetch1736.sh stock sol5d1 > $D/post/fd-fetch-f.out 2>&1; say "FD1736_FETCH_F rc=$?"
  python3 -I $T/rows1736.py > $D/post/after-rows-f.txt 2>&1; say "FD1736_SECONDS_F rc=$?"
  PIC1736_NOVB=1 bash $T/pic1736.sh sol5d1 $FL > $D/post/fd-pic-sol5d1-fl.out 2>&1; r=$?
  say "FD1736_TABLE_D_FL rc=$r: $(grep -m1 'PIC1736_RULE' $D/post/fd-pic-sol5d1-fl.out | cut -c1-220)"
else say "FD1736_TABLE_D_FL rc=$rc: no job f, no table"; fi
PIC1736_NOVB=1 bash $T/pic1736.sh sol6 $FL > $D/post/fl-pic-sol6-fl.out 2>&1; r=$?
say "FD1736_TABLE_S_FL rc=$r: $(grep -m1 'PIC1736_RULE' $D/post/fl-pic-sol6-fl.out | cut -c1-220)"
rm -f $D/rows1700/NOVID
for s in 44 42 43; do $P/harness/bin/fasth3-cpu bash $T/pairfl1736.sh sol5d1 $FL $s "Sol, first forward dense, tau 1.25" pair-A-stock-vs-D-sol-first-dense-first-last-s$s > $D/post/fd-pair-D-$s.out 2>&1; say "pair D first+last s$s rc=$?"; done
for s in 42 43; do $P/harness/bin/fasth3-cpu bash $T/pairfl1736.sh sol6 $FL $s "Sol on all 6 forwards, tau 1.25" pair-A-stock-vs-S-sol-all-6-first-last-s$s > $D/post/fl-pair-$s.out 2>&1; say "pair S first+last s$s rc=$?"; done
python3 -I $T/look1736.py > $D/post/fd-look.out 2>&1; say "FD1736_LOOK rc=$?: $(tail -n 1 $D/post/fd-look.out | cut -c1-160)"
for w in "D-sol-first-dense first-last" "S-sol-all-6 first-last" "D-sol-first-dense text"; do
  $P/harness/bin/fasth3-cpu $PY -I $T/where1736.py $w > "$D/post/fd-where-${w// /-}.out" 2>&1; say "where $w rc=$?"; done
say "FD1736_FL_END"
rawget() {   # <arm> <mos|ex4s>: the scoring clips of both arms, seeds 42-44, from the lane's pair folder
  local pair=fl1736-$1-vs-fl1736-stock i; mkdir -p $D/post/$pair/clips
  for i in 1 2 3 4 5; do
    $P/harness/bin/ttp lock --shared $BOX -- timeout 280 nice -n 19 rsync -aL --partial-dir=.part --rsync-path="nice -n 19 rsync" \
      -e "ssh -o BatchMode=yes -o ConnectTimeout=15" --include="*-$2-n243-f?-?-s4[234]-raw.mp4" --exclude='*' \
      $BOX:$RD/data/post/$pair/clips/ $D/post/$pair/clips/ >> $D/post/fd-rawget.out 2>&1 && return 0
    sleep 20
  done; return 1
}
L=$D/post/vb/vb-list-fd1736.txt; : > $L.fast; : > $L.ms
vbl() {      # <arm> <case>: its rows, tags as pic1736.sh writes them (a scored clip is skipped)
  local arm=fl1736-$1 k pair sfx lab s src n
  k=$(echo "$2" | sed -E "s/-f[468]-/-fx-/"); pair=$arm-vs-fl1736-stock; sfx=; [ "$2" = $TX ] || sfx=-$2
  for lab in fl1736-stock $arm; do for s in 44 42 43; do
    src=$D/post/$pair/clips/$lab-$k-s$s-raw.mp4
    [ -s "$src" ] || { say "no scoring clip for $lab $2 seed $s"; continue; }
    n=$(basename "$src"); cp -p "$src" "$D/post/vbclips/$n"
    echo "$D/post/vbclips/$n $lab$sfx-s$s-fast subject_consistency,background_consistency,imaging_quality $D/post/vb/$lab$sfx-s$s-fast.log" >> $L.fast
    echo "$D/post/vbclips/$n $lab$sfx-s$s-ms motion_smoothness $D/post/vb/$lab$sfx-s$s-ms.log" >> $L.ms
  done; done
}
rawget sol5d1 ex4s; say "rawget D first+last rc=$?"; vbl sol5d1 $FL
rawget sol5d1 mos; say "rawget D text rc=$?"; vbl sol5d1 $TX
rawget sol6 ex4s; say "rawget S first+last rc=$?"; vbl sol6 $FL
sort -u $L.fast > $L.tmp; sort -u $L.ms >> $L.tmp; awk '!seen[$2]++' $L.tmp > $L; rm -f $L.tmp $L.fast $L.ms
say "FD1736_VBLIST rows=$(wc -l < $L)"
$P/harness/bin/fasth3-score --list $L > $D/post/fd-vb.out 2>&1; say "FD1736_VB rc=$?, logs with a VB line: $(grep -l '^VB ' $(awk '{print $4}' $L) 2> /dev/null | wc -l) of $(wc -l < $L)"
say "FD1736_END rc=0"
