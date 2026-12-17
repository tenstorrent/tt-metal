#!/bin/bash
# Task 2028: the model-free delivery step after a sender ends. Waits for the marker file, sets box and commit in arms.tsv for
# the arms that came back from the yyz2-c21u08 lane (their tree file names 4f60c90b109a), runs deliver2028.py and posts the
# ROWS note and the obligation progress line for the arms named. It submits no job and reads no device.
# usage: after2028.sh <marker file> <note index, e.g. 2/n> "<arm names of this step>" [max wait s]
# exit: 0 delivered, 5 the deliver did not pass, 7 the marker did not come in time
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t2028; Q=/home/smarton/fasth3/data/t2028; TTP=$R/tt-project/harness/bin/ttp
H=/home/smarton/relayer-momo/mallow/harry
M=${1:?marker}; N=${2:?index}; NAMES=${3:?arm names}; MAX=${4:-7000}; t0=$(date +%s)
while [ ! -e "$M" ]; do
  [ $(( $(date +%s) - t0 )) -lt "$MAX" ] || { echo "after2028: $M not there after $MAX s"; exit 7; }
  sleep 20
done
cd $R || exit 6
ch=0
for p in d-lightx2v-4:lx4:lx e-hyperflow-8:hf8:hf h-flash-6:fl6:fl; do
  IFS=: read -r name arm dir <<< "$p"
  f=$Q/out/$dir/tree-$arm.txt
  { [ -e $f ] && [ "$(cut -d' ' -f1 $f)" = 4f60c90b109a ]; } || continue
  [ "$(awk -F'\t' -v n=$name '$1==n{print $5}' $T/arms.tsv)" = yyz2-c21u08 ] && continue
  awk -F'\t' -v OFS='\t' -v n=$name '$1==n{$5="yyz2-c21u08";$7="4f60c90b109a"}1' $T/arms.tsv > $T/arms.tsv.new && mv $T/arms.tsv.new $T/arms.tsv
  ch=1
done
[ $ch = 0 ] || $R/tt-project/harness/bin/tp-commit "tt-project: t2028 arms.tsv: the arms that ran on the yyz2-c21u08 lane (tree 4f60c90b109a)" tt-project/t2028/arms.tsv
LOG=$Q/deliver-$(TZ=America/Los_Angeles date +%H%M%S).log
timeout 600 python3 -I -B $T/deliver2028.py > $LOG 2>&1; rc=$?
tail -n 3 $LOG | cut -c1-300
have=$(grep -c -E "^[a-h]-" $H/ROWS.txt)
txt=
for n in $NAMES; do
  l=$(awk -v n=$n '$1==n{printf "%s %s, %s, %s, %s, %s, %s", $1, $2, $6, $7, $8, $9, $11}' $H/ROWS.txt)
  [ -n "$l" ] && txt="$txt | $l" || txt="$txt | $n: no row yet"
done
NOW="$(TZ=America/Los_Angeles date +%H:%M) PST"
$TTP note "ROWS mallow harry ($N) $NOW: $have of 8 arms + Harry's Fal reference in $H/ (mp4, raw wav, ROWS.txt, INDEX.txt; deliver exit $rc). side/mid dB (whole), LUFS, peak dBFS, full-scale samples, noise floor dBFS, line words heard${txt}" > /dev/null 2>&1 || true
$TTP obligation progress o1099 "$NOW: $have of 8 arms of the mallow set on Harry's clip delivered with rows in $H/ (step $N: $NAMES)" > /dev/null 2>&1 || true
echo "after2028: step $N: $have of 8 arms, deliver exit $rc"
[ $rc = 0 ] || exit 5
exit 0
