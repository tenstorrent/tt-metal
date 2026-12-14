#!/bin/bash
# tt-project/t1870/stage1870p.sh: builds the device kit of task 1870's bound D and R pair in
# /home/smarton/fasth3/data/t1870/kit-p (the driver, its parent driver and the base driver, the arm script, the
# prepared voice rows of task 1896, DEV.sha256), copies it to yyz2-d30u08:<lane>/t1870/p (nothing is deleted there)
# and checks the sums on the box. No device is opened and no job is sent. Ends with the line
# `STAGED <first 16 of the sha256 of DEV.sha256>`. Any failure: one line that says what, and a code that is not 0
# (3 the kit, 75 no route, 4 the copy or the sums on the box).
# shellcheck disable=SC2086,SC2029 # $SSH is a command with its options; $Q is expanded on this side on purpose
set -euo pipefail
trap 'echo "stage1870p: FAILED: rc $? at line $LINENO: $BASH_COMMAND"' ERR
cd /home/smarton/fasth3/tt-metal
BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1870/p
P=/home/smarton/fasth3/data/t1896
KP=/home/smarton/fasth3/data/t1870
K=$KP/kit-p
SSH="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15"
RS="ssh -o BatchMode=yes -o ConnectTimeout=20"
BIN=(tt-project/t1870/drive1870p.py tt-project/t1870/arm1870p.sh tt-project/t1896/drive1896.py
  tt-project/t1842/drive1842.py)
ROWS=("$P/prep/R.npy" "$P/prep/D.npy" "$P/prep/D32.npy")
die() { # die <what> <code>
  echo "stage1870p: $1"
  exit "$2"
}
for f in "${BIN[@]}" "${ROWS[@]}"; do
  [ -s "$f" ] || die "missing or empty: $f: nothing built, nothing copied" 3
done
bash -n tt-project/t1870/arm1870p.sh || die "arm1870p.sh does not parse: nothing built, nothing copied" 3
[ "$($SSH $BOX hostname -s)" = bh-glx-803-d30u08 ] || die "no route to $BOX: nothing built, nothing copied" 75
rm -rf "$K"
mkdir -p "$K/bin" "$K/in"
cp "${BIN[@]}" "$K/bin/"
cp "${ROWS[@]}" "$K/in/"
(cd "$K" && find bin in -type f | sort | xargs sha256sum > DEV.sha256)
n=$(wc -l < "$K/DEV.sha256")
[ "$n" = 7 ] || die "the kit has $n files, 7 wanted: nothing copied" 3
bytes=$(du -sb "$K" | cut -f1)
[ "$bytes" -le $((50 * 1024 * 1024)) ] || die "the kit is $bytes bytes, over 50 MB: nothing copied" 3
want=$(sha256sum < "$K/DEV.sha256" | cut -c1-16)
echo "kit: $n files, $bytes bytes, DEV.sha256 $want"
$SSH $BOX "test -d $T/t1870 && grep -qx TT_METAL_HOME=$T/build-a29b7b89691c $T/t1870/job.env" || die "no $T/t1870/job.env with the build on $BOX: nothing copied" 4
$SSH $BOX "mkdir -p $Q" || die "mkdir -p $Q on $BOX failed: nothing copied" 4
timeout 280 ttp copy -- rsync -a --partial --timeout=120 -e "$RS" "$K/" "$BOX:$Q/" || die "the copy to $BOX:$Q failed (rc $?)" 4
echo "kit copied"
$SSH $BOX "cd $Q && sha256sum -c --quiet DEV.sha256" || die "the kit on the box differs from its DEV.sha256" 4
got=$($SSH $BOX "sha256sum < $Q/DEV.sha256" | cut -c1-16) || die "DEV.sha256 on the box cannot be read" 4
[ "$got" = "$want" ] || die "DEV.sha256 on the box ($got) is not the kit's ($want)" 4
echo "STAGED $got"
