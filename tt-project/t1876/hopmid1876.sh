#!/bin/bash
# hopmid1876.sh: push the device rows of blocks 6-19 of job 152 (already on blx04) to yyz2-d26u08 in two small
# copies, ahead of the 225 MB push that waits for the copy lane's bulk turn. rsync skips them there later.
S=/home/smarton/fasth3/data/lightx2v-block-read/sub/dev-f1-ptext/
D=yyz2-d26u08:/home/smarton/fasth3-t1876/sub-dev-f1-ptext/
CP() { timeout 1500 ttp copy -- rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$@"; }
CP --include='block0[6-9].pt' --include='block1[0-2].pt' --exclude='*' $S $D; a=$?
echo "[hopmid1876 $(TZ=America/Los_Angeles date +%H:%M:%S) PST] blocks 06-12 rc $a"
CP --include='block1[3-9].pt' --exclude='*' $S $D; b=$?
echo "[hopmid1876 $(TZ=America/Los_Angeles date +%H:%M:%S) PST] blocks 13-19 rc $b"
[ $a = 0 ] && [ $b = 0 ]
