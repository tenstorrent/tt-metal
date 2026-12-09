#!/bin/bash
# t1672, project host side: his tree's weight cache on the lane must hold the files his tree read here at task 1474
# (the five leaves of /home/smarton/fasth3/data/t1642/dit_cache-a/minimax-h3). Job 1 was lost to that gap: the lane's
# own Flash leaf has no time_embedder files and its VAE layout folders carry a hash in their name, and stage1672.sh
# had linked the leaf folders after a `test -e` only.
# This makes t1672/dit on the lane a tree of its own: a link per file into the lane's cache where the lane has the
# file with the same size (and, for the transformer and both VAE leaves, the same sha256), a copy from here else.
# The lane's own cache is never written. CPU only: no lock, no device. More than 3 G to copy: nothing is copied,
# exit 3 (a different layout is a question, not a copy over this link).
# Usage: cachefix1672.sh      exit 0 with t1672/CACHE-OK on the lane, 3 too much to copy, 6 failed, 255 route down
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1672
A=yyz2-d30u08; F=/mnt/raid/smarton/fasth3-d30u08
REF=/home/smarton/fasth3/data/t1642/dit_cache-a/minimax-h3
W=/home/smarton/fasth3/data/t1672/cachefix
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
SHA_LEAVES="transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9 vae_decoder_t7_h16_w16_pxdenorm vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44"
LEAVES="audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 text_encoder $SHA_LEAVES"
say() { echo "cachefix1672 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
lane() { timeout ${T:-300} $SSH $A bash -s -- $F "$@" < $H/cachelane1672.sh; }
mkdir -p $W || exit 6
(cd $REF && find -L $LEAVES -type f -printf '%s %p\n' | LC_ALL=C sort -k2) > $W/dit-manifest.txt || exit 6
[ "$(wc -l < $W/dit-manifest.txt)" -ge 2000 ] || { say "the reference cache lists under 2000 files"; exit 6; }
timeout 60 $SSH $A "mkdir -p $F/t1672/in" || { say "the lane does not answer"; exit 255; }
timeout 120 rsync -t -e "$SSH" $W/dit-manifest.txt $A:$F/t1672/in/dit-manifest.txt || { say "manifest not sent"; exit 6; }
lane build > $W/build.log 2>&1 || { say "build failed: $(tail -n 2 $W/build.log | tr '\n' ' ')"; exit 6; }
say "$(tail -n 1 $W/build.log)"
timeout 60 rsync -t -e "$SSH" $A:$F/t1672/in/dit-missing.txt $W/dit-missing.txt || exit 6
# the check list: every file of the three leaves whose bytes his forwards and decode read, and every missing path
{ for l in $SHA_LEAVES; do awk -v l="$l/" 'index($2, l) == 1 {print $2}' $W/dit-manifest.txt; done; cat $W/dit-missing.txt; } \
  | LC_ALL=C sort -u > $W/dit-check.txt
if ! { [ -s $W/ref-sha.txt ] && awk '{print $2}' $W/ref-sha.txt | cmp -s - $W/dit-check.txt; }; then
  say "sha256 of $(wc -l < $W/dit-check.txt) reference files (one process, nice 19)"
  (cd $REF && $P/harness/bin/fasth3-cpu xargs -d '\n' -n 64 sha256sum < $W/dit-check.txt) | LC_ALL=C sort -k2 > $W/ref-sha.tmp \
    && [ "$(wc -l < $W/ref-sha.tmp)" = "$(wc -l < $W/dit-check.txt)" ] || { say "reference sha256 not whole"; exit 6; }
  mv $W/ref-sha.tmp $W/ref-sha.txt
fi
timeout 60 rsync -t -e "$SSH" $W/dit-check.txt $A:$F/t1672/in/dit-check.txt || exit 6
size() { awk 'NR == FNR {w[$1] = 1; next} ($2 in w) {s += $1} END {printf "%d\n", s}' $1 $W/dit-manifest.txt; }
for round in 1 2 3 4; do
  T=900 lane sha > $W/lane-sha.txt 2> $W/lane-sha.err || { say "lane sha256 failed: $(tail -n 1 $W/lane-sha.err)"; exit 6; }
  # bad: a check path whose lane sha256 is absent or differs from the reference's
  awk 'NR == FNR {s[$2] = $1; next} s[$2] != $1 {print $2}' $W/lane-sha.txt $W/ref-sha.txt > $W/dit-bad.txt
  n=$(wc -l < $W/dit-bad.txt); b=$(size $W/dit-bad.txt)
  say "round $round: $(wc -l < $W/lane-sha.txt) of $(wc -l < $W/dit-check.txt) check files read on the lane, $n to copy ($b bytes)"
  [ "$n" = 0 ] && break
  [ $round -lt 4 ] || { say "still $n files differ after three copies"; exit 6; }
  [ "$b" -le 3221225472 ] || { say "$n files ($b bytes) differ or are missing: over 3 G, nothing copied"; cp $W/dit-bad.txt $W/TOO-MUCH; exit 3; }
  [ $round -gt 1 ] || cp $W/dit-bad.txt $W/copied.txt
  timeout 60 rsync -t -e "$SSH" $W/dit-bad.txt $A:$F/t1672/in/dit-bad.txt && T=120 lane drop || { say "drop failed"; exit 6; }
  nice -n 19 timeout 1500 rsync -tL --partial --timeout=120 --files-from=$W/dit-bad.txt -e "$SSH" $REF/ $A:$F/t1672/dit.new/minimax-h3/ \
    > $W/rsync-$round.log 2>&1 || say "rsync round $round ended $? (the next round reads what arrived)"
done
T=300 lane swap > $W/swap.log 2>&1 || { say "swap failed: $(tail -n 1 $W/swap.log)"; exit 6; }
say "CACHE-OK: $(tail -n 1 $W/swap.log)"
[ ! -s $W/copied.txt ] || say "copied from the project host: $(wc -l < $W/copied.txt) files, $(size $W/copied.txt) bytes"
exit 0
