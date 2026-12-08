#!/bin/bash
# m2-1465.sh (run 5515): the host-mix job again after job 005 (chain m1) failed in the audio decode at the frame-count
# change. One chain on blx04's broker (label flashm1, so arm D of P1 kept by job 005 is reused), then the CPU post.
# Writes t1465/post-m2.done "<chain rc> <post rc>". Holds no device itself.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1465
export PORT_SHA=ddc859a8060ce242068819d82414155ab47a401f
PLAN=hostmix,hex4s-n243-f8-e-s44-hm,hex4s-n107-f8-a-s44-hm,devmix,hex4s-n107-f8-a-s44,hmos-n243-f8-t-s44,hostmix,hmos-n243-f8-t-s44-hm
rm -f $D/post-m2.done
bash $D/chain1465.sh m2 flashm1 "$PLAN" - 2 < /dev/null >> $D/m2.wrap.log 2>&1
rc=$(cat $D/m2.done 2>/dev/null || echo none)
bash $D/postm1465.sh flashm1 < /dev/null >> $D/m2.wrap.log 2>&1; prc=$?
echo "$rc $prc" > $D/post-m2.done.tmp && mv -f $D/post-m2.done.tmp $D/post-m2.done
