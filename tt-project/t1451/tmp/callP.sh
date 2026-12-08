#!/bin/bash
# t1451 (run 5362, 16:50 PST 12-07): queue a pre-check of bh-glx-120-b05u08 (seconds, CPU only), idle in the user's own partition
# bh_wan_machines; its last pre-checks (11-27, 11-28) found no free hugepages. The a09u20 runs stay queued. Run name in tmp/chk2.run.
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/harness/bin/ttp; C=tt-project/harness/bin/fasth3-exabox-conn; X=tt-project/exabox/submit.sh
W=tt-project/worktrees/t764tip; N=bh-glx-120-b05u08; O=tt-project/t1451/tmp; F=/data/smarton/fasth3
sha=$(git -C $W rev-parse HEAD); [ -z "$(git -C $W status --short | head -1)" ] || { echo "STOP: $W is not clean"; exit 3; }
$T lock exabox -- $C ssh "cd $F/trees && echo WANT && cat .t764tip.want && echo BUILT && cat .t764tip.built; echo NODES; ls $F/nodes/ | tr '\n' ' '; echo" > $O/readP.txt 2>&1; rc=$?
echo "read rc=$rc"; [ $rc = 0 ] || { tail -c 400 $O/readP.txt; exit $rc; }
wc=$(sed -n '/^WANT$/,/^BUILT$/p' $O/readP.txt | grep -c -e "^commit=$sha$" -e '^patch=none$')
kw=$(sed -n '/^WANT$/,/^BUILT$/p' $O/readP.txt | grep '^build_key='); kb=$(sed -n '/^BUILT$/,/^NODES$/p' $O/readP.txt | grep '^build_key=')
[ "$wc" = 2 ] && [ -n "$kw" ] && [ "$kw" = "$kb" ] || { echo "STOP: remote tree t764tip is not the built, unchanged twin of $W (want lines $wc, $kw / $kb)"; exit 4; }
echo "t764tip: built and unchanged ($sha): its submit queues no build"
$X nodes $N > $O/nodes-beforeP.txt 2>&1; grep -E "$N" $O/nodes-beforeP.txt | cut -c1-300
grep -E "$N" $O/nodes-beforeP.txt | grep -qiE 'drain|down|reserved|maint|held|keep-off' && { echo "STOP: $N is drained, down, reserved or held"; exit 5; }
$X $W tt-project/exabox/jobs/node-check.sh --node $N --time 2 --name stage-check-b05u08 --wait-node 10 \
  --purpose "t1451 pre-check of $N, seconds, no device use: free hugepages, memory, chip count" > $O/chk-submitP.txt 2>&1; rc=$?
tail -8 $O/chk-submitP.txt | cut -c1-400; run=$(grep -oE 'stage-check-b05u08-[0-9]+T[0-9]+' $O/chk-submitP.txt | head -1)
[ -n "$run" ] && echo "$run" > $O/chk2.run
echo "pre-check submit rc=$rc run=$run"
