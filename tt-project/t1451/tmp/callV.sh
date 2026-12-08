#!/bin/bash
# t1451 (run 5371, 17:30 PST 12-07): the pre-check of bh-glx-110-a09u20 failed (job 262870, 0 of 1412 hugepages free), so
# (1) cancel the smoke run that waited for its pass (it can never queue), (2) queue a pre-check (seconds, CPU only) of
# bh-glx-120-b04u08, idle in the user's own partition bh_wan_machines; its last pre-check (11-28) found no free
# hugepages. Run name in tmp/chk3.run.
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/harness/bin/ttp; C=tt-project/harness/bin/fasth3-exabox-conn; X=tt-project/exabox/submit.sh
W=tt-project/worktrees/t764tip; N=bh-glx-120-b04u08; O=tt-project/t1451/tmp; F=/data/smarton/fasth3
S=$(cat $O/stage.run); [ "$S" = stage-a09u20-1207T225943 ] || { echo "STOP: stage.run is '$S'"; exit 6; }
$X cancel $S > $O/stage-cancel.txt 2>&1; echo "cancel $S rc=$?"; tail -6 $O/stage-cancel.txt | cut -c1-200
sha=$(git -C $W rev-parse HEAD); [ -z "$(git -C $W status --short | head -1)" ] || { echo "STOP: $W is not clean"; exit 3; }
$T lock exabox -- $C ssh "cd $F/trees && echo WANT && cat .t764tip.want && echo BUILT && cat .t764tip.built; echo NODES; ls $F/nodes/ | tr '\n' ' '; echo; echo RUNRC; cat $F/runs/$S/run.rc 2>/dev/null; p=\$(cat $F/runs/$S/driver.pid 2>/dev/null); [ -n \"\$p\" ] && [ -d /proc/\$p ] && echo driver-alive || echo driver-gone; echo DU; du -sh $F/t1451 2>/dev/null; df -h /data | tail -1" > $O/readV.txt 2>&1; rc=$?
echo "read rc=$rc"; [ $rc = 0 ] || { tail -c 400 $O/readV.txt; exit $rc; }
sed -n '/^RUNRC$/,$p' $O/readV.txt | cut -c1-200
wc=$(sed -n '/^WANT$/,/^BUILT$/p' $O/readV.txt | grep -c -e "^commit=$sha$" -e '^patch=none$')
kw=$(sed -n '/^WANT$/,/^BUILT$/p' $O/readV.txt | grep '^build_key='); kb=$(sed -n '/^BUILT$/,/^NODES$/p' $O/readV.txt | grep '^build_key=')
[ "$wc" = 2 ] && [ -n "$kw" ] && [ "$kw" = "$kb" ] || { echo "STOP: remote tree t764tip is not the built, unchanged twin of $W (want lines $wc, $kw / $kb)"; exit 4; }
echo "t764tip: built and unchanged ($sha): its submit queues no build"
$X nodes $N > $O/nodes-beforeV.txt 2>&1; grep -E "$N" $O/nodes-beforeV.txt | cut -c1-300
grep -E "$N" $O/nodes-beforeV.txt | grep -qiE 'drain|down|reserved|maint|held|keep-off|health check|unknown|not in partition' && { echo "STOP: $N is drained, down, reserved, held or failed the cluster's health check"; exit 5; }
$X $W tt-project/exabox/jobs/node-check.sh --node $N --time 2 --name stage-check-b04u08 --wait-node 10 \
  --purpose "t1451 pre-check of $N, seconds, no device use: free hugepages, memory, chip count" > $O/chk-submitV.txt 2>&1; rc=$?
tail -8 $O/chk-submitV.txt | cut -c1-400; run=$(grep -oE 'stage-check-b04u08-[0-9]+T[0-9]+' $O/chk-submitV.txt | head -1)
[ -n "$run" ] && echo "$run" > $O/chk3.run
echo "pre-check submit rc=$rc run=$run"
