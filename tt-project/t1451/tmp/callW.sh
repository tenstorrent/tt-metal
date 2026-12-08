#!/bin/bash
# t1451 (run 5378, 17:55 PST 12-07), the coordinator's steps 0 and 1 of 17:45 PST: (a) the pre-check of
# bh-glx-110-a09u20 again (other jobs ran there since 17:12 PST), with the node-check.sh of commit 45ef0b177a68 (chips
# and host memory; hugepages no condition); (b) the staging batch with the smoke clips behind it: its driver on the
# login node queues the build and the device job with plain sbatch as soon as nodes/<node>.fit exists.
# Run names in tmp/chk.run and tmp/stage.run (the probe reads them).
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/harness/bin/ttp; C=tt-project/harness/bin/fasth3-exabox-conn; X=tt-project/exabox/submit.sh
W=tt-project/worktrees/t764tip; W1=tt-project/worktrees/t1451; N=bh-glx-110-a09u20; O=tt-project/t1451/tmp; F=/data/smarton/fasth3
D=/home/smarton/fasth3/data/t1422
sha=$(git -C $W rev-parse HEAD); [ -z "$(git -C $W status --short | head -1)" ] || { echo "STOP: $W is not clean"; exit 3; }
s1=$(git -C $W1 rev-parse HEAD); [ "$s1" = 9ef37adb150f7e27122c226bc8b5f9fa4fc021d4 ] && [ -z "$(git -C $W1 status --short | head -1)" ] || { echo "STOP: $W1 is at $s1 or not clean"; exit 3; }
for f in tt-project/t1451/drive_t1451.py $D/cases.json $D/frames/ex4-first.png $D/frames/ex4-last.png; do [ -r $f ] || { echo "STOP: no $f"; exit 3; }; done
grep -E "^$N:" $O/nodesC.txt | cut -c1-200
grep -E "^$N:" $O/nodesC.txt | grep -qiE 'drain|down|reserved|maint|held|keep-off|health check|unknown|not in partition' && { echo "STOP: $N is drained, down, reserved, held or failed the cluster's health check"; exit 5; }
$T lock exabox -- $C ssh "cd $F/trees && echo WANT && cat .t764tip.want && echo BUILT && cat .t764tip.built; echo STATE; sinfo -h -N -n $N -o '%N %T %E' | sort -u; squeue -h -w $N -o '%i %u %T %M %l %j' | cut -c1-90; echo FILES; ls -l --time-style=+%FT%T $F/nodes/ | grep a09u20; echo END" > $O/readW.txt 2>&1; rc=$?
echo "read rc=$rc"; [ $rc = 0 ] || { tail -c 400 $O/readW.txt; exit $rc; }
sed -n '/^STATE$/,$p' $O/readW.txt | cut -c1-200
wc=$(sed -n '/^WANT$/,/^BUILT$/p' $O/readW.txt | grep -c -e "^commit=$sha$" -e '^patch=none$')
kw=$(sed -n '/^WANT$/,/^BUILT$/p' $O/readW.txt | grep '^build_key='); kb=$(sed -n '/^BUILT$/,/^STATE$/p' $O/readW.txt | grep '^build_key=')
[ "$wc" = 2 ] && [ -n "$kw" ] && [ "$kw" = "$kb" ] || { echo "STOP: remote tree t764tip is not the built, unchanged twin of $W (want lines $wc, $kw / $kb)"; exit 4; }
sed -n '/^STATE$/,/^FILES$/p' $O/readW.txt | grep -E "^$N " | grep -qiE 'drain|down|reserved|maint|fail|unk' && { echo "STOP: $N state"; exit 5; }
echo "t764tip: built and unchanged ($sha): its submit queues no build"
$X $W tt-project/exabox/jobs/node-check.sh --node $N --time 2 --name stage-check-a09u20 --wait-node 10 \
  --purpose "t1451 pre-check of $N, seconds, no device use: every chip read, host memory" > $O/chk-submitW.txt 2>&1; rc=$?
tail -8 $O/chk-submitW.txt | cut -c1-400; run=$(grep -oE 'stage-check-a09u20-[0-9]+T[0-9]+' $O/chk-submitW.txt | head -1)
echo "pre-check submit rc=$rc run=$run"
[ -n "$run" ] || { echo "STOP: no pre-check run"; exit 7; }
echo "$run" > $O/chk.run
$X $W1 tt-project/t1451/exa-smoke1451.sh --node $N --time 30 --repeat 4 --share-build \
  --wait-node 600 --name stage-a09u20 --with tt-project/t1451/drive_t1451.py --with $D/cases.json \
  --with $D/frames/ex4-first.png --with $D/frames/ex4-last.png \
  --purpose "t1451 staging batch and smoke: ErosMax v1.0 low-step, hedgehog first+last 10 s, 2 clips matched against blx04 job 454" \
  > $O/stage-submitW.txt 2>&1; rc=$?
tail -8 $O/stage-submitW.txt | cut -c1-400
run=$(sed -n 's/^run=//p' $O/stage-submitW.txt | tail -n 1); [ -n "$run" ] || run=$(grep -oE 'stage-a09u20-[0-9]+T[0-9]+' $O/stage-submitW.txt | head -1)
echo "stage submit rc=$rc run=$run"
[ -z "$run" ] || echo "$run" > $O/stage.run
