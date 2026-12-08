#!/bin/bash
# t1516 step 4 (12-08): one guarded submit to one node of partition bh_wan_machines that sinfo shows exactly idle right
# now, with --node, so our job displaces nobody. The toolkit's submit (fh_guard, fh_no_preempt) refuses with exit 75
# if the node cannot take the job at once.
#   call1516.sh <node> check   the seconds-long CPU-only pre-check batch (every chip reads, host memory fine);
#                              run name -> tmp/t1516/chk.run, submit output -> tmp/t1516/chk-submit.txt
#   call1516.sh <node> stage   the staging batch with the two smoke clips of task 1451's lane, jobs of at most 30 min;
#                              run name -> tmp/t1516/stage.run, submit output -> tmp/t1516/stage-submit.txt
# Exit 0: submitted. 75: the node is not exactly idle or has a job: nothing submitted. 3, 4, 5: a set-up check failed.
# 7: the submit ended without a clear run name: resolve by hand.
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/harness/bin/ttp; C=tt-project/harness/bin/fasth3-exabox-conn; X=tt-project/exabox/submit.sh
W=tt-project/worktrees/t1451; N=${1:?node}; M=${2:?check or stage}; O=tmp/t1516; F=/data/smarton/fasth3; S=${N#bh-glx-120-}
D=/home/smarton/fasth3/data/t1422
case $M in check) NAME=stage-check-$S;; stage) NAME=stage-$S;; *) echo "STOP: mode '$M'"; exit 5;; esac
case " $(sed -n 's/^FH_OURS="\(.*\)"$/\1/p' tt-project/exabox/remote/fh-lib.sh) " in *" $N "*) ;; *) echo "STOP: $N is not one of FH_OURS"; exit 5;; esac
sha=$(git -C $W rev-parse HEAD); [ "$sha" = 9ef37adb150f7e27122c226bc8b5f9fa4fc021d4 ] && [ -z "$(git -C $W status --short | head -1)" ] || { echo "STOP: $W is at $sha or not clean"; exit 3; }
$T lock exabox -- $C ssh "cd $F/trees && echo WANT && cat .t1451.want && echo BUILT && cat .t1451.built; echo STATE; sinfo -h -p bh_wan_machines -N -n $N -o '%N %T %E' | sort -u; echo QUEUE; squeue -h -w $N -o '%i %u %P %T %M %l %j' | cut -c1-110; echo ACCT; squeue -h -u \$USER -o '%i %P %T %N %l %j %Z' | cut -c1-220; echo FILES; ls -l --time-style=+%FT%T $F/nodes/ | grep $S; echo END" > $O/readA.txt 2>&1; rc=$?
echo "read rc=$rc"; [ $rc = 0 ] || { tail -c 400 $O/readA.txt; exit $rc; }
sed -n '/^STATE$/,$p' $O/readA.txt | cut -c1-230
wc=$(sed -n '/^WANT$/,/^BUILT$/p' $O/readA.txt | grep -c -e "^commit=$sha$" -e '^patch=none$')
kw=$(sed -n '/^WANT$/,/^BUILT$/p' $O/readA.txt | grep '^build_key='); kb=$(sed -n '/^BUILT$/,/^STATE$/p' $O/readA.txt | grep '^build_key=')
[ "$wc" = 2 ] && [ -n "$kw" ] && [ "$kw" = "$kb" ] || { echo "STOP: remote tree t1451 is not the built, unchanged twin of $W (want lines $wc, $kw / $kb)"; exit 4; }
st=$(sed -n '/^STATE$/,/^QUEUE$/p' $O/readA.txt | awk -v n=$N '$1==n{print $2}' | sort -u | paste -sd,)
[ "$st" = idle ] || { echo "STOP: $N is '$st', not exactly idle: nothing submitted"; exit 75; }
[ -z "$(sed -n '/^QUEUE$/,/^ACCT$/p' $O/readA.txt | grep -v -e '^QUEUE$' -e '^ACCT$')" ] || { echo "STOP: a job is queued or running on $N: nothing submitted"; exit 75; }
if [ $M = check ]; then
  $X $W tt-project/exabox/jobs/node-check.sh --node $N --time 2 --name $NAME --wait-node 4 \
    --purpose "t1516 pre-check of $N (bh_wan_machines), seconds, no device use: every chip read, host memory" > $O/chk-submit.txt 2>&1; rc=$?
  out=$O/chk-submit.txt; rf=$O/chk.run
else
  $X $W tt-project/t1451/exa-smoke1451.sh --node $N --time 30 --repeat 4 --share-build --wait-node 4 --name $NAME \
    --with tt-project/t1451/drive_t1451.py --with $D/cases.json --with $D/frames/ex4-first.png --with $D/frames/ex4-last.png \
    --purpose "t1516 staging batch and smoke clips on $N (bh_wan_machines): ErosMax v1.0 low-step, hedgehog first+last frame, seed 44, 10 s 1344x768, one pass 4 forwards and the fast recipe, against blx04's twins by sha256" > $O/stage-submit.txt 2>&1; rc=$?
  out=$O/stage-submit.txt; rf=$O/stage.run
fi
tail -8 $out | cut -c1-400
# submit.sh exits 75 only before it starts anything (guard refusal, busy lock) and 2 when the device lint refuses
[ $rc != 75 ] || { echo "STOP: the toolkit refused the $M submit or the exabox lock stayed busy (rc 75): nothing submitted"; exit 75; }
[ $rc != 2 ] || { echo "STOP: the device lint refused the job script: nothing submitted"; exit 5; }
run=$(sed -n 's/^run=//p' $out | tail -n 1)
echo "$M submit rc=$rc run=$run"
case $run in $NAME-[0-9]*T[0-9]*) ;; *) run=;; esac
[ $rc = 0 ] && [ -n "$run" ] || { echo "STOP: the $M submit ended rc=$rc with no clear run name: resolve by hand (submit.sh jobs), never guess"; exit 7; }
echo "$run" > $rf
