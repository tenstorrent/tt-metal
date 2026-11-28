#!/bin/bash
# exa871all.sh: t871's whole exabox evidence as one run on one node, in the fewest jobs (coordinator update 16:37 PST
# 11-27), for tt-project/exabox/submit.sh (runs inside fh-job.sbatch). Each step is one of t871's job scripts, read
# into a subshell with this job's variables:
#   1. exa871.sh, units t1 and growth: op ms a call for rt, c1, c2; the growth test on c1 and c2, outputs saved.
#   2. exa871clip.sh: the after arm's kernels compiled, then the 10 s Sol clip before / after / before2 in one job.
#   3. extras, only in the time the job has left and never a reason for another job: the growth test on the two
#      mutants, then the 15 nightly ids on c2.
# Exit 75 = step 1 or 2 has work left (submit.sh --repeat runs this again on the same node); 0 = both done;
# 1 = one of them failed. --with: exa871.sh exa871clip.sh and the files those two name.
trap 'exit 143' TERM INT
cd $FH_OUT || exit 3
say() { echo "[t871all] $*" | tee -a $FH_OUT/exa871all.log; }
left() { echo $((FH_DEADLINE - $(date +%s))); }
fin() { [ $1 = 75 ] || rm -rf "/tmp/fh-$USER-$(basename $FH_OUT)" "/tmp/fh-$USER-$(basename $FH_OUT)-clip"; echo "T871ALL_EXIT=$1"; exit $1; }
say "job ${SLURM_JOB_ID:-?} on $(hostname -s), $(left) s"
( T871_UNITS="t1 growth"; . $FH_OUT/exa871.sh ); a=$?
say "step 1 (op rows, growth) rc=$a, $(left) s left"
[ $a != 143 ] || fin 143
[ $a != 75 ] || fin 75
( . $FH_OUT/exa871clip.sh ); b=$?
say "step 2 (clip) rc=$b, $(left) s left"
[ $b != 143 ] || fin 143
[ $b != 75 ] || fin 75
if [ "$(left)" -ge 300 ]; then
  ( T871_UNITS="mutants nightly"; . $FH_OUT/exa871.sh ); c=$?
  say "step 3 (extras: mutants, nightly ids) rc=$c (75 = not all fitted), $(left) s left"
fi
[ $a = 0 ] && [ $b = 0 ] && fin 0
fin 1
