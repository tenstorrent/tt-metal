#!/bin/bash
# t1016 (runs on the exabox login node): CPU-only pre-check of a node for scoring, through fh-submit.sh (plain sbatch,
# --exclusive, --time 2, a job named stage-check*).
#   precheck.sh submit <node> <partition>   who holds the node now; submits only while Slurm shows it idle
#   precheck.sh result <node>               the job's record, its output's last lines and the node's state after
set -u; F=/data/smarton/fasth3; C=$F/score/t1016-check; m=$1; n=$2; d=$C/$n; s=${n#bh-glx-}
st() { scontrol show node -o $n 2>/dev/null | grep -oP '\bState=\S+' | head -1; }
case $m in
submit) echo "$n now: $(st); jobs there: $(squeue -h -a -w $n -o '%i/%u/%T' 2>/dev/null | paste -sd' ')"
  case "$(st)" in State=IDLE*) ;; *) echo "not idle: no pre-check submitted"; exit 3;; esac
  mkdir -p $d; cp $C/score-node-check.job.sh $d/job.sh
  bash $F/bin/fh-submit.sh --mode cpu --dir $d --node $n --part $3 --time 2 --name stage-check-$s \
    --purpose "t1016 CPU-only pre-check of $n for scoring, seconds, no device use: the scoring environment loads, CPUs, memory" 2>&1 | tail -5;;
result) sacct -n -X -P --name smarton-fasth3-stage-check-$s -S now-2hours -o JobID,State,ExitCode,Start,End,NodeList 2>/dev/null | tail -2
  tail -q -n 3 $d/slurm-*.out 2>/dev/null | cut -c1-200; echo "$n after: $(st)";;
esac
