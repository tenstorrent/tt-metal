#!/bin/bash
# t800 finish2.sh: after probe2.sh passes, fetch the runs still open (run 2, the a07u08 receipt run; stage.sh
# fetches its own) and print every fact the last wake needs. Read-only apart from the fetches and JOBS.md.
#   tt-project/t800/finish2.sh > tt-project/t800/final.txt 2>&1
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t800; D=/home/smarton/fasth3/data/exabox; REF=a38d0b828c08289b1323836d82cedb4c
echo "== finish2 $(date -u +%FT%TZ) (PST = UTC - 8 h)"
echo "== stage driver: rc [$(tr '\n' ' ' < tt-project/state/runs/3070/t800-stage4.rc 2>/dev/null)]"; tail -6 tt-project/state/runs/3070/t800-stage4.log | cut -c1-300
for n in bh-glx-120-a09u02 bh-glx-120-a09u08; do echo "== stage $n: runs [$(cat $T/warm-$n.run $T/stage-$n.run 2>/dev/null | paste -sd,)] verdict [$(cat $T/stage-$n.verdict 2>/dev/null)]"; done
for r in $(grep -v '^FAILED' $T/run2.run 2>/dev/null) $(cat $T/b08.run 2>/dev/null) $(cat $T/warm-*.run $T/stage-*.run 2>/dev/null); do
  case $r in stage-*) ;; *) tt-project/exabox/submit.sh fetch $r 2>&1 | tail -1;; esac
  echo "== $r: $(tr '\n' ' ' < $D/$r/run.rc 2>/dev/null) jobs: $(cat $D/$r/job-*.rc 2>/dev/null | tr '\n' ' ')"
  python3 $T/reconcile.py $D/$r/batch-rows.jsonl 2>&1 | cut -c1-240
  for m in $D/$r/mp4/*.mp4; do [ -e $m ] || continue; h=$(md5sum < $m | cut -d' ' -f1); echo "md5 $h $([ $h = $REF ] && echo '= reference') $m"; done
  grep -hE '\[warm\]|fh-job .*(start node|device step)|fh-batch (plan|model load|cold generation)|kernels: cache|kernel cache|H3_BATCH_EXIT|[0-9] HIT|load-cache .*done|now runs the build|no build job' $D/$r/slurm-*.out $D/$r/run.log 2>/dev/null | cut -c1-260 | tail -30
  for a in $D/$r/aiclk-*.txt; do [ -e $a ] && echo "aiclk $(basename $a): $(grep -vc '32x1350' $a) of $(grep -c . $a) samples not 32x1350"; done
  first=$(grep -hm1 -nE 'Traceback|FAILED|Error|error:|refus' $D/$r/job-*.out 2>/dev/null | cut -c1-240); [ -z "$first" ] || echo "first error line: $first"
done
echo "== moves"; cat $T/moves.log 2>/dev/null | cut -c1-240
echo "== cluster now"
timeout 60 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn ssh 'squeue -u smarton -h -o "%i %j %T %N %M %R" | grep -E "t800|stage" ; echo "(end of t800 jobs in squeue)"; sinfo -h -N -n bh-glx-120-a07u08,bh-glx-120-a07u02,bh-glx-120-a09u02,bh-glx-120-a09u08 -o "%N %T %E" 2>/dev/null | sort -u; ls -l /data/smarton/fasth3/nodes/ | grep -E "\.ok|\.bad"; cat /data/smarton/fasth3/nodes/*.ok 2>/dev/null; tail -3 /data/smarton/fasth3/nodes/bh-glx-120-a09u0*.bad 2>/dev/null'
tt-project/exabox/submit.sh jobs 2>&1 | tail -1
grep -E 't800|stage' tt-project/exabox/JOBS.md | cut -c1-230 | tail -14
echo "== finish2 end"
