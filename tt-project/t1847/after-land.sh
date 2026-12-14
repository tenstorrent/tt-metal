#!/bin/bash
# after-land.sh <job name> [count] (task 1847): the steps after `ttp push` landed 33060df8d39f on ltx-rt: the landed
# note, the serve line (moved only when the commit is the ltx-rt tip and the old sha is its ancestor), the reply to the
# serving project's note aa90276752852ba1 (it names the broker job the device check rests on, from jobs/<name>.res),
# the obligation receipt. Each step runs once (marker files in tt-project/t1847/land/). `count`: the reply's length.
set -u
R=/home/smarton/fasth3/tt-metal; G=$R/tt-project/worktrees/t1847; C=$G/tt-project/t1847; M=$C/land; TTP=$R/tt-project/harness/bin/ttp
L=33060df8d39f8fede4cff9af59fefdc0bf9360f1; S=/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt; name=${1:-d}
set -- $(cat $C/jobs/$name.res 2> /dev/null) "${2:-}"; job="broker job ${4:-?} on ${5:-?}"
t=$(TZ=America/Los_Angeles date +%H:%M); d=$(TZ=America/Los_Angeles date +%m-%d)
text() { echo "Flash two-thirds first forward, your four points (task 1847, $t PST $d):
1. Key, per job: MINIMAX_H3_LOWRES_STEPS=1 with MINIMAX_H3_LOWRES_SCALE=2/3 (send both: the scale's default is 1/2, not measured). Off: both unset, or MINIMAX_H3_LOWRES_STEPS=0 as you send today. Off by default.
2. Commit: ltx-rt ${L:0:12}.
$1
4. Beside it: MINIMAX_H3_FLASH_STEPS_JOB=4. H3_SOL_DENSE_JOB=1 is not needed from fd342a5f7f68 on.
Guard: a job with a start picture, last picture or reference, and a 6-forward job, ignores the keys and runs full size, equal by hash to the job without them (device check: $job). Text 10 s 1344x768: 8.59 s against 9.81 s. Warm-up skips the small size: a worker's first such job compiles once. Off for users until your served pairs pass the owner's agent's look.
[Authored by AI]"; }
[ "${6:-}" = count ] && { text "3. Serve line: \"serve: $L\" (line 1 of LTX-RT-SERVE.txt, moved $t PST from 721c4cfd08d2)." | wc -m; exit 0; }
[ -n "${5:-}" ] || { echo "after-land: no jobs/$name.res"; exit 2; }
mkdir -p $M
git -C $G fetch -q origin ltx-rt || exit 1
tip=$(git -C $G rev-parse origin/ltx-rt)
git -C $G merge-base --is-ancestor $L $tip || { echo "after-land: ${L:0:12} is not on ltx-rt (tip ${tip:0:12})"; exit 3; }
[ -e $M/landed ] || { $TTP note "landed: ${L:0:12} flash: two-thirds first forward as a per-job key for 4-step text jobs" > /dev/null && touch $M/landed; }
old=$(head -n 1 $S | grep -o -E '[0-9a-f]{40}' | head -n 1)
if [ ! -e $M/serve ]; then
  if [ "$tip" = "$L" ] && [ -n "$old" ] && [ "$old" != "$L" ] && git -C $G merge-base --is-ancestor $old $L; then
    cp -p $S $S.bak-1213-t1847 || exit 4
    { echo "serve: $L  # moved $t PST $d: Flash two-thirds first forward as a per-job key for 4-step text jobs, off by default (device check t1847 job $name, $job: 4 clips equal by hash)"; tail -n +2 $S; } > $S.new-t1847 && mv $S.new-t1847 $S || exit 4
    $TTP note "SERVE line: ${old:0:12} -> ${L:0:12} at $t PST" > /dev/null
    echo "3. Serve line: \"serve: $L\" (line 1 of LTX-RT-SERVE.txt, moved $t PST from ${old:0:12})." > $M/serve
  else
    $TTP note "SERVE line left at ${old:0:12}: the ltx-rt tip ${tip:0:12} is not ${L:0:12} itself, and what sits above it may still wait for its device check" > /dev/null
    echo "3. Serve line: stays \"serve: ${old:0:12}\" for now (ltx-rt's tip ${tip:0:12} is above this commit); the key works from ${L:0:12} on." > $M/serve
  fi
fi
if [ ! -e $M/sent ]; then
  $TTP note --reply aa90276752852ba1 "$(text "$(cat $M/serve)")" > $M/sent.out 2>&1 || { cut -c1-300 $M/sent.out; exit 5; }
  id=$(grep -o -E '\b[0-9a-f]{16}\b' $M/sent.out | head -n 1)
  $TTP note "SENT flash two-thirds key: ${id:-$(head -n 1 $M/sent.out | cut -c1-120)}" > /dev/null; echo "${id:-unknown}" > $M/sent
fi
[ -e $M/receipt ] || { $TTP obligation receipt o917 "landed ${L:0:12} on ltx-rt; keys MINIMAX_H3_LOWRES_STEPS=1 + MINIMAX_H3_LOWRES_SCALE=2/3 beside MINIMAX_H3_FLASH_STEPS_JOB=4; device check $job; reply to note aa90276752852ba1 sent as $(cat $M/sent)" > /dev/null && touch $M/receipt; }
echo "after-land: done: tip ${tip:0:12}; $(cut -c1-120 $M/serve); note $(cat $M/sent)"
