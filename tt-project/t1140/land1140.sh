#!/bin/bash
# land1140.sh: the device run of the landing head of task #1140's in-tree adapter merge (commit HEAD below, on the ltx-rt
# tip after the weekly main merge), model-free. It waits for our build of that commit (build1140.sh), makes the tree
# copy bound to that build, runs the job script's input check, waits until the sequencer has started or settled all
# its rows and fewer than 3 chains of ours are alive (a chain holds one job in blx04's line; the broker takes 3 jobs
# of one task), then runs one chain: label s3lx (Sulphur 3's folder + LightX2V through MiniMaxH3TurboPipeline, the
# pipeline the commit changes), the hedgehog start frame at the tree's defaults (arm a), 4 forwards, seed 44.
# It pushes nothing: the worker reads the clip against RULE.txt first. End: land1140.done (0 = the clip is kept).
# Launch: ttp detach --step none --idle-ok "waits on the blx04 broker" land1140 -- bash land1140.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1140; P=/home/smarton/fasth3/tt-metal/tt-project
HEAD=${1:-e73131f2687c957020102f8e93ead747e17b0cb2}; WT=$P/worktrees/t1140-land; PLAN=ex4s-10-f4-a-s44
ROWS="s3mw s3aa s3ae s3me s3lx s3hf"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
log() { echo "$(now) $*" >> $D/land1140.log; }
end() { log "end $1: $2"; echo "$1" > $D/land1140.done.tmp; mv $D/land1140.done.tmp $D/land1140.done
  ttp progress report result --key "land.end" "task #1140 landing-head device run ended $1: $2" >> $D/land1140.log 2>&1 || true; exit 0; }
rm -f $D/land1140.done
log "waits for the build of $HEAD"
n=0; until [ -e $D/build1140.done ]; do n=$((n + 1)); [ $n -le 300 ] || end 21 "no build result after 5 h"; sleep 60; done
[ "$(cat $D/build1140.done)" = 0 ] || end 22 "the build ended $(cat $D/build1140.done): no device run"
[ "$(cat $D/COMMIT.build 2>/dev/null)" = $HEAD ] && [ "$(git -C $WT rev-parse HEAD)" = $HEAD ] || end 23 "the build is of $(cat $D/COMMIT.build 2>/dev/null), the worktree at $(git -C $WT rev-parse HEAD), not $HEAD"
ttp progress report result --key "land.build" "task #1140: our build of the ltx-rt tip with the merge commit ${HEAD:0:12} ended 0 at $(now)" >> $D/land1140.log 2>&1 || true
bash $D/prep1140.sh $HEAD >> $D/land1140.log 2>&1 || end 24 "prep1140.sh failed: $(tail -1 $D/land1140.log)"
T=$R/tree-${HEAD:0:12}; echo $WT > $T/BUILD.wt.tmp && mv $T/BUILD.wt.tmp $T/BUILD.wt; mkdir -p $R/jit-tip
out=$(bash $D/run1140.sh $HEAD s3lx check $PLAN - 2>&1) || end 25 "input check failed: $out"
log "$out"
settled() {  # the sequencer has no row left to start
  local c; grep -q 'seq done' $D/seq.log 2>/dev/null && return 0
  for c in $ROWS; do grep -qE " $c (started|skipped|not started)" $D/seq.log 2>/dev/null || return 1; done
}
alive() { local n=0 c; for c in $ROWS; do if [ -e $D/$c.out ] && [ ! -e $D/$c.done ]; then n=$((n + 1)); fi; done; echo $n; }
log "waits for the sequencer's rows and a free place in line: $(alive) chains alive"
n=0; until settled && [ "$(alive)" -lt 3 ]; do
  if ls $D/*.safety_stop > /dev/null 2>&1; then end 26 "a device fault is recorded: nothing submitted"; fi
  n=$((n + 1)); [ $n -le 720 ] || end 27 "no free place in line after 12 h"; sleep 60; done
log "chain s3ln starts: $(alive) chains alive"
rc=0; T1140_SHA=$HEAD T1140_TREE="ltx-rt with the merge commit" bash $D/chain1140.sh s3ln s3lx $PLAN - 2 > $D/s3ln.out 2>&1 || rc=$?
[ -e $R/out/s3lx/s3lx-$PLAN.json ] || end 28 "chain s3ln ended rc $rc ($(cat $D/s3ln.done 2>/dev/null)) with no clip: $(tail -1 $D/s3ln.results 2>/dev/null)"
end 0 "s3lx-$PLAN kept on $HEAD (chain rc $rc)"
