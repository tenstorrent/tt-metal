#!/bin/bash
# submit832.sh <tag>...: submits t832's exabox runs through tt-project/exabox/submit.sh, one after the other (the
# wrapper takes the exabox lock per call), and records "<tag> <run>" lines in $S. Run it detached:
#   ttp detach sub832 --idle-ok "waits on the exabox wrapper" -- tt-project/t832/submit832.sh eros243
# A tag already in $S is not submitted again. Each call's output: $D/sub-<tag>.log.
# The worktree's folder name is the exabox tree: t789b = task #789's code head d2306e205dc8, built there, with the
# 243-frame Sol kernels of #789's run in its kernel cache.
cd /home/smarton/fasth3/tt-metal || exit 2
X=tt-project/exabox/submit.sh; T=tt-project/t832; D=/home/smarton/fasth3/data/t832; S=$D/exa.runs
WT=$D/wt/t789b; N=${T832_NODE:-auto}
mkdir -p $D; touch $S
sub() {  # <tag> <node> <minutes> <repeat> <purpose> <K=V>...
  local tag=$1 node=$2 min=$3 rep=$4 purpose=$5 envs=() e run rc; shift 5
  if grep -q "^$tag " $S; then echo "[t832] $tag already submitted: $(grep "^$tag " $S)"; return 0; fi
  for e in "$@"; do envs+=(--env "$e"); done
  $X $WT $T/h3-832.sh --with $T/test_t832_drive.py "${envs[@]}" --node $node --time $min --repeat $rep --wait-node 60 \
    --name t832-$tag --purpose "$purpose" 2>&1 | tee $D/sub-$tag.log; rc=${PIPESTATUS[0]}
  run=$(sed -n 's/^run=//p' $D/sub-$tag.log | tail -1)
  [ -n "$run" ] || { echo "[t832] $tag: no run name (submit rc $rc)"; return 1; }
  echo "$tag $run" >> $S
}
rc=0
for tag in "$@"; do
  case $tag in
    # step 1, the stop condition: 10Eros-Max, 10 s, Sol, seed 0: 3 default gens then 3 gens of k=2 at 896x512,
    # 4 forwards; then the same at 8 forwards (k=2 and k=4) if the job has time left
    eros243) sub $tag auto 25 2 "t832 low-res first steps, 10Eros-Max 10 s Sol: default against k=2 at 896x512 in repeated blocks, 4 then 8 forwards" \
      T832_MODEL=eros T832_FRAMES=243 T832_ARM=sol "T832_BLOCKS=4:0,4:2@2/3+8:0,8:2@2/3,8:4@2/3" T832_REPS=3 T832_SEEDS=0 || rc=1;;
    # the same again with the driver's fixed time estimate, if the first run ended without the 4-forward group
    eros243b) sub $tag $N 30 2 "t832 low-res first steps, 10Eros-Max 10 s Sol: default against k=2 at 896x512 in repeated blocks, 4 then 8 forwards" \
      T832_MODEL=eros T832_FRAMES=243 T832_ARM=sol "T832_BLOCKS=4:0,4:2@2/3+8:0,8:2@2/3,8:4@2/3" T832_REPS=3 T832_SEEDS=0 || rc=1;;
    # the 09:40 PST update: the 4-forward shape with 3 low-res forwards and 1 full-size one, 10Eros-Max 6 s Sol,
    # seeds 0-4, beside the default and the 2-low arm (896x512 first, 672x384 last: it is the one cut if time runs
    # out); one batch only
    eros158) sub $tag $N 30 1 "t832 low-res first steps, 10Eros-Max 6 s Sol, 4 forwards: default against 2 and 3 low-res forwards at 896x512 and 3 at 672x384, seeds 0-4" \
      T832_MODEL=eros T832_FRAMES=158 T832_ARM=sol "T832_BLOCKS=4:0,4:2@2/3,4:3@2/3,4:3@1/2" T832_REPS=3 T832_SEEDS=0,1,2,3,4 || rc=1;;
    # step 3: one model and one clip length per run, 2 seeds per arm (158 = 6 s first: it converts the model's
    # weights; 243 = 10 s after it). A trailing b: one more run of the same cell (it resumes from the store).
    lightx2v158|lightx2v158b|lightx2v243|lightx2v243b) fr=${tag#lightx2v}; fr=${fr%b}
      sub $tag $N 30 $([ $fr = 158 ] && echo 3 || echo 2) "t832 low-res first steps, LightX2V 4-step, $fr frames, Sol: default against k=2 at 896x512, seeds 0 and 1" \
        T832_MODEL=lightx2v T832_FRAMES=$fr T832_ARM=sol "T832_BLOCKS=4:0,4:2@2/3" T832_REPS=3 T832_SEEDS=0,1 || rc=1;;
    hyperflow158|hyperflow158b|hyperflow243|hyperflow243b) fr=${tag#hyperflow}; fr=${fr%b}
      sub $tag $N 30 $([ $fr = 158 ] && echo 3 || echo 2) "t832 low-res first steps, HyperFlow 8-step, $fr frames, Sol: default against k=2 and k=4 at 896x512, seeds 0 and 1" \
        T832_MODEL=hyperflow T832_FRAMES=$fr T832_ARM=sol "T832_BLOCKS=8:0,8:2@2/3,8:4@2/3" T832_REPS=3 T832_SEEDS=0,1 || rc=1;;
    # standard H3, 49 forwards, dense: warm-ups at 4 forwards (k scaled to 2); at 10 s one timed gen per seed and
    # no untimed full gen, so that both arms fit one 30-minute job (a gen is about 135 s, 87 s with the arm)
    base158|base158b) sub $tag $N 30 3 "t832 low-res first steps, standard MiniMax H3 49 forwards, 158 frames, dense: default against k=24 at 896x512, seeds 0 and 1" \
        T832_MODEL=base T832_FRAMES=158 T832_ARM=dense "T832_BLOCKS=49:0,49:24@2/3" T832_WARM_FORWARDS=4 T832_REPS=2 T832_SEEDS=0,1 || rc=1;;
    base243|base243b) sub $tag $N 30 2 "t832 low-res first steps, standard MiniMax H3 49 forwards, 243 frames, dense: default against k=24 at 896x512, seeds 0 and 1" \
        T832_MODEL=base T832_FRAMES=243 T832_ARM=dense "T832_BLOCKS=49:0,49:24@2/3" T832_WARM_FORWARDS=4 T832_FULL_WARM=0 T832_REPS=1 T832_SEEDS=0,1 || rc=1;;
    *) echo "[t832] unknown tag $tag"; rc=1;;
  esac
done
exit $rc
