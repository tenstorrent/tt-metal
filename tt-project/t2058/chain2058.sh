#!/bin/bash
# Task 2058: the chain of blx04 broker jobs of the matched Sol A/B. One job = one arm and one phase (job2058.sh).
# Order (ltx-rt-mac's contract of 02:22 PST 12-17): the 4 s pilot of the Flash arms (hedgehog start picture seed 44, then
# three text scenes seed 42), with the tracker row (his dense HyperFlow, 10 s) third; then the other 10 s rows.
# A job that ends with 7 is sent again. After each job the pair folders and a seconds note are made on the host CPUs.
# Launch: ttp detach chain2058 --idle-ok "waits on the blx04 broker" -- bash <this file>
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
S=/home/smarton/fasth3/tt-metal/tt-project/t2058
Q=/home/smarton/fasth3/data/t2058; D=$Q/job; H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin; TTP=$H/ttp
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
DUE=${T2058_DUE:-07:15}
[[ $DUE =~ ^([01]?[0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "chain2058: T2058_DUE is HH:MM, got '$DUE'"; exit 2; }
# pair:pt / pair:pe = one broker job with his Sol HyperFlow and ours with his Sol settings (pairjob2058.sh), text / first + last
STEPS=${T2058_STEPS:-"hfs:p4 ofc:p4 hhd:p10 ofd:p4 hfd:p4 hhs:p10 ohc:p10 pair:pt hfs:p10 ofc:p10 ohk:p10 ohd:p10 pair:pe hfd:p10 ofd:p10"}
PILOT="ex4-n107-i-s44 st1-n107-t-s42 st2-n107-t-s42 st3-n107-t-s42"
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2058; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the build of Parshwa's tree and both stacks' weights and caches are on blx04 only (no weight or cache copy goes from the project host to the lane), and all arms of the A/B must run on one box"
export FASTH3_BLX04_DUE=$DUE FASTH3_BLX04_TASK=2058 FASTH3_BLX04_REASON="$REASON"
KIT="blx04-submit.sh job2058.sh env2058-his.yaml env2058-ours.yaml drive2058.py fasth3_ab.py cases1762t.json pair2058.py rows2058.py pairjob2058.sh b10rows2058.py"
for f in $KIT; do [ -e $S/$f ] || { echo "chain2058: missing $S/$f, nothing submitted"; exit 3; }; done
for f in $Q/tree-a1a797985f28/pytest.ini $Q/tree-0f426385c2fe/pytest.ini $Q/dit_his/minimax-h3 $Q/dit_ours/minimax-h3; do
  [ -e $f ] || { echo "chain2058: missing $f, nothing submitted"; exit 3; }
done
mkdir -p $D $Q/out $Q/cwd $Q/tmp
for f in $KIT; do   # a running job may be reading the old file: put the new one in place by rename
  cmp -s $S/$f $D/$f || { cp -f $S/$f $D/$f.new.$$ && chmod --reference=$S/$f $D/$f.new.$$ && mv -f $D/$f.new.$$ $D/$f; } \
    || { echo "chain2058: copy of $f to $D failed, nothing submitted"; exit 3; }
done
chmod +x $D/blx04-submit.sh $D/job2058.sh $D/pairjob2058.sh
echo $$ > $Q/chain.pid
CHAIN_STATE=$Q/chain.state

after_job() {   # host CPUs only, in the background: seconds note, and the pair folders of the pilot
  local ARM=$1 PHASE=$2 line tok made="" n a b
  if [ $ARM = pair ]; then
    [ -s $Q/pair-$PHASE.done ] && [ ! -e $Q/sent-pair-$PHASE ] || return 0
    n=$(cut -d" " -f2 $Q/pair-$PHASE.done)
    a=$($PY $D/rows2058.py phs$n 243 2>/dev/null); b=$($PY $D/rows2058.py poc$n 243 2>/dev/null)
    $TTP note "ROWS same submit ($(cut -d" " -f3-4 $Q/pair-$PHASE.done), his arm first, then ours, same start noise): $a || $b" >/dev/null 2>&1 && touch $Q/sent-pair-$PHASE
    for tok in $(cd $Q/out/phs$n && ls phs$n-*-s4[234].json 2>/dev/null | sed "s/^phs$n-//; s/.json$//"); do
      $H/fasth3-cpu $PY $D/pair2058.py $tok --arms phs$n,poc$n --base phs$n --out /home/smarton/fasth3/private/t2058/pairs/same-submit-$tok >> $Q/pair.log 2>&1
    done
  elif [ $PHASE = bt ] || [ $PHASE = be ]; then
    [ -e $Q/out/$ARM/complete-$PHASE ] && [ ! -e $Q/sent-$ARM-$PHASE ] || return 0
    line=$($PY $D/b10rows2058.py $ARM $PHASE 2>/dev/null | tr '\n' '|' | sed 's/|$//; s/|/ || /g')
    [ -n "$line" ] && $TTP note "ROWS $line. Method: the arm's requests queued at once, one worker calls the pipeline back to back, hash and export on one host thread behind it, no server; both arms in one job on one model load (the Sol keys are read per request), one untimed clip an arm first." >/dev/null 2>&1 && touch $Q/sent-$ARM-$PHASE
  elif [ $PHASE = p10 ]; then
    line=$($PY $D/rows2058.py $ARM 243 2>/dev/null)
    if [ -n "$line" ] && [ "$line" != "$(cat $Q/sent-$ARM-$PHASE 2>/dev/null)" ]; then
      if [ $ARM = hhd ] && [ ! -e $Q/first-sent ]; then
        $TTP note "FIRST $line. Ours as served on record: HyperFlow 8 fwd dense text 19.09-20.31 s (jobs 220 and 352)." >/dev/null 2>&1 && touch $Q/first-sent
      else
        $TTP note "ROWS $line" >/dev/null 2>&1
      fi
      echo "$line" > $Q/sent-$ARM-$PHASE
    fi
  else
    for tok in $PILOT; do
      n=$(ls $Q/out/{hfs,ofc,ofd,hfd}/*-$tok.json 2>/dev/null | wc -l)
      [ $n -ge 2 ] && [ "$n" != "$(cat $Q/pair-$tok.n 2>/dev/null)" ] || continue
      $H/fasth3-cpu $PY $D/pair2058.py $tok --arms hfs,ofc,ofd,hfd --base hfs >> $Q/pair.log 2>&1 && echo $n > $Q/pair-$tok.n && made="$made $tok"
    done
    for tok in $made; do
      line=$($PY $D/rows2058.py --token $tok hfs,ofc,ofd,hfd 2>/dev/null)
      $TTP note "ROWS pilot (4 s, Flash 6 forwards, same start noise) $line. Pair folder: /home/smarton/fasth3/private/t2058/pairs/$tok (lossless frames, playable clips, side by side, stills, manifest with hashes). No verdict here: ltx-rt-mac judges the pairs." >/dev/null 2>&1
    done
  fi
}

for STEP in $STEPS; do
  ARM=${STEP%%:*}; PHASE=${STEP##*:}
  O=$Q/out/$ARM
  case $ARM in h*|pair) ENVF=$D/env2058-his.yaml;; *) ENVF=$D/env2058-ours.yaml;; esac
  CMD="bash $D/job2058.sh $ARM $PHASE 570"; GLOB="$O/$ARM-*.json"
  case $ARM in b?) GLOB="/home/smarton/fasth3/private/t2058/$ARM/*.mp4";; esac
  [ $ARM = pair ] && { CMD="bash $D/pairjob2058.sh $PHASE 570"; GLOB="$Q/out/phs[1-3]/*-n243-*.json $Q/out/poc[1-3]/*-n243-*.json"; }
  for t in 1 2 3 4 5 6; do
    [ -e $O/complete-$PHASE ] && break
    [ -e $O/failed-$PHASE ] && break
    SPEC=$D/job-$ARM-$PHASE-$t.spec
    printf '%s\n' "ID=sol-t2058-$ARM-$PHASE-$t" TASK=t2058 "CONFIG=sol-t2058-$ARM-$PHASE-$t" TIMEOUT=600 WORKDIR=$Q \
      ENV=$ENVF "CMD=$CMD" "# blx04 reason: $REASON" "# blx04 due: $DUE" > $SPEC.new && mv -f $SPEC.new $SPEC
    chain_job $ARM.$PHASE.$t $D/blx04-submit.sh $SPEC || true
    ok=${CHAIN_JOB_EXIT:-6}
    rows=$(ls $GLOB 2>/dev/null | wc -l)
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST $ARM $PHASE try $t: job ${CHAIN_JOB_ID:-none} exit $ok, $rows clips on disk" | tee -a $Q/chain-steps.log
    $TTP note "t2058 blx04 job $ARM $PHASE try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok, $rows clips of this arm on disk" >/dev/null 2>&1 || true
    $TTP progress report result --key "t2058-$ARM-$PHASE-$t" "broker job ${CHAIN_JOB_ID:-none} of $ARM $PHASE ended with exit $ok: $rows clips of this arm on disk" >/dev/null 2>&1 || true
    after_job $ARM $PHASE &
    [ "$ok" = 7 ] || break
  done
done
wait
touch $Q/chain.done
