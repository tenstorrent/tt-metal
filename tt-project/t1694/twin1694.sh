#!/bin/bash
# twin1694.sh sends one picture-only device job: Flash 10 s text 1344x768, 6 forwards, seeds 44, 42 and 43 following a
# warm clip, on the tree of the landing head with the lane's build a29b7b89691c, through task 1686's job1686.sh as it
# stands on the lane:
#   fl1694-stock      key unset                           must equal task 1686's stock clips byte for byte
#   fl1694-lofi-last  MINIMAX_H3_SDPA_LOFI_FORWARDS=6     must equal task 1686's lofi-last clips byte for byte
# Both arms are one job: they share 570 s under one hold of the lane's lock (`ttp lock <box>`), the staging before
# them in the same hold. Box order: the `try_box` calls at the end; the second box only when the first one's lock stays busy 20 minutes.
# No seconds rows are made or read. Nothing is sent twice: $D/state keeps the job's tag.
#   twin1694.sh run       prep, lock, stage, job, fetch the records, verdict (start it with `ttp detach`)
#   twin1694.sh prep      the prep alone (project host: the tree of the head and the two env files)
#   twin1694.sh verdict   the hashes of the fetched records against task 1686's; writes $D/VERDICT
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
SELF=$(readlink -f "$0")
D=${T1694_ROOT:-/home/smarton/fasth3/data/t1694}
X=$P/worktrees/t1694
SHA=d9649bb06011aba0e8272a4565e38fc8c6602122; K=${SHA:0:12}; BK=a29b7b89691c
PLAN=wmos-n243-f6-t-s44,mos-n243-f6-t-s44,mos-n243-f6-t-s42,mos-n243-f6-t-s43
TREED="models tests tt_py_test_utils_common conftest.py pytest.ini"
LABELS="fl1694-stock fl1694-lofi-last"
# A lane is used only when its job1686.sh and drive_flash1686.py carry these sha256 prefixes. The second box holds later copies
# (the soak step and two more arms; the flash step, the env file and the arm check of our two arms are the same)
PINS_c21u08="99ba3c391c713149 10ea4856d613e49d "; PINS_d30u08="b1a47f79299f675d aad68daba3025356 "
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
FIRSTWAIT=$((20 * 60)); SECONDWAIT=$((75 * 60))
twin_say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
lane() { BOX=$1; T=/mnt/raid/smarton/fasth3-${BOX#yyz2-}; Q=$T/t1686; PINS=PINS_${BOX#yyz2-}; PINS=${!PINS}; }
mkdir -p $D/stage/tasks $D/out $D/jobs || exit 1

if [ "${1:-}" = _stage ]; then  # inside the lane's lock, under `timeout`: the head's tree and the two env files
  lane $2; S=$D/stage
  $SSH $BOX "[ -e $T/READY ] && [ -e $T/DONE-build-$BK ] && [ -s $T/build-$BK/ttnn/ttnn/_ttnn.so ] && mkdir -p $Q/tmp/stage $Q/stop $Q/tasks $Q/out $Q/jobs" \
    || { echo "no READY file or no build-$BK on $BOX, or mkdir failed"; exit 1; }
  got=$($SSH $BOX "cd $Q && sha256sum job1686.sh drive_flash1686.py | cut -c1-16 | tr '\n' ' '") || exit 1
  [ "$got" = "$PINS" ] || { echo "the lane's job files changed since they were read: '$got' is not '$PINS'"; exit 1; }
  for l in $LABELS; do
    $SSH $BOX "[ ! -e $Q/out/$l ]" || { echo "$Q/out/$l exists on $BOX already: a twin label must be new"; exit 1; }
  done
  if ! $SSH $BOX "[ \"\$(cat $Q/tree-$K/COMMIT 2> /dev/null)\" = $SHA ]"; then
    # the new tree starts as a copy of the lane's staged tree, so rsync sends the changed files only
    $SSH $BOX "rm -rf $Q/tree-$K.new; nice -n 19 ionice -c3 cp -a $T/tree-$BK $Q/tree-$K.new && rm -f $Q/tree-$K.new/COMMIT" || exit 1
    "${RS[@]}" -c --delete $S/tree-$K/ $BOX:$Q/tree-$K.new/ || exit 1
    "${RS[@]}" $S/tree-$K.sha256 $BOX:$Q/tmp/stage/ || exit 1
    $SSH $BOX "cd $Q/tree-$K.new && nice -n 19 ionice -c3 sha256sum -c --quiet $Q/tmp/stage/tree-$K.sha256 && echo $SHA > COMMIT && cd .. && mv tree-$K.new tree-$K" || exit 1
  fi
  "${RS[@]}" $S/tasks/stock-$K-$BK.env $S/tasks/lofi-last-$K-$BK.env $BOX:$Q/tasks/ || exit 1
  echo "staged tree-$K (commit $SHA) and the env files on $BOX"
  exit 0
fi

if [ "${1:-}" = _locked ]; then
  # inside the lane's lock: the staging, then the two arms, one process each, sharing 570 s. A failed arm does not
  # stop the next one. A stop (SIGTERM here) is passed to the box as a stop file; after a stop or a lost ssh the lock
  # is kept until the job has ended on the box.
  lane $2; tag=$3; rc=0; STOP=; told=
  trap 'STOP=1' TERM INT
  echo $BOX > $D/got-lock
  echo "twin1694 _locked $tag on $BOX: commit $SHA, build $BK"
  timeout -s TERM 300 "$SELF" _stage $BOX || { echo "twin1694 _locked $tag: the staging failed, no job was sent"; exit 3; }
  $TTP machines change add $BOX "FastH3 task 1694 twin (Flash 10 s text, key unset and key on forward 6): staged tree t1686/tree-$K, env files t1686/tasks/{stock,lofi-last}-$K-$BK.env and records t1686/out/fl1694-stock, t1686/out/fl1694-lofi-last inside FastH3's lane folder of change 8470; no device change, no sudo" \
    --undo "none: files only inside FastH3's lane folder, which change 8470 covers" --expires 3d 2>&1 | tail -n 1 | cut -c1-200
  t0=$(date +%s)
  if [ $BOX = yyz2-d30u08 ]; then  # Quad's tray-test soak hands the box to the lock's holder: wait for it first
    $SSH -n -o ServerAliveInterval=30 $BOX $Q/job1686.sh soak $tag; r=$?
    echo "twin1694 _locked soak gate r=$r after $(($(date +%s) - t0)) s"
    [ $r = 0 ] || { echo "twin1694 _locked $tag: rc=$r, nothing was opened"; exit $r; }
    t0=$(date +%s)
  fi
  [ -z "$STOP" ] || { echo "twin1694 _locked $tag: stop asked before the first arm, no job was sent"; exit 7; }
  echo "x sent $tag $BOX" >> $D/state
  for arm in stock lofi-last; do
    label=fl1694-$arm; bt=$tag-$arm
    left=$((570 - ($(date +%s) - t0)))
    if [ -n "$STOP" ] || [ $left -lt 150 ]; then
      echo "twin1694 _locked arm $label r=7 not started ($left s left of 570${STOP:+, stop asked})"
      [ $rc = 6 ] || rc=7; continue
    fi
    $SSH -n -o ServerAliveInterval=30 $BOX $Q/job1686.sh flash $bt $left $label $PLAN $arm-$K-$BK.env &
    sp=$!; r=0
    while kill -0 $sp 2> /dev/null; do
      wait $sp; r=$?
      if [ -n "$STOP" ] && [ -z "$told" ]; then told=1; $SSH -n $BOX "touch $Q/stop/$bt"; fi
    done
    echo "twin1694 _locked arm $label r=$r at $(($(date +%s) - t0)) s"
    if [ $r = 255 ] || [ -n "$STOP" ]; then
      for _ in $(seq 42); do $SSH -n $BOX "flock -n $T/job.lock true" && break; sleep 15; done
      if [ $r = 255 ] || [ $r = 6 ]; then rc=$r; else rc=7; fi
      break
    fi
    case $r in
    0) ;;
    6) rc=6 ;;
    7) [ $rc = 6 ] || rc=7 ;;
    *) rc=$r; break ;;
    esac
  done
  echo "twin1694 _locked $tag: rc=$rc after $(($(date +%s) - t0)) s"
  exit $rc
fi

twin_verdict() {  # the fetched records against task 1686's (latent 16 hex, frames and audio 40 hex)
  python3 -I - $D $SHA $BK <<'EOF'
import json, pathlib, sys
d, sha, bk = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
want = {
    "fl1694-stock": {
        44: ("73e4c51f503360d3", "c126f1c4565da800cf177a2565ac4e5ad3efa9a8", "1ecbbf11affbfc0a22e0dc069374e7fe9362509f"),
        42: ("f5dc2dd20023943c", "0c2afa7c3514daa57d9f49c3f0fd7d3f241a0f57", "d917dad645adb5be88c576ae7e02ac8514c67266"),
        43: ("a73b953323c10b77", "271a81ad431ebe84fa43389b2e3b48038af326e2", "7995d1ad9dc53824a73982001bcb39f6798be4b9"),
    },
    "fl1694-lofi-last": {
        44: ("ca562c5538ed58ac", "1be1b0a6dde284ec3fafae3ade32ca05faac239f", "d7cf2f8ac0e555d41f4d62f0acb927fc84382d2c"),
        42: ("56b92ae481a1ed1c", "1d615085bd46917878343026984dde6bff32b246", "ae53472ccd3421a1f6fc240df66cf699cc137180"),
        43: ("eb9133004331e3b0", "7fd1a89a13da8e30dc79b5d37453816a6b52eebd", "121545f5b46126adbd4bd7c7a21f2117eacb1966"),
    },
}
same = lambda a, b: bool(a) and bool(b) and (a.startswith(b) or b.startswith(a))
lines, bad, missing = [], 0, 0
for label, seeds in want.items():
    f = d / "out" / label / "results.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    rows = [r for r in rows if r.get("latent_sha256") and not r.get("warm_up_clip")]
    for seed, (lat, fr, au) in seeds.items():
        mine = [r for r in rows if int(r.get("seed", -1)) == seed]
        if not mine:
            missing += 1
            lines.append(f"{label} s{seed}: NO CLIP (want latent {lat} frames {fr[:16]})")
        for r in mine:
            got = (r.get("latent_sha256") or "", r.get("frames_sha256") or "", r.get("audio_sha256") or "")
            ok = same(got[0], lat) and same(got[1], fr) and same(got[2], au)
            ok = ok and r.get("sdpa_arm_ok") is not False and str(r.get("build", bk)).startswith(bk)
            ok = ok and str(r.get("overlay_commit", sha)).startswith(sha[:12]) and int(r.get("bucket", 73728)) == 73728
            bad += not ok
            lines.append(
                f"{label} s{seed}: {'equal' if ok else 'DIFFERS'} latent {got[0][:16]} (1686: {lat}) frames {got[1][:16]} "
                f"(1686: {fr[:16]}) audio {got[2][:16]} (1686: {au[:16]}) arm {r.get('arm')} arm_ok {r.get('sdpa_arm_ok')} "
                f"key {r.get('sdpa_lofi_forwards_env')!r} build {r.get('build')} commit {str(r.get('overlay_commit'))[:12]} "
                f"job {r.get('job')}"
            )
head = "MISMATCH" if bad else "INCOMPLETE" if missing else "MATCH"
(d / "VERDICT").write_text("\n".join([head] + lines) + "\n")
print("\n".join([head] + lines))
EOF
}

twin_fetch() {  # the records and the job logs of both arms (small files; no clip is copied)
  lane $1
  for l in $LABELS; do
    mkdir -p $D/out/$l
    "${RS[@]}" --include='results.jsonl' --include='run.log' --exclude='*' $BOX:$Q/out/$l/ $D/out/$l/ || twin_say "fetch: $l from $BOX failed"
  done
  "${RS[@]}" --include="$2-*/" --include="$2-*/flash.log" --exclude='*' $BOX:$Q/jobs/ $D/jobs/ || twin_say "fetch: job logs from $BOX failed"
}

try_box() {  # try_box <box> <tag> <s to keep trying>: 0 = the lock was ours (rc of the job in RC); 1 = never ours
  local box=$1 tag=$2 max=$3 waited=0 holds=0 a0 rc
  lane $box
  $SSH $BOX "[ -e $T/READY ] && [ -e $T/DONE-build-$BK ] && [ -d $T/tree-$BK ] && [ -x $Q/job1686.sh ]" \
    || { twin_say "$box: the lane has no READY, build-$BK, tree-$BK or job1686.sh"; return 1; }
  rm -f $D/got-lock
  while :; do
    a0=$(date +%s)
    if $TTP occupancy $box --step test > $D/occupancy.log 2>&1; then
      $TTP lock --timeout 600 $box -- "$SELF" _locked $box $tag > $D/$tag.log 2>&1; rc=$?
    else
      rc=75; sleep 30
    fi
    if [ -e $D/got-lock ]; then
      # busy (75) or a soak not handed over (76) with no arm started: the hold is taken again, three holds at most
      holds=$((holds + 1))
      if { [ $rc = 75 ] || [ $rc = 76 ]; } && [ $holds -lt 3 ] && ! grep -q "^x sent $tag " $D/state 2> /dev/null; then
        twin_say "$box: hold $holds ended $rc with nothing sent; once more in 60 s"
        cp $D/$tag.log $D/$tag.hold$holds.log; rm -f $D/got-lock; sleep 60; continue
      fi
      RC=$rc; return 0
    fi
    [ $rc = 75 ] || { twin_say "$box: the lock call ended $rc before the job: $(tail -n 2 $D/$tag.log | tr '\n' ' ' | cut -c1-240)"; RC=$rc; return 0; }
    waited=$((waited + $(date +%s) - a0))
    [ $waited -lt $max ] || { twin_say "$box: its lock was not ours in $waited s"; return 1; }
    twin_say "$box: in use or its lock busy (75), $waited of $max s waited"
    sleep 20; waited=$((waited + 20))
  done
}

case ${1:-} in
verdict) twin_verdict; exit 0 ;;
run | prep) ;;
*) echo "usage: twin1694.sh run|prep|verdict"; exit 2 ;;
esac

if grep -q '^x sent ' $D/state 2> /dev/null; then  # an earlier launch sent the job: nothing is sent twice
  read -r _ _ tag box <<< "$(grep '^x sent ' $D/state | tail -n 1)"
  twin_say "adopt: job $tag on $box was sent by an earlier launch; waiting until the job lock there is free"
  lane $box
  for _ in $(seq 60); do $SSH -n $BOX "flock -n $T/job.lock true" && break; sleep 15; done
  twin_fetch $box $tag; twin_verdict; echo "TWIN-END adopted $tag $box"; exit 0
fi

# prep, project host: the tree of the head with its sha256 list, and the two env files
S=$D/stage
[ "$(git -C $X rev-parse "$SHA^{commit}" 2> /dev/null)" = $SHA ] || { twin_say "commit $SHA is not in $X"; exit 1; }
if [ ! -s $S/tree-$K.COMMIT ]; then
  rm -rf $S/tree-$K; mkdir -p $S/tree-$K || exit 1
  nice -n 19 git -C $X archive $SHA $TREED | nice -n 19 tar -x -C $S/tree-$K || exit 1
  (cd $S/tree-$K && find . -type f -print0 | sort -z | xargs -0 nice -n 19 sha256sum > ../tree-$K.sha256) || exit 1
  echo $SHA > $S/tree-$K.COMMIT
fi
printf 'T1593_TREE=tree-%s\nT1686_BUILD=%s\nT1588_BUILD=1\n' $K $BK > $S/tasks/stock-$K-$BK.env
printf 'T1593_TREE=tree-%s\nT1686_BUILD=%s\nMINIMAX_H3_SDPA_LOFI_FORWARDS=6\nT1588_BUILD=1\n' $K $BK > $S/tasks/lofi-last-$K-$BK.env
twin_say "prep: tree-$K, $(wc -l < $S/tree-$K.sha256) files"
[ $1 = run ] || exit 0

tag=k1694-$(TZ=America/Toronto date +%H%M%S); RC=
if try_box yyz2-c21u08 $tag $FIRSTWAIT; then box=yyz2-c21u08
elif try_box yyz2-d30u08 $tag $SECONDWAIT; then box=yyz2-d30u08
else echo "TWIN-END no-lock: neither lane's lock was ours; nothing was sent"; exit 75
fi
grep -aE 'job1686 .*(start|end|DONE|STOPPED|FAILED|REFUSED|arm )|twin1694 _locked|staged|change' $D/$tag.log | cut -c1-260
if ! grep -q "^x sent $tag " $D/state 2> /dev/null; then
  echo "TWIN-END not-sent rc=$RC on $box: no arm was started (log $D/$tag.log)"; exit ${RC:-1}
fi
echo "x end $tag rc=$RC" >> $D/state
twin_fetch $box $tag
twin_verdict
echo "TWIN-END sent $tag $box rc=$RC verdict=$(head -n 1 $D/VERDICT)"
exit 0
