#!/bin/bash
# land1633.sh: the landing chain of task 1633, model-free and safe to run twice (state in $ST). It waits for the
# detached proof job (proof3 of run 6293; one more lane round if that one never got a lane), compares the frames
# hashes (check1633land.py), and only on `PROOF pass` pushes the land head with `ttp push`, moves FastH3's serve name
# as the coordinator's 09:55 EST update orders, and sends the landed note and the note to sulphur. Any other outcome
# ends it with a non-zero exit and a line that says where; the next run then goes on by hand.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; H=$(cd "$(dirname "$0")" && pwd); D=/home/smarton/fasth3/data/t1633
R=${T1633_RUN:-$P/state/runs/6293}; L=$D/land; ST=$D/land-state; TTP=$P/harness/bin/ttp
HEAD=a3bcb6465a025ac701ceda6d40c081f83eec21f0
PLAN1=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,wmos-n243-f6-t-s44,mos-n243-f6-t-s44
PLAN1=$PLAN1,wex4s-n243-f6-e-s44-c1536x672,ex4s-n243-f6-e-s44-c1536x672
PLAN2=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
mkdir -p $ST $D/post

# 1. the proof job
if ! grep -q '^PROOF pass' $D/post/PROOF-land2.txt 2> /dev/null; then
  for i in $(seq 360); do [ -e $R/proof3.rc ] && break; sleep 20; done
  [ -e $R/proof3.rc ] || { say "LAND_END proof3 still runs after 2 h"; exit 20; }
  if ! grep -q 'PROOF_END rc=0' $R/proof3.log; then
    grep -q ' job ' $R/proof3.log && { say "LAND_END the proof job failed: $(tail -n 2 $R/proof3.log | cut -c1-300)"; exit 22; }
    say "proof3 got no lane; one more round"
    T1633_HEAD=${HEAD:0:12} T1633_BOXES="yyz2-c21u08 yyz2-d30u08" $H/proof1633.sh p 340 fl1633p $PLAN1 t1633-land.env \
      190 fl1633po $PLAN2 t1633-landoff.env > $ST/proof-round2.log 2>&1
    grep -q 'PROOF_END rc=0' $ST/proof-round2.log || { say "LAND_END no proof: $(tail -n 2 $ST/proof-round2.log | cut -c1-300)"; exit 23; }
  fi
  T1633_HEAD=${HEAD:0:12} python3 -I $H/check1633land.py $D/out fl1633p-ex4s-n243-f6-e-s44=1130b80fcce284ad \
    fl1633p-mos-n243-f6-t-s44=c126f1c4565da800 fl1633p-ex4s-n243-f6-e-s44-c1536x672=342f5af56f2cd30f \
    fl1633po-ex4s-n243-f6-e-s44=2d24fdb520f8f854 > $D/post/PROOF-land2.txt 2>&1
  grep -q '^PROOF pass' $D/post/PROOF-land2.txt || { say "LAND_END proof check: $(tail -n 3 $D/post/PROOF-land2.txt | cut -c1-300)"; exit 21; }
  $TTP progress report result --key t1633-proof "PROOF pass on ${HEAD:0:12}: 4 frames hashes as expected" > /dev/null 2>&1
fi
say "PROOF pass on ${HEAD:0:12}"

# 2. the push
landed_sha() {
  git -C $L fetch -q origin ltx-rt
  git -C $L log origin/ltx-rt -n 60 --format='%H %s' | grep -F 'first + last request at 1344x768 runs the BALANCED' | head -n 1 | cut -d' ' -f1
}
cd $L || exit 30
S=$(landed_sha)
if [ -z "$S" ]; then
  [ "$(git rev-parse HEAD)" = $HEAD ] || { say "LAND_END the land head is not $HEAD"; exit 31; }
  if [ ! -s $ST/push.marker ]; then
    $TTP push --detach > $ST/push.out 2>&1; prc=$?
    if [ $prc != 0 ] && grep -q -- '--land' $ST/push.out; then $TTP push --detach --land > $ST/push.out 2>&1; prc=$?; fi
    m=$(grep -o -- '--result [^ ]*' $ST/push.out | head -n 1 | cut -d' ' -f2)
    [ -n "$m" ] || { say "LAND_END push gave no marker (rc=$prc): $(tail -n 3 $ST/push.out | cut -c1-300)"; exit 32; }
    echo "$m" > $ST/push.marker
  fi
  m=$(cat $ST/push.marker); prc=1
  for i in $(seq 240); do $TTP push --result "$m" --pushed > $ST/push.result 2>&1; prc=$?; [ $prc = 1 ] || break; sleep 30; done
  [ $prc = 0 ] || { say "LAND_END the push did not land (rc=$prc): $(tail -n 4 $ST/push.result | cut -c1-400)"; exit 33; }
  S=$(landed_sha)
fi
[ -n "$S" ] && git -C $L merge-base --is-ancestor $S origin/ltx-rt || { say "LAND_END no landed commit found on origin/ltx-rt"; exit 34; }
echo $S > $ST/S
say "landed $S"

# 3. FastH3's serve name (the 09:55 EST update, step a)
F=/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
if head -n 1 $F | grep -q "^serve: $S "; then
  serve="serve file moved to it"
elif [ -e $F.bak-1209g ]; then
  serve="serve file not moved: $F.bak-1209g exists already"
elif cp -p $F $F.bak-1209g && cp -p $F $F.tmp-1633 && {
  echo "serve: $S  # newest ltx-rt commit FastH3 calls validated for serving; set $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M') PST"
  tail -n +2 $F.bak-1209g
} > $F.tmp-1633 && mv $F.tmp-1633 $F; then
  serve="serve file moved to it"
else
  serve="serve file not moved: the write was refused"
fi
$P/harness/bin/fasth3-serve-stale > $ST/serve-stale.out 2>&1; echo $? > $ST/serve-stale.rc
say "$serve; fasth3-serve-stale rc=$(cat $ST/serve-stale.rc)"

# 4. the notes
U=https://github.com/tenstorrent/tt-metal/commit/$S
if [ ! -e $ST/note-landed ]; then
  $TTP note "landed: $U (ltx-rt) Flash 10 s first + last requests at 1344x768 run the BALANCED all-gather matmul pins (to_qkv and ff1 at rung 77824): 14.91 against 15.39 s a call, picture held on seeds 44, 42 and 43; stream target 8.0 s, 6.91 s left. Key MINIMAX_H3_AGMM_MODE, off value accurate at load. Text and the other canvases keep the table pins (text 13.85 s against Parshwa's 13.54 s). $serve (fasth3-serve-stale rc $(cat $ST/serve-stale.rc))." > $ST/note-landed.out 2>&1 && touch $ST/note-landed
fi
if [ ! -e $ST/note-sulphur ]; then
  msg="Request: please serve ltx-rt commit $S ($U) at your next update of the serving boxes. It is the newest commit FastH3 calls validated for serving (line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt; $serve).

What changes: only HyperFlow Flash, 10 s first + last frame requests at 1344x768 (denoise rung 77824). Their to_qkv and ff1 all-gather matmuls now run the BALANCED pins: 14.91 s a call against 15.39 s from the same noise, and the picture held every line of our rule file on seeds 44, 42 and 43. Text requests, other lengths, other canvases and every other model render as before: the proof job on this commit gave the seed-44 Flash text clip the same frames hash as the base.

Key: MINIMAX_H3_AGMM_MODE. Unset is the new default. Off value: MINIMAX_H3_AGMM_MODE=accurate at load restores the earlier pins everywhere (checked on the device: the frames hash from before the change).

Rebuild: none, the change is Python under models/tt_dit. Warm trace: a new one for that rung only. Reload the Flash pipeline and run your usual warm-up; it captures the 77824 trace with the new pins.

One thing to know: a Flash 10 s first + last request at 1536x672 or 768x1344 keeps the table pins (at 1536x672 the BALANCED pins missed our flicker line and the background rule; 768x1344 is not measured). The first such request after a 1344x768 warm-up runs untraced once (about a warm-up clip, roughly 33 s) and releases the denoise traces, so the next request of each rung captures its trace again. The switch 1344x768 to 1536x672 ran in the proof job; going back and forth between these canvases in one process is covered by CPU tests only. If you serve those canvases on Flash first + last, tell us and we measure them.
[Authored by AI]"
  [ ${#msg} -lt 4000 ] && $TTP note --to sulphur "$msg" > $ST/note-sulphur.out 2>&1 && touch $ST/note-sulphur
fi
$TTP progress report result --key t1633-landed "landed $S on ltx-rt; $serve" > /dev/null 2>&1
say "LAND_END rc=0 S=$S notes: landed=$([ -e $ST/note-landed ] && echo sent || echo failed) sulphur=$([ -e $ST/note-sulphur ] && echo sent || echo failed)"
