#!/bin/bash
# t1101 host worker: everything of this task that runs on blx04's CPUs, one step at a time (it holds this task's one
# fasth3-cpu place for its whole life). A loop, every step resumable:
#   1. task 1100's verdict on the plain upscale, once its 'PLAIN UPSCALE' section is in the two-pass table:
#      both plain modes 'the learned upscaler is needed' -> plain.skip (no further plain second pass);
#      bicubic 'same as the learned upscaler' or 'keeps the fix' before any learned upscale started -> learned.skip;
#      anything else is written to verdict.read and changes nothing.
#   2. the plain upscale (plain1101.py, seconds) of every first-pass latent that has none
#   3. the export of every new clip (t1094/export1094.py unchanged: crc-checked lossless copy, then x264 veryfast crf 17)
#   4. the measures and tables (m1101.py), only once RULE.txt is written
#   5. the reports m1101.py leaves as report<N>.txt, sent once each
#   6. one learned upscale (t1094/upscale1094.py unchanged, about 9 min), hedgehog first
# It ends when the chain has ended and nothing is left to do, or after 6 h.
# Launch: ttp detach cpu1101 --idle-ok "waits on device jobs" -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1101/cpu1101.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1101; P=/home/smarton/fasth3/tt-metal/tt-project
SHA=ad0eadcc659256d492a62aac3f377238979c4ea8; O=$R/out/${SHA:0:12}-v1tm025
OUT=/home/smarton/fasth3/private/fine-noise/two-pass-short
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
W=/home/smarton/fasth3/data/t1037/dl-weights/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors
ST=$D/cpu1101.status; M=$D/cpu1101.done; rm -f "$M"
END=$(( $(date +%s) + 6 * 3600 ))
scr=$(mktemp -d); trap 'rm -rf "$scr"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $ST; }
note() { ttp note "task #1101 two-pass short recipe: $*" >> $D/cpu1101.log 2>&1 || true; }
cnt() { ls $O/$1 2>/dev/null | grep -c . || true; }
size_of() { case $1 in p4x896|p4x736) echo "1344 768";; *) echo "1024 768";; esac; }
mkdir -p $O $R/exports $R/measures

verdict() {
  [ ! -e $D/plain.skip ] && [ ! -e $D/learned.skip ] && [ ! -e $D/verdict.read ] || return 0
  local T=/home/smarton/fasth3/private/fine-noise/two-pass/TABLE.txt V=/home/smarton/fasth3/data/t1100/measures/verdict.txt b t
  grep -q 'PLAIN UPSCALE' $T 2>/dev/null || return 0
  awk '/PLAIN UPSCALE/ { on = 1 } on' $T > $D/plain-upscale.section.txt
  b=$(sed -n 's/^bicubic: //p' $V 2>/dev/null | head -1 | tr 'A-Z' 'a-z'); t=$(sed -n 's/^trilinear: //p' $V 2>/dev/null | head -1 | tr 'A-Z' 'a-z')
  if [ "$b" = "the learned upscaler is needed" ] && [ "$t" = "$b" ]; then
    echo "task 1100's verdict (section 'PLAIN UPSCALE' of the two-pass table, read $(now)): bicubic and trilinear: the learned upscaler is needed; plain clips rendered by then: $(cnt '2p-b-*.ok')" > $D/plain.skip
    say "verdict: the learned upscaler is needed (both plain modes): plain.skip written, $(cnt '2p-b-*.ok') plain clips rendered by now"
    note "task 1100's verdict is in (the learned upscaler is needed, bicubic and trilinear alike): plain second passes not yet rendered are skipped ($(cnt '2p-b-*.ok') of 14 rendered by $(now)); the learned arms go on"
  elif { [ "$b" = "same as the learned upscaler" ] || [ "$b" = "keeps the fix" ]; } && [ "$(cnt 'up-l-*.safetensors')$(cnt 'part-l-*.safetensors')" = 00 ] && [ ! -e $D/learned.started ]; then
    echo "task 1100's verdict (read $(now)): bicubic: $b; trilinear: $t; no learned upscale had started" > $D/learned.skip
    say "verdict: bicubic '$b': learned.skip written"
    note "task 1100's verdict is in (bicubic: $b): the learned arms are skipped, no learned upscale had started"
  else
    echo "bicubic: ${b:-none}; trilinear: ${t:-none}; learned upscales started: $(cnt 'up-l-*.safetensors'); read $(now): no skip" > $D/verdict.read
    say "verdict read, no skip: bicubic '${b:-none}', trilinear '${t:-none}'"
  fi
}
plain() {  # every first-pass latent without a plain upscale
  [ ! -e $D/plain.skip ] || return 0
  local f n arm key wh mode; mode=$(cat $D/plain.mode 2>/dev/null || echo bicubic)
  for f in $O/p1-*.safetensors; do
    [ -e "$f" ] || continue
    n=$(basename $f .safetensors); n=${n#p1-}; arm=${n%%-*}; key=${n#*-}
    [ ! -e $O/up-b-$n.safetensors ] || continue
    wh=$(size_of $arm)
    if (cd $scr && $PY -I $D/plain1101.py --in $f --out $O/part-b-$n.safetensors --width ${wh% *} --height ${wh#* } --mode $mode --threads 4 --log $D/plain.jsonl) >> $D/cpu1101.log 2>&1; then
      mv $O/part-b-$n.safetensors $O/up-b-$n.safetensors
    else say "plain upscale of $n failed: $(tail -1 $D/cpu1101.log | cut -c1-200)"; return 1; fi
  done
  if [ "$(cnt 'up-b-*.safetensors')" -ge 8 ] && [ ! -e $D/plain.noted ]; then
    date > $D/plain.noted; say "plain upscales: 8 of 8 ($mode)"
    note "the 8 plain ($mode) upscales are written $(now) (seconds each on the host); the plain second-pass job is queued next"
  fi
}
exports() {
  local a b
  a=$(cnt '2p-*.ok'); b=$(grep -c . $R/exports/index.jsonl 2>/dev/null || true)
  [ "$a" -gt "${b:-0}" ] || return 0
  [ "$a" != "$(cat $D/export.tried 2>/dev/null)" ] || return 0  # a failed export is not retried until a new clip is there
  (cd $scr && $PY -I $P/t1094/export1094.py $O $R/exports) >> $D/cpu1101.log 2>&1 || { say "export failed (rc $?) at $a clips: $(tail -1 $D/cpu1101.log | cut -c1-200)"; echo $a > $D/export.tried; return 1; }
  echo $a > $D/export.tried
  say "exports: $(grep -c . $R/exports/index.jsonl 2>/dev/null || true) of $a clips"
}
measures() {
  [ -e $D/m1101.py ] && [ -e $OUT/RULE.txt ] || return 0
  local k; k="$(grep -c . $R/exports/index.jsonl 2>/dev/null || true) $(cnt 'p1-*.safetensors') $(cat $D/chain1101.done 2>/dev/null) $(stat -c %Y $D/m1101.py)"
  [ "$k" != "$(cat $D/measure.tried 2>/dev/null)" ] || return 0
  (cd $scr && $PY $D/m1101.py) >> $D/m1101.log 2>&1 || say "m1101.py failed (rc $?): $(tail -1 $D/m1101.log | cut -c1-200)"
  echo "$k" > $D/measure.tried
}
reports() {
  local r
  for r in 1 2 2l; do
    [ -s $D/report$r.txt ] && [ ! -e $D/report$r.posted ] || continue
    if ttp notify --severity normal "$(cat $D/report$r.txt)" >> $D/cpu1101.log 2>&1; then now > $D/report$r.posted; say "report $r sent"
    else say "report $r not sent (ttp notify rc $?): left for the next session"; echo failed > $D/report$r.posted.failed; fi
  done
}
learned() {  # the next missing learned upscale, arm by arm, hedgehog then alley; returns 0 when it made one
  [ ! -e $D/learned.skip ] || return 1
  local key arm n wh t0
  for arm in p4x736 p4x640 p4x896 p8x640; do for key in fl-c4-s42 fl-ca-s6; do  # order of the 09:15 PST update
    n=$arm-$key
    [ -e $O/p1-$n.safetensors ] && [ ! -e $O/up-l-$n.safetensors ] || continue
    [ "$(cat $D/learned.failed 2>/dev/null | grep -cx "$n")" -lt 2 ] || continue
    wh=$(size_of $arm); t0=$(date +%s); date > $D/learned.started
    if (cd $scr && $PY -I $P/t1094/upscale1094.py --weights $W --in $O/p1-$n.safetensors --out $O/part-l-$n.safetensors --width ${wh% *} --height ${wh#* } --threads 4 --log $D/upscale.jsonl) >> $D/cpu1101.log 2>&1; then
      mv $O/part-l-$n.safetensors $O/up-l-$n.safetensors
      say "learned upscale $n: $(( $(date +%s) - t0 )) s; $(cnt 'up-l-*.safetensors') of 8"
      case "$(cnt 'up-l-*-fl-c4-s42.safetensors') $(cnt 'up-l-*.safetensors')" in
        "4 4") note "the 4 hedgehog learned upscales are written $(now) (host CPU, 4 threads; last one $(( $(date +%s) - t0 )) s); the alley's 4 follow";;
        "4 8") note "all 8 learned upscales are written $(now) (host CPU, 4 threads); the learned second-pass job is queued next";;
      esac
    else
      echo "$n" >> $D/learned.failed; rm -f $O/part-l-$n.safetensors
      say "learned upscale $n failed: $(tail -1 $D/cpu1101.log | cut -c1-200)"
    fi
    return 0
  done; done
  return 1
}
say "worker started"
while :; do
  verdict; plain; exports; measures; reports
  learned && continue
  if [ -e $D/chain1101.done ]; then
    exports; measures; reports
    say "worker done: chain ended $(cat $D/chain1101.done), exports $(grep -c . $R/exports/index.jsonl 2>/dev/null || true), clips $(cnt '2p-*.ok')"
    echo 0 > $M; exit 0
  fi
  [ "$(date +%s)" -lt $END ] || { say "worker stops after 6 h"; echo 8 > $M; exit 0; }
  sleep 20
done
