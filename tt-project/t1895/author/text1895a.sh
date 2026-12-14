#!/bin/bash
# text1895a.sh noise SEED | text SCENE: on a render box that holds the text encoder (yyz2-d30u08), what the project
# host must not make (run 7447: no author code and no CPU work on the project host).
#   noise SEED   the start noise of SEED with our device tree's own noise call (noise1446.py over the staged tree
#                files at bd5ff4ccf50e) into made/noise-sSEED; prints the row hashes. Seed 45 is the check: its
#                hashes must equal the staged noise-s45/noise.json (made on the project host).
#   text SCENE   the authors' conditioner over prompt + first + last picture (ref1517.py flash --text-only, the line
#                of prep1895a.sh) into made/text-SCENE, then seed/SCENE/ and SEED-SCENE.sha256 on this box (a waiting
#                chain starts on it). The text encoder is checked against our list first (SHA256SUMS.h3-text).
# Env: CPUS (required), THREADS (default 8). nice 19, no chip access, no token; all files under this folder.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd); THREADS=${THREADS:-8}
export PATH=/usr/local/bin:/usr/bin:/bin
say() { echo "[text1895a $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/fasth3-t1895) ;; *) say "STOP: this is $T, not the task's folder"; exit 3 ;; esac
[ -n "${CPUS:-}" ] || { say "STOP: CPUS is not set"; exit 2; }
. $T/box.env
SHA=bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae; TREE=$T/tree-bd5ff4ccf50e
mkdir -p $T/home $T/made $T/run; cd $T/run
RUN="nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1"
hashes() { $VENV/bin/python -I -c 'import json, sys
t = json.load(open(sys.argv[1]))["tensors"]
print(" ".join(k + "=" + v["sha256"] for k, v in sorted(t.items())))' "$1"; }
case ${1:-} in
noise)
  K=${2:?seed}; case $K in 45|46) ;; *) say "STOP: seed $K is not 45 or 46"; exit 2 ;; esac
  (cd $T && sha256sum -c --quiet MANIFEST.sha256) || { say "STOP: the staged files differ from MANIFEST.sha256"; exit 3; }
  (cd $TREE && sha256sum -c --quiet SHA256SUMS) || { say "STOP: the tree files differ from their list"; exit 3; }
  O=$T/made/noise-s$K
  [ -s $O/noise.json ] || $RUN $VENV/bin/python -I -B $T/bin/noise1446.py --tree $TREE --commit $SHA --seed $K \
    --num-frames 243 --height 768 --width 1344 --keyframes 2 --out $O > $T/made/noise-s$K.log 2>&1 ||
    { say "STOP: noise of seed $K was not made: $(tail -n 1 $T/made/noise-s$K.log | cut -c1-200)"; exit 5; }
  say "noise s$K: $(hashes $O/noise.json)"
  if [ -s $T/noise-s$K/noise.json ]; then
    [ "$(hashes $O/noise.json)" = "$(hashes $T/noise-s$K/noise.json)" ] && say "noise s$K: equal to the staged noise-s$K (every tensor hash)" ||
      { say "STOP: noise s$K made here differs from the staged noise-s$K"; exit 5; }
  fi ;;
text)
  S=${2:?scene}; case $S in ex4|ex2|ex5) ;; *) say "STOP: scene $S is not ex4, ex2 or ex5"; exit 2 ;; esac
  bash $T/bin/job1895a.sh setup || { say "STOP: the set-up did not pass"; exit 5; }
  (
    flock 9
    [ -e $T/text-enc.ok ] || { (cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.h3-text) > $T/hash-text.log 2>&1 && touch $T/text-enc.ok; }
  ) 9> $T/text-enc.lock
  [ -e $T/text-enc.ok ] || { say "STOP: text encoder, tokenizer or processor in $M differ from our list (hash-text.log)"; exit 5; }
  say "text encoder: hashes to our list ($(grep -c . $T/bin/SHA256SUMS.h3-text) files, read in place)"
  O=$T/made/text-$S
  [ -e $O/TEXT-DONE ] || $RUN $VENV/bin/python -I -B $T/bin/ref1517.py flash --text-only --out $O \
    --prompt-file $T/in/$S-prompt.txt --image $T/in/$S-first.png --last-image $T/in/$S-last.png \
    --weights $W/fl2va_bf16 --model $M --hyperflow-src $SRC --seed 45 --height 768 --width 1344 \
    --num-frames 243 --lift-min-duration --threads $THREADS 2>&1 | grep -v -i "prompt:" | cut -c1-300
  [ -e $O/TEXT-DONE ] || { say "STOP: text state $S was not made"; exit 5; }
  mkdir -p $T/seed/$S; cp $O/text-state.pt $O/text-state.json $T/seed/$S/
  (cd $T && sha256sum seed/$S/text-state.pt seed/$S/text-state.json > SEED-$S.sha256.tmp && mv SEED-$S.sha256.tmp SEED-$S.sha256)
  say "text state $S: $(sha256sum $O/text-state.pt | cut -c1-64), in place for this box's renders" ;;
*) echo "usage: text1895a.sh noise SEED | text SCENE"; exit 2 ;;
esac
