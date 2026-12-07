#!/bin/bash
# Model-free reporter for task 1417's CPU render queue. Read-only on the renders; ends when the queue job has ended.
# - per arm: one progress note with the projected end at its first kept forward, one more at its first full-size forward
# - obligation o569: a progress record at every kept forward or whole clip, and a state line when 100 minutes pass with none
# usage: watch1417.sh [hours to run, default 96]
R=/home/smarton/fasth3/tt-metal
T=/home/smarton/fasth3/data/t1417
RUN=$R/tt-project/state/runs/5116
S=$T/watch; mkdir -p "$S"
ttp=$R/tt-project/harness/bin/ttp
end=$(( $(date +%s) + ${1:-96} * 3600 ))
last=$(date +%s); seen=$(cat "$S/count" 2>/dev/null || echo -1)
while [ "$(date +%s)" -lt "$end" ]; do
  count=0; cur=""
  for OUT in "$T"/ref/*/; do
    OUT=${OUT%/}; key=$(basename "$OUT")
    n=$(ls "$OUT" 2>/dev/null | grep -c -E '^p[12]-fwd-[0-9]+\.json$|^done\.json$')
    count=$(( count + n ))
    [ -e "$OUT/done.json" ] || [ -e "$OUT/chain-failed" ] || cur=$key
    [ -s "$OUT/projection.txt" ] || continue
    p=$(cat "$OUT/projection.txt")
    if [ ! -e "$S/$key.note1" ]; then
      "$ttp" note "ROWS projection $key: authors' code on blx04's CPU (8 threads on shared cores), 4 s 1344x768: first forward kept; $p. Full-size forwards are an estimate until the first one is kept. Log: $OUT/pieces.log" > /dev/null 2>&1
      : > "$S/$key.note1"
    fi
    case $p in
      *"(estimate), decode"*) ;;
      *) if [ ! -e "$S/$key.note2" ]; then
           "$ttp" note "ROWS projection $key: first full-size forward kept; $p. Log: $OUT/pieces.log" > /dev/null 2>&1
           : > "$S/$key.note2"
         fi ;;
    esac
  done
  now=$(date +%s)
  if [ "$count" != "$seen" ]; then
    pk=${cur:-none}; pp=$(cat "$T/ref/$pk/projection.txt" 2>/dev/null)
    "$ttp" obligation progress o569 --task 1417 "task 1417 CPU reference renders: $count forwards and whole clips kept on disk under $T/ref; arm in work: $pk; $pp" > /dev/null 2>&1
    seen=$count; echo "$count" > "$S/count"; last=$now
  elif [ $(( now - last )) -ge 6000 ]; then
    pk=${cur:-none}
    "$ttp" obligation progress o569 --task 1417 "task 1417 CPU reference renders: no new forward in 100 minutes ($count kept); arm in work: $pk; its log last written $(date -u -d "@$(stat -c %Y "$T/ref/$pk/run.log" 2>/dev/null || echo 0)" +%H:%M) UTC; queue job $( [ -e "$RUN/queue1417b.rc" ] && echo ended || echo running)" > /dev/null 2>&1
    last=$now
  fi
  [ -e "$RUN/queue1417b.rc" ] && exit 0
  sleep 120
done
exit 0
