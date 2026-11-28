#!/bin/bash
# Task 910: free FastH3 inodes on exabox's /data (400M inodes, 100% used by all tenants; 378,549 free at 18:44 PST
# 11-27). Method of tt-project/t878/rmtrees.sh, one short ssh call per slice over the shared connection and under
# the project's exabox lock, so the lock is free between slices; rm resumes where a slice stopped.
# usage: rm910.sh <kind>:<name>...   The remote script refuses every target outside its own list:
#   tree:t772b       trees/t772b, a git worktree of /data/smarton/fasth3/t48 (only failed task #772's chain names it).
#                    Refused while a queued or running job of ours names it (squeue comment trees=) or its .lock is
#                    held; its .built file goes first, so no run takes a half-removed build for a built tree.
#   src:t417|t482|t496  <name>/src, the source and build tree (a worktree of t48) of an October task; its scripts,
#                    logs, results and bundle beside it stay. Refused while a job of ours runs from that folder.
#   jit:<name>       jit/<name>, the kernel cache of a tree that is gone (fh-h3-env.sh names it after the tree).
#                    Refused while the tree exists or a job of ours names it.
# The toolkit re-creates a tree (fh-sync.sh), its build and its kernel cache when a later run names it.
set -o pipefail
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t910; OUT=$T/removed.txt; B=$ROOT/tt-project/harness/bin
trap 'echo "rc=$? $(date -u +%FT%TZ)" > "$T/rm910.done"' EXIT
REMOTE='F=/data/smarton/fasth3; free() { df -i /data | tail -1 | tr -s " " | cut -d" " -f4; }
case $kind:$n in
  tree:t772b) W=$F/trees/$n;;
  src:t417|src:t482|src:t496) W=$F/$n/src;;
  jit:t769b|jit:t789|jit:t789b|jit:t791|jit:t793|jit:t794|jit:t806|jit:t772b) W=$F/jit/$n;;
  *) echo "REFUSE $kind $n"; exit 9;;
esac
q=$(squeue -h -u $USER -o "%i|%k|%Z|") || { echo "NOQUEUE $kind $n"; exit 6; }
case $kind in
  src) if grep -E "$F/$n(/|[|])" <<<"$q"; then echo "INUSE $kind $n"; exit 8; fi;;
  *) if grep -E "trees=([^ |]*,)?$n(,|[| ]|\$)" <<<"$q"; then echo "INUSE $kind $n"; exit 8; fi;;
esac
if [ $kind = jit ] && [ -e $F/trees/$n ]; then echo "REFUSE $kind $n: its tree exists"; exit 9; fi
if [ $kind = tree ]; then exec 9> $F/trees/.$n.lock; flock -n 9 || { echo "LOCKED $kind $n"; exit 7; }; rm -f $F/trees/.$n.built; fi
b=$(free); rc=0; [ ! -e $W ] || timeout 90 rm -rf --one-file-system $W || rc=$?
if [ ! -e $W ]; then
  [ $kind != tree ] || rm -f $F/trees/.$n.built $F/trees/.$n.want $F/trees/.$n.share.lock
  [ $kind = jit ] || timeout 20 git -C $F/t48 worktree prune
  echo "GONE $kind $n free_before=$b free_after=$(free) $(date -u +%H:%M:%SZ)"; exit 0; fi
echo "PARTIAL $kind $n rc=$rc free_before=$b free_after=$(free) $(date -u +%H:%M:%SZ)"; exit 3'
for kn in "$@"; do
  kind=${kn%%:*}; n=${kn#*:}
  if grep -qE "rc=0 GONE $kind $n " "$OUT" 2>/dev/null; then continue; fi  # a relaunch resumes
  for try in 1 2 3 4 5 6 7 8 9 10 11 12; do
    out=$("$B/ttp" lock exabox -- timeout 150 "$B/fasth3-exabox-conn" ssh "kind=$kind; n=$n; $REMOTE" 2>&1); rc=$?
    line=$(printf '%s\n' "$out" | grep -E '^(GONE|PARTIAL|INUSE|LOCKED|REFUSE|NOQUEUE) ' | tail -1)
    [ -n "$line" ] || line="no answer: $(printf '%s' "$out" | tail -1 | cut -c1-160)"
    echo "$(date -u +%H:%M:%SZ) $kn try=$try rc=$rc $line" >> "$OUT"
    case $rc in
      0) "$B/ttp" progress report result --key "rm910-$kind-$n" "$line" >/dev/null 2>&1 || true; break;;
      7|8|9) "$B/ttp" progress report refusal --key "rm910-$kind-$n" "$line" >/dev/null 2>&1 || true; break;;
    esac
    if [ -z "${line##no answer*}" ] && ! "$B/fasth3-exabox-conn" up >/dev/null 2>&1; then  # the shared connection is down: no fast retries
      "$B/ttp" progress report failure --key "rm910-conn" "the shared exabox connection is down at $kn try $try: relaunch rm910.sh once it is up" >/dev/null 2>&1 || true
      exit 75
    fi
    [ "$try" != 12 ] || "$B/ttp" progress report failure --key "rm910-$kind-$n" "not removed after 12 slices: $line" >/dev/null 2>&1 || true
    sleep 20
  done
done
exit 0
