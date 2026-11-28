#!/bin/bash
# Task 878: remove exabox trees (git worktrees of /data/smarton/fasth3/t48) of finished tasks that no open
# task's scripts and no queued or running job of ours name. /data had 188k free inodes of 400M at 17:09 PST
# 11-27 and was losing about 6k a minute to other tenants; a built tree holds about 57k.
# One short ssh call per slice, so the exabox lock is free between slices; rm resumes where a slice stopped.
# The toolkit re-creates a tree (fh-sync.sh) and its build when a later run names it.
set -o pipefail
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t878; OUT=$T/trees-removed.txt; B=$ROOT/tt-project/harness/bin
trap 'echo "rc=$? $(date -u +%FT%TZ)" > "$T/rmtrees.done"' EXIT
REMOTE='F=/data/smarton/fasth3; W=$F/trees/$n; free() { df -i /data | tail -1 | tr -s " " | cut -d" " -f4; }
case $n in t789|t789b|t791|t793|t794|t800a|t806|t769b) ;; *) echo "REFUSE $n"; exit 9;; esac
if squeue -h -u $USER -o "%i %k" | grep -E "trees=([^ ]*,)?$n(,|\$)"; then echo "INUSE $n"; exit 8; fi
exec 9> $F/trees/.$n.lock; flock -n 9 || { echo "LOCKED $n"; exit 7; }
b=$(free); rc=0; [ ! -e $W ] || timeout 90 rm -rf --one-file-system $W || rc=$?
if [ ! -e $W ]; then rm -f $F/trees/.$n.built $F/trees/.$n.want $F/trees/.$n.share.lock; timeout 20 git -C $F/t48 worktree prune
  echo "GONE $n free_before=$b free_after=$(free) $(date -u +%H:%M:%SZ)"; exit 0; fi
echo "PARTIAL $n rc=$rc free_before=$b free_after=$(free) $(date -u +%H:%M:%SZ)"; exit 3'
for n in "$@"; do
  for try in 1 2 3 4 5 6 7 8 9 10 11 12; do
    out=$("$B/ttp" lock exabox -- timeout 150 "$B/fasth3-exabox-conn" ssh "n=$n; $REMOTE" 2>&1); rc=$?
    line=$(printf '%s\n' "$out" | grep -E '^(GONE|PARTIAL|INUSE|LOCKED|REFUSE) ' | tail -1)
    [ -n "$line" ] || line="no answer: $(printf '%s' "$out" | tail -1 | cut -c1-160)"
    echo "$(date -u +%H:%M:%SZ) $n try=$try rc=$rc $line" >> "$OUT"
    case $rc in
      0) "$B/ttp" progress report result --key "rmtree-$n" "$line" >/dev/null 2>&1 || true; break;;
      7|8|9) "$B/ttp" progress report refusal --key "rmtree-$n" "$line" >/dev/null 2>&1 || true; break;;
    esac
    [ "$try" != 12 ] || "$B/ttp" progress report failure --key "rmtree-$n" "not removed after 12 slices: $line" >/dev/null 2>&1 || true
    sleep 20
  done
done
exit 0
