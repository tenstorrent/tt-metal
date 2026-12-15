#!/bin/bash
# copy1895a.sh [LIST]: on the project host, the per-forward copy of task 1895's authors' CPU renders (coordinator's
# update of 2026-12-15 after yyz2-d30u08 was lost: each saved forward state is copied to the project host, resumable,
# sha256 checked). Each round (10 min) reads LIST again (lines `HOST CASE`, e.g. `yyz2-d26u08 ex2-s45`; # comments),
# so a render that moves box is a changed line, not a restart. Per line, one ssh at nice 19 / idle io that hashes
# the saved states not yet held here (forwardNN.pt, final-latents.pt, final-audio-latents.pt; progress.jsonl and
# run.log are copied unhashed), one rsync of those (ttp copy, --partial: a cut copy resumes), a sha256 check here against the
# box's own hash, then the line `CASE FILE SHA256 HOST UNIX` in state/CASE/SHA256. Reads the boxes only.
# A box that does not answer or cuts a copy gets no further try that round (one failed try a box in 10 minutes). Ends when every line's render has DONE on its box (after one last
# copy), when the list is empty, or when a file named copy.stop lies in the state folder; at most 40 h.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1895/author; LIST=${1:-$X/copy1895a.list}
S=/home/smarton/fasth3/data/t1895-author/state; T=/mnt/raid/smarton/fasth3-t1895
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=12"; TTP=$R/tt-project/harness/bin/ttp
say() { echo "[copy1895a $(date -u +%FT%TZ)] $*"; }
mkdir -p $S
one() {  # one HOST CASE: rc 0 nothing new, 1 not reachable or a failed copy, 2 the render has DONE and all is here
  local A=$1 C=$2 sc s D have out f h n=0 done_=0 bad=0
  sc=${C%-s*}; s=${C#*-s}; D=$T/ref-$sc-s$s; mkdir -p $S/$C; touch $S/$C/SHA256
  have=$(cut -d' ' -f2 $S/$C/SHA256 | sort -u | tr '\n' ' ')
  out=$(timeout 120 $SSH $A "cd $D 2>/dev/null || exit 0; [ -e DONE ] && echo DONE; for f in forward??.pt final-latents.pt final-audio-latents.pt; do [ -s \$f ] || continue; case ' $have ' in *\" \$f \"*) continue ;; esac; echo \"NEW \$f \$(nice -n 19 ionice -c3 sha256sum \$f | cut -d' ' -f1)\"; done") || return 1
  grep -q '^DONE$' <<< "$out" && done_=1
  while read -r tag f h; do
    [ "$tag" = NEW ] || continue
    timeout 900 $TTP copy -- rsync -a --partial -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $A:$D/$f $S/$C/ > /dev/null 2>&1 ||
      { say "$C: the copy of $f from $A did not finish (it resumes next round; no further try on $A this round)"; return 1; }
    if [ "$(sha256sum $S/$C/$f | cut -d' ' -f1)" = "$h" ]; then
      echo "$C $f $h $A $(date +%s)" >> $S/$C/SHA256; n=$((n + 1)); say "$C: $f copied from $A, sha256 ${h:0:16} equal to the box"
    else say "$C: $f differs from the box's sha256: removed, copied again next round"; rm -f $S/$C/$f; bad=1; fi
  done <<< "$out"
  if [ $n -gt 0 ] || [ $done_ = 1 ] || [ ! -e $S/$C/run.log ]; then   # the render's logs, unhashed (they grow)
    timeout 120 $TTP copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $A:$D/progress.jsonl $A:$D/run.log $S/$C/ > /dev/null 2>&1 || return 1
  fi
  [ $bad = 1 ] && return 1
  [ $done_ = 1 ] && return 2
  return 0
}
end=$(( $(date +%s) + 144000 ))
while [ "$(date +%s)" -lt $end ]; do
  [ -e $S/copy.stop ] && { say "copy.stop is here: leaving"; exit 0; }
  open=0; lines=0; down=" "   # down: the boxes with a failed try this round (one failed try a box a round)
  while read -r A C _; do
    case $A in ''|\#*) continue ;; esac
    lines=$((lines + 1))
    [ -e $S/$C/RENDER-DONE ] && continue
    case $down in *" $A "*) open=$((open + 1)); continue ;; esac
    one $A $C; r=$?
    [ $r = 1 ] && down="$down$A "
    if [ $r = 2 ]; then echo "$A $(date -u +%FT%TZ)" > $S/$C/RENDER-DONE; say "$C: the render has DONE on $A, its states are here"; else open=$((open + 1)); fi
  done < <(grep -v '^ *#' "$LIST" 2>/dev/null)
  [ $lines -gt 0 ] && [ $open = 0 ] && { say "every listed render has DONE and its states are here"; exit 0; }
  sleep 600
done
say "40 h are over: leaving"; exit 0
