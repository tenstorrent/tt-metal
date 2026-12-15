#!/bin/bash
# blockcopy1895.sh [LIST]: on the project host, the copy of each listed render's newest block state (order 6316 of
# 2026-12-15: a render saves its state after every transformer block, ref1517.py --block-state). LIST as for
# copy1895a.sh (lines `HOST CASE`; read again each round). Per line and round: one ssh that names the newest state
# with a .sha256 beside it and, when the project host does not hold it, hard-links it into the render folder's
# hold/ (the render keeps only its newest two, about two block times: the link keeps the bytes for a copy that takes
# longer; older links are removed); one rsync of that link (ttp copy, --partial: a cut copy goes on); a sha256 check
# here against the box's .sha256; the line `CASE FILE SHA256 HOST UNIX SECONDS BYTES` in state/CASE/BLOCK-SHA256; the
# newest two stay here. Writes only inside our render folders on the boxes (hold/). Ends when every listed render has
# DONE, when the list is empty, or when blockcopy.stop lies in the state folder; at most 40 h.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1895/author; LIST=${1:-$X/blockcopy1895.list}
S=/home/smarton/fasth3/data/t1895-author/state; T=/mnt/raid/smarton/fasth3-t1895
RSH="ssh -o BatchMode=yes -o ConnectTimeout=12"; TTP=$R/tt-project/harness/bin/ttp
say() { echo "[blockcopy1895 $(date -u +%FT%TZ)] $*"; }
mkdir -p $S
one() {  # one HOST CASE: rc 0 one state copied, 1 nothing new, 2 not reachable or a failed copy, 3 the render has DONE
  local A=$1 C=$2 sc s D out tag f h bytes have t0 dt
  sc=${C%-s*}; s=${C#*-s}; D=$T/ref-$sc-s$s; mkdir -p $S/$C; touch $S/$C/BLOCK-SHA256
  have=$(tail -1 $S/$C/BLOCK-SHA256 | cut -d' ' -f2); [ -n "$have" ] && [ -s "$S/$C/$have" ] || have=none
  out=$(timeout 60 $RSH $A "bash -s -- $D $have" <<'REMOTE'
cd "$1" 2>/dev/null || exit 0
[ -e DONE ] && echo DONE
f=$(ls blockstate-f?-b??.pt.sha256 2>/dev/null | sort | tail -1); f=${f%.sha256}
[ -n "$f" ] && [ -s "$f" ] || exit 0
[ "$f" = "$2" ] && exit 0
mkdir -p hold
for o in hold/blockstate-*; do [ -e "$o" ] && [ "$o" != "hold/$f" ] && rm -f "$o"; done
[ -e "hold/$f" ] || ln "$f" "hold/$f" 2>/dev/null || exit 0
echo "NEW $f $(cut -d' ' -f1 "$f.sha256") $(stat -c %s "hold/$f")"
REMOTE
  ) || return 2
  grep -q '^DONE$' <<< "$out" && return 3
  read -r tag f h bytes <<< "$(grep '^NEW ' <<< "$out" | head -1)"
  [ "${tag:-}" = NEW ] || return 1
  t0=$(date +%s)
  timeout 5400 $TTP copy -- rsync -a --partial -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $A:$D/hold/$f $S/$C/ > /dev/null 2>&1 ||
    { say "$C: the copy of $f from $A did not finish after $(( $(date +%s) - t0 )) s (it goes on next round, or with a newer state)"; return 2; }
  dt=$(( $(date +%s) - t0 ))
  if [ "$(sha256sum $S/$C/$f | cut -d' ' -f1)" = "$h" ]; then
    echo "$C $f $h $A $(date +%s) $dt $bytes" >> $S/$C/BLOCK-SHA256
    say "$C: $f copied from $A in $dt s ($bytes bytes), sha256 ${h:0:16} equal to the box"
    ls $S/$C/blockstate-f?-b??.pt 2>/dev/null | sort | head -n -2 | while read -r o; do rm -f "$o"; done
    return 0
  fi
  say "$C: $f differs from the box's sha256: removed"; rm -f $S/$C/$f; return 2
}
end=$(( $(date +%s) + 144000 ))
while [ "$(date +%s)" -lt $end ]; do
  [ -e $S/blockcopy.stop ] && { say "blockcopy.stop is here: leaving"; exit 0; }
  open=0; lines=0; new=0
  while read -r A C _; do
    case $A in ''|\#*) continue ;; esac
    lines=$((lines + 1))
    one $A $C < /dev/null; r=$?
    [ $r = 3 ] || open=$((open + 1))
    [ $r = 0 ] && new=1
  done < <(grep -v '^ *#' "$LIST" 2>/dev/null)
  [ $lines -gt 0 ] && [ $open = 0 ] && { say "every listed render has DONE"; exit 0; }
  [ $new = 1 ] || sleep 45
done
say "40 h are over: leaving"; exit 0
