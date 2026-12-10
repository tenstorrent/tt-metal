#!/usr/bin/env bash
# t1657, blx04 side: stage what the one timed ErosMax job needs on f201's FastH3 lane folder (/home/smarton/fasth3-f201
# only; no sudo, nothing of the serving project's or Quad's touched; copies at nice 19 and idle I/O on both ends).
# Usage: stage1657f.sh leaves | small | check
#   leaves  the ErosMax transformer leaves (531 files, 39 GB) in parallel streams (the route gives about 0.5 MB/s a
#           stream and scales with streams), into a .part folder that is renamed once every file's size matches.
#   small   the trees 48f9f6a47a13 and c66a4ba22f62 (Python only, against the lane's tree as basis), the two ltx_server
#           copies, the driver and the tasks file.
#   check   exit 0 once both are whole on the box.
# A rerun resumes. The weights file v1t.safetensors is read in place from the serving project's store on f201
# (same sha256 as blx04's); nothing is written or linked there.
set -u
BOX=f201; T=/home/smarton/fasth3-f201; P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1657
SRC=/home/smarton/fasth3/data/t807/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
DSTP=$T/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln; DST=$DSTP/TP4_0_SP8_1_mesh4x8_bf16
W=$R/stage-f201; N=${T1657_STREAMS:-16}; ROUNDS=${T1657_ROUNDS:-40}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS=(nice -n 19 ionice -c3 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
mkdir -p $W
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
rssh() { local i; for i in 1 2 3 4 5; do $SSH $BOX "$1" && return 0; sleep 20; done; return 1; }

case "${1:-}" in
leaves)
  if rssh "test -e $DST/cache_dict.json && test -e $T/DONE-t1657-leaves"; then say "LEAVES_OK already whole"; exit 0; fi
  [ -e $SRC/cache_dict.json ] || { say "LEAVES_INPUT no leaves at $SRC"; exit 3; }
  (cd $SRC && find . -type f -printf '%s %P\n' | sort -k2) > $W/want.txt
  [ -z "$(cd $SRC && find . ! -type f ! -type d | head -1)" ] || { say "LEAVES_INPUT a link or special file is in the leaves"; exit 3; }
  rm -f $W/list.*
  sort -rn $W/want.txt | awk -v n=$N -v w=$W '{b=0; for(i=1;i<n;i++) if (s[i]<s[b]) b=i; s[b]+=$1; print $2 > (w "/list." b)}'
  say "LEAVES start: $(wc -l < $W/want.txt) files, $(awk '{s+=$1} END {printf "%.1f", s/1e9}' $W/want.txt) GB, $N streams"
  rssh "mkdir -p $DST.part" || { say "LEAVES_ROUTE f201 does not answer"; exit 75; }
  r=0
  while :; do
    r=$((r + 1)); pids=()
    for l in $W/list.*; do
      "${RS[@]}" --files-from=$l $SRC/ $BOX:$DST.part/ > $l.log 2>&1 &
      pids+=($!)
    done
    bad=0; for p in "${pids[@]}"; do wait $p || bad=$((bad + 1)); done
    got=$($SSH $BOX "cd $DST.part && find . -type f -printf '%s %P\n' | sort -k2 | grep -v '\(^\|/\)\.[^/]*\.[A-Za-z0-9]\{6\}$'" 2>/dev/null)
    say "LEAVES round $r: $bad of ${#pids[@]} streams failed; on the box $(echo "$got" | awk '{s+=$1} END {printf "%.1f", s/1e9}') GB"
    if [ $bad = 0 ] && [ "$got" = "$(cat $W/want.txt)" ]; then break; fi
    [ $r -lt $ROUNDS ] || { say "LEAVES_FAILED after $r rounds"; exit 4; }
    sleep 30
  done
  rssh "test ! -e $DST && mv $DST.part $DST && touch $T/DONE-t1657-leaves" || { say "LEAVES_FAILED the rename"; exit 4; }
  say "LEAVES_OK $(wc -l < $W/want.txt) files, sizes equal"
  ;;
small)
  for c in 48f9f6a47a13 c66a4ba22f62; do
    [ -s $R/tree-$c/COMMIT ] || { say "SMALL_INPUT no tree copy $R/tree-$c"; exit 3; }
    if ! rssh "test -s $T/tree-$c/COMMIT"; then
      "${RS[@]}" -z --delete --copy-dest=$T/tree-ba296b215de6 --exclude='__pycache__' $R/tree-$c/ $BOX:$T/tree-$c.part/ > $W/tree-$c.log 2>&1 \
        || { say "SMALL_FAILED tree $c: $(tail -1 $W/tree-$c.log)"; exit 4; }
      rssh "mv $T/tree-$c.part $T/tree-$c" || exit 4
    fi
    say "SMALL tree-$c: $($SSH $BOX "cat $T/tree-$c/COMMIT")"
  done
  rssh "mkdir -p $T/in/t1657" || exit 4
  "${RS[@]}" -z --delete --exclude='__pycache__' --exclude='.git' $R/srv/ $BOX:$T/in/t1657/srv/ > $W/srv.log 2>&1 || { say "SMALL_FAILED srv"; exit 4; }
  "${RS[@]}" -z $P/t1657/drive_flash1657.py $BOX:$T/in/drive_flash1657.py.new > $W/drv.log 2>&1 || { say "SMALL_FAILED driver"; exit 4; }
  "${RS[@]}" -z $P/t1657/t1657.env $BOX:$T/tasks/t1657.env.new >> $W/drv.log 2>&1 || { say "SMALL_FAILED tasks file"; exit 4; }
  rssh "mv $T/in/drive_flash1657.py.new $T/in/drive_flash1657.py && mv $T/tasks/t1657.env.new $T/tasks/t1657.env && touch $T/DONE-t1657-small" || exit 4
  say "SMALL_OK $($SSH $BOX "sha256sum $T/in/drive_flash1657.py $T/tasks/t1657.env | cut -c1-16 | tr '\n' ' '")"
  ;;
check)
  rssh "test -e $T/DONE-t1657-leaves && test -e $DST/cache_dict.json && test -e $T/DONE-t1657-small && test -s $T/tree-48f9f6a47a13/COMMIT" \
    && { echo "STAGE_OK"; exit 0; }
  echo "STAGE_NOT_YET"; exit 1
  ;;
*) echo "usage: stage1657f.sh leaves|small|check"; exit 2 ;;
esac
