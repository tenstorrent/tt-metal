#!/bin/bash
# t1842: after device job t1842-je (landed head dc803793a692, broker job 059 on yyz2-d30u08). Checks that the reference
# clips are byte-equal to task 1809's, then moves the serve line, tells sulphur and posts the notes; adds the 4-forward
# VBench verdict to the rows file once the scoring list is in. Each step runs once; run it again to finish what is left.
# Use: bash scratch/after-je.sh [--dry]     (--dry prints what it would do and changes nothing)
set -u
ROOT=/home/smarton/fasth3/tt-metal; W=$ROOT/tt-project/worktrees/t1842; L=$W-land
D=/home/smarton/fasth3/data/flash-ref-overhead; F=/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
RUN=$ROOT/tt-project/state/runs/7235
NEW=dc803793a692cd7a798dd01f82ce621a649d01b4; N12=${NEW:0:12}
DRY=${1:-}
cd "$W" || exit 2
run() { if [ -n "$DRY" ]; then echo "DRY: $*" | cut -c1-200; else "$@"; fi; }

# 1. the device check
if [ ! -e $D/after-je.serve ]; then
  res=$(cat $D/jobs/t1842-je.res 2>/dev/null) || { echo "RESULT job je has no result file yet: nothing done"; exit 1; }
  rows=$(python3 scratch/rows1842.py tree-$N12 cs c a 2>/dev/null)
  same=$(echo "$rows" | grep -c '"same": true'); differ=$(echo "$rows" | grep -c '"same": false')
  ref=$(echo "$rows" | grep -E '^(cs|c) ' | grep -c '"same": true')
  echo "CHECK je res '$res': clips byte-equal $same (voice + sheet $ref), differing $differ"
  if [ "$differ" -ne 0 ] || [ "$ref" -lt 6 ]; then
    echo "RESULT device check of $N12 not passed: serve line held, sulphur not told"; exit 3
  fi
  # 2. the serve line: only forward, with a backup
  git -C "$L" fetch -q origin ltx-rt 2>/dev/null
  old=$(sed -n '1s/^serve: \([0-9a-f]\{40\}\).*/\1/p' $F)
  [ -n "$old" ] || { echo "RESULT serve line unreadable: held"; exit 3; }
  t=$(TZ=America/Los_Angeles date +%H:%M)
  if [ "$old" = "$NEW" ] || git -C "$L" merge-base --is-ancestor $NEW "$old" 2>/dev/null; then
    line="the serve line is at ${old:0:12}, which holds $N12"
  elif git -C "$L" merge-base --is-ancestor "$old" $NEW 2>/dev/null; then
    if [ -z "$DRY" ]; then
      cp -p $F $F.bak-1214-t1842 && cp -p $F $F.t1842.tmp || { echo "RESULT serve backup failed: held"; exit 3; }
      { echo "serve: $NEW  # moved $t PST 12-14: a Flash reference job sends and projects 8192 condition rows, not the cap's 149632 (device check t1842 job je, broker job 059 on yyz2-d30u08: $same clips byte-equal to before)"
        sed '1d' $F; } > $F.t1842.tmp && mv -f $F.t1842.tmp $F || { echo "RESULT serve write failed: held"; exit 3; }
    fi
    run ttp note "SERVE line: ${old:0:12} -> $N12 at $t PST"
    line="serve line moved ${old:0:12} -> $N12 at $t PST 12-14"
  else
    echo "RESULT serve line ${old:0:12} is not an ancestor of $N12: held"; exit 3
  fi
  M="Please warm one Flash reference job (voice or picture sheet) at load once you serve ltx-rt $N12: $line. What it does: a Flash job with a reference sends and projects 8192 condition rows, not the cap's 149632. Set-up before the first forward 0.19 -> 0.09 s, about 0.10 s a clip; $same clips on this head are byte-equal to before. The first request of a condition buffer runs untraced once and releases the denoise traces once; a reference of more than 8192 rows (a long video) takes a second buffer with its own first request. No new key. Also: Flash picture-sheet jobs of 4 forwards run with the fast table since a3d221d5324c: 0.66 s a clip faster, but their sound reads 1.1-1.2 dB quieter on 2 of 3 seeds (limit 1.0 dB; picture lines hold). Voice jobs of 4 forwards: 0.74 s faster, sound within 1.0 dB. A narrowing for sheet jobs is a follow-up; MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load turns every floor off. [Authored by AI]"
  echo "sulphur note: ${#M} characters"
  [ ${#M} -le 1000 ] || { echo "RESULT sulphur note too long"; exit 3; }
  if [ -z "$DRY" ]; then
    out=$(ttp note --to sulphur "$M" 2>&1); id=$(echo "$out" | grep -oE '\b[0-9a-f]{16}\b' | head -1)
    echo "$out" | tail -1 | cut -c1-200
    ttp note "SENT flash ref pieces: ${id:-no id, see the line above}"
    echo "$line | sulphur note ${id:-?} | clips byte-equal $same" > $D/after-je.serve
    echo "- Device check of $N12 (job je, broker job 059 on yyz2-d30u08): $same clips byte-equal to task 1809's (voice + sheet $ref); $line; sulphur note ${id:-?}." >> $D/ROWS-floor.md
  fi
fi
[ -e $D/after-je.serve ] && echo "SERVE $(cat $D/after-je.serve)"

# 3. VBench line of rule 1809 at 4 forwards, once the scoring list is in
if [ ! -e $D/after-je.vb ]; then
  if [ "$(cat $RUN/t1842-vb.rc 2>/dev/null)" = 0 ]; then
    v=$(cd $ROOT && python3 -I tt-project/t1842/judge1842.py 2>/dev/null | grep '^VERDICT' | cut -c1-300)
    echo "$v"
    if [ -z "$DRY" ] && [ -n "$v" ]; then
      { echo "- Rule 1809 at 4 forwards with the VBench rows in (judge1842.py):"; echo "$v" | sed 's/^/  /'; } >> $D/ROWS-floor.md
      echo "$v" > $D/after-je.vb
    fi
  else
    echo "VB scoring list not in yet (rc file: $(cat $RUN/t1842-vb.rc 2>/dev/null || echo none))"
  fi
else
  cat $D/after-je.vb
fi
echo "RESULT ok"
