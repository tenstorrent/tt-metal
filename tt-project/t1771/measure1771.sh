#!/bin/bash
# measure1771.sh <label> [<label>...]     FastH3 task 1771: task 1712's model-free lines per seed for a finished pair
# measure1771.sh --foldD <label> [...]    after the VBench list was scored: line D folded into TABLE.md
#
# A label is a line of plans1771.txt (em-b1771, em-a1771, mys1771): the first mode of its plan is "as served", the
# second is the arm; `-w` warm-up clips are left out. A label whose plan is not complete in
# /home/smarton/fasth3/data/stream-3p2/out/<label>/ is skipped. A rerun skips what exists.
#
# Per label, in this order (task 1712's scripts are called as they are; none is changed or copied):
#   1. lines A, B1, B2 and the last-frame PSNR: tt-project/t1712/ruleA1712.sh, one call a clip, with A1712_D set to this
#      label's work folder (the script's own switch), then tt-project/t1712/lines1712.py and tmp/lines2dp.py
#   2. line B3 (first + last pairs only): tt-project/t1712/tmp/b3.py
#   3. line C: tt-project/t990/bgstab.py --one a clip, and --pairs for the seeds whose two cameras move (RULE.txt: else
#      "still camera")
#   4. line E stills: tt-project/t1712/stillsA1712.py (seed 44; M1771_STILLS_SEEDS="44 42 43" for all)
#   5. TABLE.md (table1771.py) and vbench.list for `tt-project/harness/bin/fasth3-score --list` (never started here)
#   6. playable pairs, as served left and arm right: tt-project/t1712/pairs1712.sh into
#      /home/smarton/fasth3/private/eros-mystic-levers/pair-<label>-s<seed>.mp4
#
# Which file is measured. Task 1712 measured one encode of the job's lossless frames (x264 veryfast crf 17) and never
# the tree's own mp4. With out/<label>/frames/<clip>.yuv there for all six clips (T1771_FRAMES_OK=1 chain1771.sh frames
# <box> <label>) ruleA1712.sh makes that encode itself and the rows are task 1712's kind ("frames"). Without them the
# tree's own mp4 is measured for both arms ("delivered") and TABLE.md says so in its head. The two never mix: each has
# its own work folder, measures/<label>/frames or measures/<label>/delivered. M1771_SRC=frames|delivered forces one.
#
# CPU: every batch runs through tt-project/harness/bin/fasth3-cpu, one at a time. ruleA1712.sh and pairs1712.sh call
# fasth3-cpu themselves, so THIS SCRIPT MUST NOT BE STARTED UNDER fasth3-cpu (the second call would wait for the first
# for ever); it refuses if it is. No ssh, no device, no lock, no scoring.
#
# Other folders, for a dry run: M1771_OUT, M1771_MEASURES, M1771_PLANS, M1771_PAIRS.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
T12=$P/t1712
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$P/harness/bin/fasth3-cpu
TAB=$P/t1771/table1771.py
OUTROOT=${M1771_OUT:-/home/smarton/fasth3/data/stream-3p2/out}
MR=${M1771_MEASURES:-/home/smarton/fasth3/data/stream-3p2/measures}
PLANS=${M1771_PLANS:-$P/t1771/plans1771.txt}
PAIRS=${M1771_PAIRS:-/home/smarton/fasth3/private/eros-mystic-levers}
PIC=${A1712_PIC:-/home/smarton/fasth3/data/t1431/frames/ex4-first.png}
LAST=${A1712_LAST:-/home/smarton/fasth3/data/t1431/frames/ex4-last.png}
E12=/home/smarton/fasth3/data/t1712/enc   # the folder pairs1712.sh writes under (fixed in that script)
DIMS=subject_consistency,background_consistency,imaging_quality
SRC_ASK=${M1771_SRC:-auto}
STILL_SEEDS=${M1771_STILLS_SEEDS:-44}

say() { echo "measure1771: $*"; }
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }

case $(readlink /proc/$$/fd/8 2>/dev/null) in
  */state/fasth3-score/cpu.t*) say "started under fasth3-cpu: refused (ruleA1712.sh and pairs1712.sh take that lock themselves)" >&2; exit 2 ;;
esac
FOLD=0
[ "${1:-}" = --foldD ] && { FOLD=1; shift; }
[ $# -ge 1 ] || { sed -n '2,3p' "$0" >&2; exit 2; }

# plan <label>: sets PRE AS_MODE ARM_MODE SEEDS (in the plan's order) and CLIPS (as served first, then the arm)
plan() {
  local label=$1 line t m s
  line=$(awk -v l="$label" '$1 !~ /^#/ && $2 == l { print $3; exit }' "$PLANS")
  [ -n "$line" ] || { say "$label: no line in $PLANS"; return 1; }
  case $label in em-*) PRE=em ;; mys*) PRE=mys ;; *) say "$label: neither em-* nor mys*"; return 1 ;; esac
  AS_MODE=; ARM_MODE=; SEEDS=(); CLIPS=()
  local as_seeds=() arm_seeds=() toks
  IFS=, read -ra toks <<< "$line"
  for t in "${toks[@]}"; do
    case $t in *-w) continue ;; esac
    m=$PRE-${t%-s*}; s=${t##*-s}
    case $s in ''|*[!0-9]*) say "$label: token $t has no seed"; return 1 ;; esac
    if [ -z "$AS_MODE" ] || [ "$m" = "$AS_MODE" ]; then AS_MODE=$m; as_seeds+=("$s")
    elif [ -z "$ARM_MODE" ] || [ "$m" = "$ARM_MODE" ]; then ARM_MODE=$m; arm_seeds+=("$s")
    else say "$label: more than two modes in the plan ($m)"; return 1; fi
  done
  [ -n "$ARM_MODE" ] && [ "${as_seeds[*]}" = "${arm_seeds[*]}" ] || { say "$label: the two arms do not have the same seeds"; return 1; }
  SEEDS=("${as_seeds[@]}")
  for s in "${SEEDS[@]}"; do CLIPS+=("$AS_MODE-s$s"); done
  for s in "${SEEDS[@]}"; do CLIPS+=("$ARM_MODE-s$s"); done
}

table() {  # table <label>: TABLE.md of the label's current kind of file, and the list of all labels
  local label=$1 src w
  src=$(cat "$MR/$label/SRC" 2>/dev/null) || { say "$label: not measured yet (no $MR/$label/SRC)"; return 1; }
  w=$MR/$label/$src
  $PY "$TAB" table "$label" "$src" "$w" "$OUTROOT/$label" "$AS_MODE" "$ARM_MODE" "$(IFS=,; echo "${SEEDS[*]}")" || return 1
  cp "$w/TABLE.md" "$MR/$label/TABLE.md.tmp" && mv "$MR/$label/TABLE.md.tmp" "$MR/$label/TABLE.md"
  say "$label: $MR/$label/TABLE.md"
}

one() {
  local label=$1 o=$OUTROOT/$1 c s src w n=0 bad=0 tag i rf la lb
  plan "$label" || return 1
  if [ $FOLD = 1 ]; then table "$label"; return; fi

  # the plan is complete: the chain's done file, every timed clip's mp4 and a timed row without error
  [ -e "$o/done" ] || { say "$label: no $o/done: plan not complete, skipped"; return 1; }
  for c in "${CLIPS[@]}"; do [ -s "$o/$c.mp4" ] || { say "$label: no $o/$c.mp4: skipped"; return 1; }; done
  $PY "$TAB" check "$o/results.jsonl" "${CLIPS[@]}" || { say "$label: results.jsonl not complete: skipped"; return 1; }

  for c in "${CLIPS[@]}"; do [ -s "$o/frames/$c.yuv" ] && n=$((n + 1)); done
  case $SRC_ASK in
    frames) [ $n = ${#CLIPS[@]} ] || { say "$label: M1771_SRC=frames but $n of ${#CLIPS[@]} frame files in $o/frames: skipped"; return 1; }; src=frames ;;
    delivered) src=delivered ;;
    *) if [ $n = ${#CLIPS[@]} ]; then src=frames; else src=delivered; fi ;;
  esac
  w=$MR/$label/$src
  mkdir -p "$w"/{outA,enc,measures,b3,bg,stills,vb} || return 1
  echo $src > "$MR/$label/SRC.tmp" && mv "$MR/$label/SRC.tmp" "$MR/$label/SRC"
  if [ $src = frames ]; then say "$label: measuring the one encode of the lossless frames (task 1712's kind of file) [$(now)]"
  else say "$label: NO LOSSLESS FRAMES ($n of ${#CLIPS[@]}): measuring the tree's own mp4, not task 1712's one encode [$(now)]"; fi

  # 1. lines A, B1, B2, last-frame PSNR: ruleA1712.sh, one clip a call, label = the clip so that a clip has its own file
  for c in "${CLIPS[@]}"; do
    rf=$w/measures/$c.rule.txt
    [ -e "$w/measures/$c.rule.ok" ] && continue
    [ -e "$rf" ] && mv "$rf" "$rf.partial.$(date +%s)"
    ln -sfn "$o" "$w/outA/$c"
    [ $src = delivered ] && [ ! -e "$w/enc/$c.mp4" ] && ln -s "$o/$c.mp4" "$w/enc/$c.mp4"
    A1712_D=$w A1712_PIC=$PIC A1712_LAST=$LAST bash "$T12/ruleA1712.sh" "$c" "$c"
    if [ -s "$w/enc/$c.mp4" ] && grep -q "static text" "$rf" 2>/dev/null && grep -Eq "frame 120 +vs frame 0 on still pixels" "$rf"; then
      touch "$w/measures/$c.rule.ok"; say "$label: lines A and B of $c read [$(now)]"
    else
      say "$label: lines A and B of $c FAILED (see $w/measures/$c.err)"; bad=1
    fi
  done
  : > "$w/$label.rule.txt.tmp"
  for c in "${CLIPS[@]}"; do [ -e "$w/measures/$c.rule.ok" ] && cat "$w/measures/$c.rule.txt" >> "$w/$label.rule.txt.tmp"; done
  mv "$w/$label.rule.txt.tmp" "$w/$label.rule.txt"
  $PY "$T12/lines1712.py" "$w/$label.rule.txt" > "$w/lines.txt.tmp" 2> "$w/lines.err" && mv "$w/lines.txt.tmp" "$w/lines.txt" \
    || { say "$label: lines1712.py failed (see $w/lines.err)"; bad=1; }
  $PY "$T12/tmp/lines2dp.py" "$w/$label.rule.txt" > "$w/lines2dp.txt.tmp" 2>> "$w/lines.err" && mv "$w/lines2dp.txt.tmp" "$w/lines2dp.txt"

  # 2. line B3, first + last pairs only
  case $AS_MODE in *ex4fl-*)
    for c in "${CLIPS[@]}"; do
      [ -s "$w/b3/$c.txt" ] || [ ! -s "$w/enc/$c.mp4" ] && continue
      $CPU $PY "$T12/tmp/b3.py" "$LAST" "$w/enc/$c.mp4" > "$w/b3/$c.txt.tmp" 2>> "$w/b3/err" && mv "$w/b3/$c.txt.tmp" "$w/b3/$c.txt" \
        || { say "$label: b3.py failed on $c"; bad=1; }
    done ;;
  esac

  # 3. line C: each clip alone, then the pairs whose two cameras move
  for c in "${CLIPS[@]}"; do
    [ -s "$w/bg/one-$c.jsonl" ] || [ ! -s "$w/enc/$c.mp4" ] && continue
    rm -f "$w/bg/one-$c.jsonl.tmp"
    $CPU $PY "$P/t990/bgstab.py" --one "$w/enc/$c.mp4" --out "$w/bg/one-$c.jsonl.tmp" --viz "$w/bgviz" > "$w/bg/one-$c.log" 2>&1 \
      && mv "$w/bg/one-$c.jsonl.tmp" "$w/bg/one-$c.jsonl" || { say "$label: bgstab --one failed on $c (see $w/bg/one-$c.log)"; bad=1; }
  done
  $PY "$TAB" campairs "$w" "$AS_MODE" "$ARM_MODE" "$(IFS=,; echo "${SEEDS[*]}")" > "$w/bg/pairs.txt"
  if [ -s "$w/bg/pairs.txt" ]; then
    $CPU $PY "$P/t990/bgstab.py" --pairs "$w/bg/pairs.txt" --out "$w/bg/pairs.jsonl" --viz "$w/bgviz" >> "$w/bg/pairs.log" 2>&1 \
      || { say "$label: bgstab --pairs failed (see $w/bg/pairs.log)"; bad=1; }
  fi
  say "$label: lines B3 and C read [$(now)]"

  # 4. line E stills, as task 1712 made them (the seed-44 clip of each arm unless M1771_STILLS_SEEDS says more)
  for s in $STILL_SEEDS; do
    for c in "$AS_MODE-s$s" "$ARM_MODE-s$s"; do
      [ -s "$w/stills/$c.png" ] || [ ! -s "$w/enc/$c.mp4" ] && continue
      $CPU $PY "$T12/stillsA1712.py" "$PIC" "$w/enc/$c.mp4" "$w/stills/$c.tmp.png" >> "$w/stills/log" 2>&1 \
        && mv "$w/stills/$c.tmp.png" "$w/stills/$c.png" || { say "$label: stills failed on $c"; bad=1; }
    done
  done

  # 5. the VBench list of line D (task 1712's three dimensions), this label's and all labels' in one file; the table
  : > "$MR/$label/vbench.list.tmp"
  i=0
  for c in "${CLIPS[@]}"; do
    if [ $i -lt ${#SEEDS[@]} ]; then tag=as; else tag=arm; fi
    s=${SEEDS[$((i % ${#SEEDS[@]}))]}; i=$((i + 1))
    [ -s "$w/enc/$c.mp4" ] || continue
    echo "$(readlink -f "$w/enc/$c.mp4") t1771-$label-$tag-s$s $DIMS $w/vb/vb-$tag-s$s.log" >> "$MR/$label/vbench.list.tmp"
  done
  mv "$MR/$label/vbench.list.tmp" "$MR/$label/vbench.list"
  cat "$MR"/*/vbench.list > "$MR/vbench.all.list.tmp" 2>/dev/null && mv "$MR/vbench.all.list.tmp" "$MR/vbench.all.list"
  table "$label" || bad=1

  # 6. playable pairs by pairs1712.sh (it calls fasth3-cpu itself). It writes $E12/<name>.mp4, so the name is the
  #    way from there to the pairs folder; its temporary file is $E12/pairs.tmp.<its pid>.mp4, removed here if it fails.
  mkdir -p "$PAIRS" || return 1
  case $label in   # the words on the two halves (pairs1712.sh's drawtext: no quote, colon, comma or percent sign)
    em-b1771) la="ErosMax as served 1 pass of 4"; lb="arm 3 small + 2 full" ;;
    em-c1771) la="ErosMax 4 small + 2 full"; lb="3 small + 2 full" ;;
    em-a1771) la="ErosMax as served 8 small + 3 full"; lb="arm same with refine denoise 0.2" ;;
    mys1771) la="Mystic as served 1 pass of 8"; lb="arm 8 small + 3 full" ;;
    *) la="as served ${AS_MODE#$PRE-}"; lb="arm ${ARM_MODE#$PRE-}" ;;
  esac
  for s in "${SEEDS[@]}"; do
    [ -s "$PAIRS/pair-$label-s$s.mp4" ] && continue
    [ -s "$w/enc/$AS_MODE-s$s.mp4" ] && [ -s "$w/enc/$ARM_MODE-s$s.mp4" ] || continue
    bash -c 'echo $$ > "$0"; exec bash "$@"' "$w/pairs.pid" "$T12/pairs1712.sh" \
      "$(realpath -m --relative-to="$E12" "$PAIRS/pair-$label-s$s")" \
      "$(readlink -f "$w/enc/$AS_MODE-s$s.mp4")" "$la seed $s" \
      "$(readlink -f "$w/enc/$ARM_MODE-s$s.mp4")" "$lb seed $s" \
      || { say "$label: pair of seed $s failed"; bad=1; rm -f "$E12/pairs.tmp.$(cat "$w/pairs.pid").mp4"; }
  done
  say "$label: done [$(now)]. Stills $w/stills, pairs $PAIRS. Line D: tt-project/harness/bin/fasth3-score --list $MR/$label/vbench.list (or $MR/vbench.all.list), then $0 --foldD $label"
  return $bad
}

rc=0
for label in "$@"; do one "$label" || rc=1; done
exit $rc
