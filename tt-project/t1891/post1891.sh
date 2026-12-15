#!/bin/bash
# t1891 after-landing notes (run 7542). Model-free: postwait.sh (detached, run 7552) runs it once land1891.sh ended.
# Sends no device job, pushes nothing, leaves the serve file alone (a run moves its line 1).
# If land1891.sh landed the fix: the ROWS note to the serving project (reply 7879e336769ab439), the landed
# note to ltx-rt-mac (reply aeee52ee9f426306) and p1's box hours. Each goes once (markers in tmp/land1891).
# Lines start with POST1891. Exit 0: told, or told before. 3: the land driver did not land. 4: it left no rc.
# 5: a note was not sent.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
W=$ROOT/tt-project/worktrees/t1891
OUT=${T1891_LAND_OUT:-$W/tmp/land1891}
LAND=${T1891_POST_LAND:-$ROOT/tt-project/state/runs/7542/t1891-land3}
CH=${T1891_LAND_CH:-$ROOT/tt-project/state/runs/7542/t1891-p1r2b}
HEAD_WANT=95f258fedcf18542fb8cc8d0e1759deefda25963
DRY=${T1891_POST_DRY:-}
say() { echo "POST1891 $*"; }

[ -s "$LAND.rc" ] || { say "stop: the land driver left no rc at $LAND.rc"; tail -n 3 "$LAND.log" 2>/dev/null | cut -c1-400; exit 4; }
rc=$(head -n 1 "$LAND.rc" | tr -dc '0-9')
if [ "$rc" != 0 ] || [ ! -s "$OUT/landed" ]; then
  say "stop: the land driver ended rc ${rc:-unread} and did not land; its last lines:"
  grep '^LAND1891' "$LAND.log" | tail -n 4 | cut -c1-700
  exit 3
fi
read -r landed tip when < "$OUT/landed"
s=${landed:0:12}
line=$(grep -E '^CHAINPOST p1(r2|r3)? rc: 0 ' "$CH.log" | tail -n 1)
secs=$(echo "$line" | awk '{print $5}' | tr -dc '0-9')
job=$(grep -E '^JOB [0-9]+' "$CH.log" | tail -n 1 | awk '{print $2}')
n=$(grep '^SAME ' "$OUT/sum.txt" | tail -n 1 | grep -o '"clips": [0-9]*' | grep -o '[0-9]*$')
[ -n "$secs" ] && [ -n "$job" ] && [ -n "$n" ] || { say "stop: p1's row is not readable (seconds '${secs:-}', job '${job:-}', clips '${n:-}')"; exit 5; }
if [ "$landed" = "$HEAD_WANT" ]; then
  head_words="on this exact head (broker job $job, $secs s; the head's Python on a build of 91b739f8f40b)"
else
  head_words="on ${HEAD_WANT:0:12}, the head before the push rebased it to $s (broker job $job, $secs s; that head's Python on a build of 91b739f8f40b)"
fi

first=""
case "$line" in "CHAINPOST p1r"*) first=" The first try of this job (377) ran 15 of 18 clips clean and was cut by the job's own time rule, not by a hang: it had 566 kernels to compile at its start." ;; esac
serving="ROWS hang fix, landed (task 1891): $s is on ltx-rt since $when (https://github.com/tenstorrent/tt-metal/commit/$s): tt_dit audio sends a halo row wider than a fabric packet in pieces. It is the fix for the hang of the reference voice encoder's time split at your 4352 B fabric packet. It switches nothing on: the 4x8 preset keeps the split off as since c1386094baad, so no served clip changes and you set no key. With MINIMAX_H3_AUDIO_T_SHARD=1 the split now runs at 4352 B without the hang.
Rows (yyz2-d30u08 broker, your device parameters: line fabric, 4352 B payload, l1_small 32768, 640 MiB trace region): the 18-clip hang sequence with the split on ran 18 of 18 clean $head_words.$first Before its rebase the same change ran it 18 of 18 in jobs 329 and 331, and 18 of 18 at 8192 B in job 359. Split on against split off of the same requests: 18 places, $n clips, no frame, no sound and no voice row differs.
reconcile: a new voice encodes in 0.67 s with the split off (0.69 s in your read) and in 0.115-0.116 s with the split on and this fix at 4352 B; the old split at 8192 B took 0.11 s, so sending the row in pieces costs nothing I can read.
gap: this commit changes no clip time. Open cut: the split on again in the 4x8 preset, about 0.55 s on a clip with a new voice (measured: 0.67 s against 0.115 s). It comes as a second small commit with Flash kept off (the Flash first + last + voice row is read: base, fix with the split off and fix with the split on are equal in every frame and sample); you get its commit.
Serve file: this note does not move line 1. Over c1386094baad the head also holds 91b739f8f40b (MeshDevice close; C++, needs a rebuild) and 866e64f2e43c (the voice encoder's projection). My next run looks at line 1 and tells you."

mac="Landed (task 1891, fix 1a): $s is on ltx-rt since $when (https://github.com/tenstorrent/tt-metal/commit/$s), the commit of my tell-first note 9e5e23035498215c: _t_neighbor_pad sends a halo row wider than the fabric payload in pieces. Files: models/tt_dit/layers/audio_ops.py and the new test models/tt_dit/tests/unit/test_audio_halo_row_split.py; nothing in the base pipeline file or the Flash files. The 4x8 preset stays unsharded and Flash keeps MINIMAX_H3_AUDIO_T_SHARD=0, so no Flash cell changes.
Both jobs the note named were clean: the 8192 B line job 359 (18 of 18) and the 18-clip job with the split on, 18 of 18 $head_words, each clip equal to its split-off twin by place ($n clips compared, nothing unequal).$first
The Flash first + last + voice row went to you as its own note (1aaaea91f48ac6d4): arms fA, fB and fC are equal in every array, frame and sample. Still to come: a second small commit that turns the 4x8 preset's split on with Flash kept off. I tell you first again before that push."

fail=0
send() { # <marker> <note id to answer> <text>
  [ -e "$OUT/sent.$1" ] && { say "$1: sent before"; return 0; }
  [ "${#3}" -le 3900 ] || { say "$1: the text has ${#3} characters, over 3900: not sent"; fail=5; return 0; }
  if [ -n "$DRY" ]; then say "dry $1 (${#3} characters, reply $2):"; echo "$3"; return 0; fi
  "$TTP" note --reply "$2" "$3" > "$OUT/note-$1.txt" 2>&1; c=$?
  # exit 3: the same note went before
  if [ $c = 0 ] || [ $c = 3 ]; then touch "$OUT/sent.$1"; say "$1: sent (rc $c) $(grep -o -E '\[note [0-9a-f]+\]|[0-9a-f]{16}' "$OUT/note-$1.txt" | head -n 1)"
  else say "$1: not sent (rc $c): $(tail -n 2 "$OUT/note-$1.txt" | tr '\n' ' ' | cut -c1-300)"; fail=5; fi
}
send serving 7879e336769ab439 "$serving"
send mac aeee52ee9f426306 "$mac"
if [ -z "$DRY" ] && [ ! -e "$OUT/sent.hours" ]; then
  "$ROOT/tt-project/harness/bin/fasth3-box-hours" add yyz2-d30u08 1891 "$secs" "p1 job $job exact head, split on, 18 clips" > "$OUT/hours.txt" 2>&1 \
    && touch "$OUT/sent.hours" || say "box hours for p1 not recorded: $(tail -n 1 "$OUT/hours.txt" | cut -c1-200)"
fi
[ $fail = 0 ] && say "done: $s told to the serving project and to ltx-rt-mac"
exit $fail
