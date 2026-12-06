#!/bin/bash
# Task #1380: run by the daemon (on_pass_cmd) once post job t1380post3 of run 5014 has ended. Model-free and safe to
# run twice. Only on the path the final texts were written for (the post job ended 0; st31, st4 and ero4 each have
# 6 dynamic_degree scores, all 0, and their rows and replies to sulphur are posted) it adds the motion scores to
# ANSWER.txt, files the receipts of o496 and o497 and writes the done hand-off kept in handoff-done.json. On any
# other path it prints why and exits 1, so a run words the missing shape by hand (STATE.md, "Next").
set -u
R=/home/smarton/fasth3/tt-metal
D=$R/tt-project/t1380
BT=/home/smarton/fasth3/private/blur-textonly
T=$R/tt-project/harness/bin/ttp
RC=$R/tt-project/state/runs/5014/t1380post3.rc
[ -n "${TTP_RESULT:-}" ] || { echo "TTP_RESULT is not set"; exit 1; }
[ -s "$RC" ] || { echo "post job t1380post3 has no rc file yet ($RC)"; exit 1; }
rc=$(head -c 8 "$RC" | tr -dc '0-9')
[ "$rc" = 0 ] || { echo "post job t1380post3 ended $rc (5 = a rule line misses, 3 = a shape lacks scores, 7 = 3 h limit, 4 = ttp failed, 6 = note too long): tail -c 1500 ${RC%.rc}.log"; exit 1; }
python3 -I "$D/finish1380.py" check || { echo "not the all-0 case: word the hand-off in a run"; exit 1; }
python3 -I "$D/finish1380.py" answer || { echo "ANSWER.txt addition failed"; exit 1; }
sha=$(cut -c1-16 "$BT/ANSWER.sha256")
ev496="task #1380 done: the card's text-only prompt against the tree's start-frame request on ErosMax, four shapes, three seeds, rule first (blx04 jobs 127, 129, 158). Blur: text-only does not gain the +0.3 fur line on any shape, so the picture in the prompt is ruled out as the cause of the softness against TT Console; full-fidelity matmuls gain chest fur +0.25/+0.10/+0.59 at 23.98 s against 14.19 s. Answer $BT/ANSWER.txt (sha256 $sha), tables $BT/{t10,st31,st4,ero4}/TABLE.txt, pairs $BT/t10/pairs"
ev497="task #1380 done: text-only keeps the background of ErosMax start-picture clips (8+3 kept 0.833 against 0.382, sign-text flicker 0.37 against 1.71; 4+3 kept 0.816 against 0.348), changes nothing on streams, and holds the motion lines on all four shapes (dynamic_degree 0 in every clip of both arms); stream seconds as served 9.56/9.84 s, 3+1 6.63/6.92 s against the 8.0 s target. Rows sent to sulphur as replies to note 225e7f3275c94fe1; key MINIMAX_H3_PROMPT_KEYFRAMES=0, https://github.com/tenstorrent/tt-metal/commit/3170ed33b257 . Answer $BT/ANSWER.txt (sha256 $sha)"
for o in o496 o497; do
    [ -e "$BT/receipt-$o.posted" ] && continue
    if [ $o = o496 ]; then ev=$ev496; else ev=$ev497; fi
    if "$T" obligation receipt --task 1380 $o "$ev" > "$BT/receipt-$o.out" 2>&1 || "$T" obligation receipt $o "$ev" >> "$BT/receipt-$o.out" 2>&1; then
        TZ=America/Los_Angeles date '+%H:%M PST %m-%d' > "$BT/receipt-$o.posted"
        echo "$o receipt filed"
    else
        echo "$o receipt failed: $(tail -c 300 "$BT/receipt-$o.out")"; exit 1
    fi
done
cp "$D/handoff-done.json" "$TTP_RESULT.tmp" && mv "$TTP_RESULT.tmp" "$TTP_RESULT" && echo "done hand-off written to $TTP_RESULT"
