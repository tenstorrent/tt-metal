#!/usr/bin/env bash
# Lands the reviewed torch-thread cap on origin/ltx-rt and tells sulphur. Safe to run twice.
# Run inside a #725 run (needs TTP_RUN_DIR): the push reads the ponytail lane's verdict from it.
set -eo pipefail
root=/home/smarton/fasth3/tt-metal
wt=$root/tt-project/worktrees/t725
head=2aa2c934a839fc61d1d5f48c92c10f2f0fa50c55
base=e6de7f07de245f7d989cf8791633c572f1e4787b
sent=/home/smarton/fasth3/data/t725/sulphur-note.sent
: "${TTP_RUN_DIR:?run this inside a task run}"
tip() { git ls-remote https://github.com/tenstorrent/tt-metal ltx-rt | cut -f1; }

t=$(tip)
if [ "$t" = "$base" ]; then
    [ "$(git -C "$wt" rev-parse HEAD)" = "$head" ] || { echo "land725: worktree head is not $head"; exit 2; }
    # The lane's verdict on this exact head, from the cap's own review (run 2790), unedited.
    cp "$root/tt-project/state/runs/2790/ponytail.json" "$TTP_RUN_DIR/ponytail.json"
    (cd "$wt" && ttp push)
    t=$(tip)
fi
echo "land725: origin/ltx-rt tip $t"
# A tip that is neither the base nor the head means ltx-rt moved: the e2e no longer covers the landing head.
[ "$t" = "$head" ] || { echo "land725: NOT LANDED (tip is not $head)"; exit 3; }
if [ ! -e "$sent" ]; then
    ttp note --to sulphur --reply 3181292f3974fdde "ltx-rt is now at 2aa2c934a83: the MiniMax H3 pipeline call caps host torch at 8 threads. Output is bit-identical (10 of 10 10Eros clips, t2v and fl2v, on blx06) and it saves about 0.2 s per clip. Deploy it when it suits you; no env change is needed. The 10Eros LoFi default is NOT in this tip: it waits on a ref2v quality check. MINIMAX_H3_SDPA_MM_FIDELITY=lofi still turns LoFi on by hand, and base H3 and H3 Turbo are unchanged. [authored by AI]" | tee "$sent.tmp"
    mv "$sent.tmp" "$sent"
fi
echo "land725: LANDED $t; sulphur note: $(tr '\n' ' ' < "$sent" | cut -c1-200)"
python3 - "$t" "$sent" > "$TTP_RUN_DIR/result.json.tmp" <<'PY'
import json, sys
tip, note = sys.argv[1], open(sys.argv[2]).read().strip()
print(json.dumps({
    "status": "failed",
    "review_failure": "substantive",
    "outcome": "landed",
    "summary": (
        f"The 8-thread torch cap is on origin/ltx-rt: tip {tip} (passes review; review #723 passed it too). "
        "Its one e2e on the exact head, blx06 job 964, matched #707's hifi2 arm: 10 of 10 10Eros clips "
        "(t2v and fl2v, ex1/ex2, seeds 3 and 4, plus warm-ups) byte-identical in video and audio, ms per denoise "
        "step x0.999. #720 (c792a2c68de, LoFi default for 10Eros) fails review and is NOT landed: the default "
        "also turns LoFi on for 10Eros ref2v, which no quality check has judged (#707 covered only t2v and fl2v). "
        "No fix follow-up here: the owner is task #731 (10Eros H3 ref2v: LoFi ring quality check, then land the "
        "LoFi default). Sulphur was told: " + note[:300] + ". "
        "Closed blx06 machine changes #5633, #5635 and my own #5648. "
        "Video: /home/smarton/fasth3/data/t725/cmp/videos/cap/t2v_ex1_s3.mp4; still: "
        "/home/smarton/fasth3/data/t725/cmp/stills/cap_t2v_ex1_s3.png."),
    "conclusion": "Only the cap is on origin/ltx-rt; #720 is not. The e2e ran without the LoFi default, so it "
                  "was compared with #707's hifi2 arm, and matched it byte for byte.",
    "artifacts": ["/home/smarton/fasth3/tt-metal/tt-project/t725/chain725b.results",
                  "/home/smarton/fasth3/data/t725/cmp/table.txt",
                  "/home/smarton/fasth3/data/t725/cmp/videos/cap/t2v_ex1_s3.mp4",
                  "/home/smarton/fasth3/data/t725/cmp/stills/cap_t2v_ex1_s3.png"],
    "metrics": {"reviewed_head": "c792a2c68dee18810008a7963e2cf4060abc389b", "landed_tip": tip,
                "e2e_job": "blx06 964", "clips_byte_identical": "10 of 10", "ms_per_step_vs_707_hifi2": "x0.999",
                "machine_changes_closed": "5633, 5635, 5648"},
    "followups": [],
}, indent=1))
PY
mv "$TTP_RUN_DIR/result.json.tmp" "$TTP_RUN_DIR/result.json"
echo "land725: wrote $TTP_RUN_DIR/result.json"
