#!/usr/bin/env python3
# t858: the two follow-up specs of #769's hand-off (run 3171), edited for the fix of review #852: the new code head,
# its two commits split by stage, the pick test on today's ltx-rt, and the fl2v check's line.
# Usage: python -I followups858.py "<fl2v line, e.g. 'fl2v checked on blx04 jobs 856, 858, ...: ...'>" > followups.json
import json
import sys

SRC = "/home/smarton/fasth3/tt-metal/tt-project/state/runs/3171/result.json"
AG = "models/tt_dit/models/transformers/minimax_h3/agmm_config.py"
TP = "models/tt_dit/tests/unit/test_minimax_h3_agmm_pins.py"


def swap(text, old, new):
    assert text.count(old) == 1, (text.count(old), old[:60])
    return text.replace(old, new)


land, pr = json.load(open(SRC))["followups"]
t = land["spec"]
t = swap(t, "Source: branch ttp/t769-10eros-max-non-attention-matmuls-user-97, code head 920286a01ad8,",
         "Source: branch ttp/t858-10eros-max-non-attention-matmuls-user-97 (#769's branch plus the fix of review #852, "
         "task #858), code head 9946d9659952,")
t = swap(t, "6416a68287ed, 5664d0bbdea5, b113066194dd\n",
         "6416a68287ed, 5664d0bbdea5, b113066194dd, then #858's 45abe222602b for its two stage 1 files only "
         f"(`git show 45abe222602b --format= -- {AG} {TP} | git apply --index -3 -`: the sixth pin override field and "
         "the pin tests review #852 cut)\n")
t = swap(t, "4b78db4b90bf, 7c2275e0acbe, 833ca7edf4e3, 9fc5df0709c0, 920286a01ad8\n",
         "4b78db4b90bf, 7c2275e0acbe, 833ca7edf4e3, 9fc5df0709c0, 920286a01ad8, then the rest of #858's 45abe222602b "
         f"(`git show 45abe222602b --format= -- . ':!{AG}' ':!{TP}' | git apply --index -3 -`: the `ep` line and the "
         "mode parametrize of test_ff_up_and_qkv_flags) and 9946d9659952 (a test docstring)\n")
a = t.index("Tested on 2026-11-27 09:40 PST:")
b = t.index("A whole-branch merge would conflict only")
t = t[:a] + (
    "Tested on 2026-11-27 10:35 PST on origin/ltx-rt 98bac7b10f3e (27 commits past #769's fork point: the sparse ring "
    "attention balance work, low-res first steps, the FastH3 4-step bundle loader), in a temp worktree with `cherry-pick "
    "-n`: the ten commits pick cleanly in history order (6416a68287ed 4b78db4b90bf 5664d0bbdea5 7c2275e0acbe "
    "b113066194dd 833ca7edf4e3 9fc5df0709c0 920286a01ad8 45abe222602b 9946d9659952), tree 2112de08aef2; grouped by "
    "stage as listed above, stage 1 gives tree 267cb9379719 (the two test files: 18 passed) and stage 2 the same final "
    "tree 2112de08aef2 (23 passed). The landing head's tree must equal the history-order pick's. #769's speed numbers "
    "predate ltx-rt's newer work. ") + t[b:]
t = swap(t, "(36 passed on 920286a01ad8, and on the pick onto aedc35557784 with",
         "(23 passed on 9946d9659952 after review #852's cuts, and on the pick onto 98bac7b10f3e with")
t = swap(t, "Look at the default clip's frames: no seams or artifacts.",
         "Look at the default clip's frames: no seams or artifacts. " + sys.argv[1])
t = swap(t, "Evidence: ", "Evidence: #858's NOTES.md (branch tip) for the fix and the fl2v check; ")
land["spec"] = t
land["title"] = "Land #769 with the fix of review #852 on ltx-rt: 10Eros-Max balanced pins and LoFi FF up/to_qkv (user #971, #308)"
pr["spec"] = swap(pr["spec"], "920286a01ad8", "9946d9659952") if pr["spec"].count("920286a01ad8") == 1 else pr["spec"]
json.dump([land, pr], sys.stdout, indent=1)
