#!/usr/bin/env python3
"""Write the hand-off file: mkresult.py <result.json> <head sha> <branch state sentence>."""
import json
import sys

# The inventory's counts: refs and tasks checked, landing records fixed.
REFS = 117
TASKS = 97
FIXED = 15
C = "https://github.com/tenstorrent/tt-metal/commit/"


def c(sha):
    return f"[{sha}]({C}{sha})"


def loc(sha):
    """A commit that is in the project's repository only (no branch on GitHub holds it): no link."""
    return f"local commit `{sha}`"


def message_text(branch_state):
    return f"""**Nothing was left to land.** No finished, reviewed fix of FastH3 sits off ltx-rt (tip {c('74d30a3909cd')}, checked 22:47 to 23:41 PST 12-06). So nothing was pushed to ltx-rt, no device job ran, and no pull request was opened or changed.

**What I checked.** {REFS} branches and archive tags of the last 21 days whose head is not on ltx-rt, and {TASKS} finished code tasks whose landing record did not read as landed, commit by commit against ltx-rt.

| class | refs | tasks |
|---|---|---|
| code already on ltx-rt under other commit ids | 54 | 13 |
| reviewed and passed, code not on ltx-rt (to land) | 0 | 0 |
| failed its review or its own rule, showed no gain, or paused study | 28 | 13 |
| held | 5 | 16 |
| branch of a draft PR to tt-metal main | 13 | 21 |
| notes only, no code | 17 | 34 |

**Records fixed ({FIXED}).** They read "dropped" although their code is on ltx-rt; each now reads as landed.
- task #647: {c('48aa8e0d444d')} (landed reworked).
- task #769: {c('006e48b30d37')} and {c('048cb852138d')}.
- task #1104: {c('1e65a37d3ef8')} and {c('2c54fa19e0')}.
- task #1327: {c('97b1dfc1ca')} and {c('91179de6a1')}. Its extra switch `MINIMAX_H3_FIRST_LATENT_HOLD=full` ({loc('08197d982817')}; no branch on GitHub holds it, so no link) stays off: it failed its rule on 5 seeds in task #1369.
- Also task #1022 ({c('4dd5215c522c')}), task #932 ({c('cc5324750d')}), task #706 ({c('5da8a9af63ee')}), task #701 ({c('284b9abc0a3c')}), task #702 ({c('3fc308b8b8e4')}), task #708 ({c('62b9774ca86f')}), task #720 ({c('837397d5d01e')}), task #722 ({c('6d1c59388101')}), task #822 ({c('6c2990900b6')}), task #858 ({c('006e48b30d37')}), task #1071 ({c('9e567e88e474')}).

**Held, not touched.**
- Sol on the last forward for the 10Eros-Max v1.0 low-step 10 s text cell ({loc('bd77b126e2a7')}, message id 1701).
- Every LTX branch (LTX stop, message id 978): those of tenstorrent/tt-metal PR 60209, tenstorrent/tt-metal PR 65293, tenstorrent/tt-metal PR 65294, tenstorrent/tt-metal PR 65295, tenstorrent/tt-metal PR 65339 and tenstorrent/tt-metal PR 66518.
- The draft PRs to main (tenstorrent/tt-metal PR 66680, tenstorrent/tt-metal PR 66703, tenstorrent/tt-metal PR 66861) were not changed: main needs your own word.

**Not landed: each failed its review or its own rule.** The coordinator decided at 23:30 PST 12-06 that none of these lands.
- task #791, row-parallel to_out (138 lines): its review, task #809, failed.
- task #900 (31 lines left off), task #901 (336 lines), task #924, task #925, task #926: sparse-ring and VAE-port study, paused by message id 1371, no review pass.
- task #913, a VAE decode cut: output not bit-identical (PSNR 57.8 dB).
- task #932's 10 s text default: failed the camera VBench gate (its 6 s default is landed).
- task #977: the user dropped its cell (message id 1532).
- task #1013: no cell holds on 20 seeds.
- task #1039's LCM default for the low-step ErosMax 8-forward job (15 lines): held, no pass (the sampler itself is landed as {c('044720054576')}).
- task #1189 and its landing copy task #1202: part (a) of its rule missed.
- task #1355's upscaler as a trace: no gain measured (6.81 to 6.87 s).
- task #1356, `MINIMAX_H3_LOWRES_KEYFRAME_CLEAN`: 3 of 10 seeds duck.
- task #1369 arm A: fails its rule on 5 seeds.
- task #721, task #732 (LoFi flags shelved by their stop rule), task #1161 (review round 2 failed).

**One decision open, for the coordinator: task #1405 part B** ({loc('f1bfedcc79a4')}, tag `archive/t1405-lengths-narrowing` in the project repository, on no GitHub branch; 14 lines, never reviewed). It narrows the tree's text-only prompt default for ErosMax start-picture jobs of 8 small + 3 full forwards at 1344x768 from every length to 5, 10 and 15 s. The coordinator asked me to land it if the reason for its hold of 05:15 PST 12-06 no longer stood. It still stands, so I did not commit or push it:
- The hold was the coordinator's own decision on these same rows; no clip was rendered since.
- The rows (blx04 job 271: low-step ErosMax, hedgehog start picture, seeds 42 and 43, same noise, two-seed mean, text alone against picture in the prompt): at 4, 6 and 8 s text alone keeps the background the same (kept_min 0.8650 / 0.8685, 0.8595 / 0.8535, 0.8550 / 0.8565), has 7.3%, 21.7% and 7.8% less fur flicker and loses no fur detail, but misses the leaves-flicker line by about 5% (0.014 grey levels) and at 6 s the sign-text line by 3.5%. At 15 s text alone holds every line.
- It is not a fix of what is served: serving sends the prompt key itself on every H3 job, at every length, so this tree default changes no served clip.
- Not known: more than two seeds or a second scene; these rows are one scene on blx04 only.
- It adds no speed default; no cell swims at 4, 6 or 8 s in either arm.
- My pick: keep the 05:15 PST decision. Landing it by the rule's letter is about one run (cherry-pick, CPU tests, review lane, one 600 s blx04 head test with a 5 s and a 6 s request, push).

**Corrections to my earlier notes of tonight.** The first inventory note named two commits as landed that are not on ltx-rt (f7838db0744, 2aa2c934a83); the right ones are in the list above. Three refs it put under "failed review" are in fact on ltx-rt (task #767 and task #840 as {c('5cb1f0c2f2ef')}, a draft of task #865 as {c('2bf2a954ea51')}). The line counts of task #791, task #900, task #901 and task #1039 were too high and are corrected above.

The full table is `scratch/INVENTORY.md` on the task branch `ttp/t1421-land-every-finished-reviewed-fix-still-o` (notes only; {branch_state})."""


def verdict_part(head, branch_state, message):
    return {
        "status": "done",
        "outcome": "kept",
        "no_push": "notes only: the inventory table, the posted notes and the scripts that made them; no code change",
        "summary": (
            "Inventory of 117 refs and 97 finished code tasks against origin/ltx-rt 74d30a3909cd: no finished, reviewed fix "
            "sits off ltx-rt (class b is empty), so nothing was landed, no device job ran and nothing was pushed to ltx-rt. "
            "15 landing records that read dropped although their code is on ltx-rt now read as landed (the four named: "
            "#647 as 48aa8e0d444d, #769 as 006e48b30d37, #1104 as 1e65a37d3ef8, #1327 as 97b1dfc1ca), each checked with "
            "`ttp landed --task`. Class d (Sol on the last forward bd77b126e2a7, every LTX branch) was not touched. The "
            "coordinator decided at 23:30 PST 12-06 that nothing of class c lands; for the one exception it named, task "
            "#1405 part B (f1bfedcc79a4), the reason for the 05:15 PST hold still stands (the coordinator's own decision on "
            "unchanged rows; serving sets the prompt key itself, so it is no fix of what is served), so its rows were posted "
            "(ROWS part-b, 23:39 PST) with no commit: the coordinator decides. Notes posted: ROWS landing-inventory 22:47, "
            f"ROWS landing-done 23:12, corrections 23:21 and 23:41 PST. Notes branch head {head}; {branch_state}."
        ),
        "message": message,
        "cells": {
            "inventory": "done: 117 refs (a 54, b 0, c 28, d 5, main 13, notes 17) and 97 tasks (a 13, b 0, c 13, d 16, "
            "main 21, notes 34) in scratch/INVENTORY.md; note ROWS landing-inventory 22:47 PST 12-06, corrected 23:21 and "
            "23:41 PST",
            "records-fixed": "done: 15 records now read 'is on origin/ltx-rt' (#647, #769, #1104, #1327, #1022, #932, #706, "
            "#701, #702, #708, #720, #722, #822, #858, #1071); #840, #977, #1369 stay abandoned",
            "landed-each": "done: nothing to land (class b is empty); no head-test job, no push; task #1405 part B "
            "f1bfedcc79a4 not landed: its hold of 05:15 PST 12-06 still stands, rows posted, the coordinator decides",
            "held-list": "done: class d (bd77b126e2a7 Sol on the last forward; LTX branches of draft PRs 60209, 65293, "
            "65294, 65295, 65339, 66518) untouched; class c list with reasons and true line counts in the message and in "
            "scratch/INVENTORY.md",
        },
        "self_check": "each of the 15 records re-read with `ttp landed --task`; every class c ref re-checked commit by "
        "commit (scratch/percommit.py), which moved three refs to class a and cut four line counts; no class b item "
        "found twice; part B's rows read from TABLE-LENGTHS.txt and serving's key from sulphur's newest local branch",
    }


def evidence_part(head):
    return {
        "artifacts": [
            "tt-project/worktrees/t1421/scratch/INVENTORY.md",
            "tt-project/worktrees/t1421/NOTES.md",
            "tt-project/worktrees/t1421/scratch/note-inventory.txt",
            "tt-project/worktrees/t1421/scratch/note-part-b.txt",
            "tt-project/worktrees/t1421/scratch/note-correction2.txt",
            "tt-project/worktrees/t1421/scratch/classify_refs.py",
            "tt-project/worktrees/t1421/scratch/percommit.py",
            f"branch ttp/t1421-land-every-finished-reviewed-fix-still-o at {head}",
        ],
        "metrics": {
            "refs_checked": REFS,
            "tasks_checked": TASKS,
            "class_b": 0,
            "landed": 0,
            "records_fixed": FIXED,
            "device_jobs": 0,
        },
        "tried": [
            {
                "title": "land task #1405 part B (f1bfedcc79a4: ErosMax 8+3 text-only default narrowed to 5, 10, 15 s)",
                "outcome": "shelved",
                "result": "not committed: the 05:15 PST 12-06 hold still stands (coordinator's own decision under message "
                "id 3135 on the rows of blx04 job 271; no clip since). Text alone at 4/6/8 s: kept_min 0.8650/0.8685, "
                "0.8595/0.8535, 0.8550/0.8565 (same), fur flicker -7.3%, -21.7%, -7.8%, leaves flicker +5.2%, +5.9%, +4.8% "
                "(L4 misses), sign text +3.5% at 6 s (L3 misses). Serving sends the key on every job, so nothing served "
                "changes. The coordinator decides.",
            },
            {
                "title": "land a class b item (reviewed pass, code off ltx-rt)",
                "outcome": "rejected",
                "result": "none exists: the spec's assumed member, #1327's MINIMAX_H3_FIRST_LATENT_HOLD=full, fails R1 on "
                "5 seeds (task #1369)",
            },
        ],
        "context_gaps": [
            "The spec assumed a class b member (#1327's =full switch); task #1369's rows had already failed it on 5 seeds.",
            "The 23:30 PST update called task #1405 part B 'the one fix of what is served'; sulphur's ltx_server/h3.py sets "
            "MINIMAX_H3_PROMPT_KEYFRAMES on every H3 job with no length in its table, so the tree default changes nothing "
            "served.",
            "The 05:15 PST 12-06 hold on part B was the coordinator's own decision on rows that have not changed; the "
            "update did not say what should count as the reason no longer standing.",
            "Consolidation archived many task branches as tags, while `ttp task superseded` needs a live branch: 11 "
            "records needed a temporary branch.",
        ],
    }


def followup_part():
    return {
        "followups": [
            {
                "title": "upstream: landing records of archived or partly landed tasks cannot be set right without "
                "workarounds; own-branch push fails when the leak scan's fetch of main's tip passes 180 s",
                "kind": "code",
                "spec": (
                    "Four tt-project gaps met in FastH3 task #1421 (12-06 PST). (1) `ttp task <project> superseded <id> "
                    "<sha> --ref <ref>` needs a live refs/heads/<branch> for the task, but branch consolidation archives "
                    "finished branches as tags (archive/t<N>-...): 11 records needed a temporary branch made from the tag "
                    "and deleted after. Accept the archive tag or the recorded head sha. (2) A repeated `superseded` for "
                    "the same (task, head, sha) cannot refresh its time (ON CONFLICT DO NOTHING, read from the code, not "
                    "run). (3) A task whose landed part is on the push branch and whose recorded head carries one further, "
                    "deliberately unlanded commit reads 'dropped' (#1327, #1022, #932): give the record a 'landed in part, "
                    "rest held' state so `ttp landed` does not flag it. (4) `ttp push --own` failed twice after its tests "
                    "passed: outscan.py's _fetch_stops fetches the remote HEAD tip this clone lacks with "
                    "fetch.negotiationAlgorithm=noop, which on tt-metal runs past STOP_FETCH_S = 180 (markers "
                    "tt-project/state/pushes/t1421-20261207-072206-590879.json and the try before it); it passed only "
                    "once another fetch had brought main's tip. Negotiate normally, or fetch the tip with --depth 1, or "
                    "raise the limit. Acceptance: a test per gap; (4) with a remote whose HEAD tip is absent locally."
                ),
            }
        ],
    }


def main():
    out, head, branch_state = sys.argv[1], sys.argv[2], sys.argv[3]
    message = message_text(branch_state)
    result = {**verdict_part(head, branch_state, message), **evidence_part(head), **followup_part()}
    json.dump(result, open(out, "w"), indent=1)
    print(len(message), "chars in message")


main()
