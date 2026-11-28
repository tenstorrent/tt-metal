"""t977: write the hand-off (result.json).
  finish977.py <result.json to write> [results.jsonl]            once land977.sh has landed the commit and posted its notes
  finish977.py --ready <result.json to write> [results.jsonl]    before the landing: the push waits for the review
Reads /home/smarton/fasth3/data/t977/land/{landed.sha,landed.when,sent.*} and the device job's results.jsonl; without
--ready it refuses (exit 3) when the commit has not landed or a note step is missing. Run it in the task's worktree."""
import json
import os
import subprocess
import sys
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t977")
L = Path(os.environ.get("T977_LAND") or R / "land")  # T977_LAND: a dry run against another folder
ready = "--ready" in sys.argv
argv = [a for a in sys.argv[1:] if a != "--ready"]
out = Path(argv[0])
res = Path(argv[1]) if len(argv) > 1 else R / "out/cell/results.jsonl"
LAND = "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t977/tt-project/t977/land977.sh"
REFUSAL = (
    "ttp push: task #977's spec does not ask it to land on origin/ltx-rt, and a plain `ttp push` from its own branch "
    "ttp/t977-continue-10eros-max-10-s-text-cell-runs- would. Publish ttp/t977-continue-10eros-max-10-s-text-cell-runs- under its own "
    "name with `ttp push --own --detach`; only if the spec does ask to land on the push branch, say so with `ttp push --land --detach` | "
    "ttp push: task #977: `--land` needs a passed review of this exact commit (ad4804c33e), because this project's delivery has a "
    "review step (delivery.review_before_pr or delivery.push_branch), and no passed review covers it. Commit, run `ttp checks` and "
    "hand off; the review lands the change"
)
missing = [n for n in ("landed.sha", "landed.when", "sent.note", "sent.sulphur", "sent.gap", "sent.o93") if not (L / n).exists()]
if ready:
    sha, when = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(), ""
elif missing:
    print(f"finish977: not landed or a note step is missing: {missing}")
    sys.exit(3)
else:
    sha, when = (L / "landed.sha").read_text().strip(), (L / "landed.when").read_text().strip()
s = sha[:12]
recs = [json.loads(l) for l in res.read_text().splitlines() if l.strip()]
served = [r for r in recs if r.get("phase") == "seq"]
warm = [r for r in recs if r.get("phase") == "warm"]
job = recs[-1].get("job", "?")


def first(v):
    return v[0] if isinstance(v, list) and v else v


def walls(kind, frames):
    return [r["wall_s"] for r in served if (r["kind"], r["frames"]) == (kind, frames)]


def said(w):
    return " and ".join("%.2f" % x for x in w)


def kept(kind, frames):
    k = [(r.get("kept") or {}).get("mean") for r in warm if (r["kind"], r["frames"]) == (kind, frames)]
    return k[0] if k else None


def sparse(kind, frames):  # median sparse step of the served requests of a shape
    st = sorted(x for r in served if (r["kind"], r["frames"]) == (kind, frames) for x in (r.get("step_s") or [])[3:])
    return round(st[len(st) // 2], 3) if st else None


t10, i10, t6 = walls("text", 243), walls("image", 243), walls("text", 158)
l1 = sorted({first(r["l1"]["free"]) for r in served})
dram = sorted({first(r["dram"]["free"]) for r in served})
added = sum(r.get("programs_added") or 0 for r in served)
traces = sum(r.get("traces_added") or 0 for r in served)
k10, ki, k6 = kept("text", 243), kept("image", 243), kept("text", 158)
load = [r.get("load1") for r in served]
gap_left = round(12.70 - 3.7, 1)
last_warm = warm[-1]
dram_fell = first(last_warm["dram"]["free"]) - first(served[0]["dram"]["free"])
l1_same = first(last_warm["l1"]["free"]) == l1[0] and len(l1) == 1
lead = (
    f"Not landed yet: the change is ready as {s} (one commit on origin/ltx-rt 955a0ebe2aa, +198/-75, 7 files), and the push was "
    f"refused at 10:21 PST 11-28, in full: \"{REFUSAL}\". So the review lands it. After its push one command posts what this task "
    f"owes (the `landed:` note, the note to sulphur with the commit, settings, off switches and warm-up, the gap row 10pct-kept "
    f"0.55 s, o93's progress): `bash {LAND}`; it finds the commit on origin/ltx-rt by subject and patch (or takes its sha as an "
    "argument) and posts each note once. Run before the push from a run whose ponytail.json passes this head, it also does the "
    "push: it re-checks the device job, the judge and that no landing edits this change's files. "
    "What the commit does: "
) if ready else f"Landed {s} on ltx-rt at {when}: "

summary = (
    lead + "with H3_SOL_ATTN, H3_SOL_TAU and H3_SOL_POOLED all unset, a 10Eros-Max (v1t, v1tm) "
    "text job over 6 s up to 10 s runs Sol at tau 1.97 with the pooled term off; image and reference jobs, clips of 6 s and "
    "shorter and clips over 10 s run as before. Off switches: H3_SOL_TAU or H3_SOL_POOLED set (the cell is off), H3_SOL_ATTN=1 "
    "(the plain preset, tau 1.13), H3_SOL_ATTN=0 (dense). "
    "Step 1: motion_smoothness on 5 seeds reads dense 0.9911, arm 0.9914, gap +0.0003 against dense's seed sd 0.0005: within "
    "spread, so 4 of 4 VBench dimensions pass; the rows are on the sheet /home/smarton/fasth3/private/sol10-text-9pct-sheet/index.html. "
    f"Device proof on {'this head' if ready else 'the landed code'} (blx04 broker job {job}, preemptable, limit 600 s, one model load, v1t, 8 forwards, no H3_SOL_* "
    f"setting; warm text 10 s, image 10 s, text 6 s, then each served twice): text 10 s {said(t10)} s (#946: 12.70 s; the preset in "
    f"#960 job 077: 13.43 s), image 10 s {said(i10)} s (preset 13.93 s), text 6 s {said(t6)} s (preset 7.25 s); the {len(served)} served "
    f"requests added {added} programs and captured {traces} traces; free L1 {l1} B over the served requests, "
    f"{'the same as' if l1_same else 'NOT the same as'} after the last warm gen; free DRAM {dram} B over them, {dram_fell / 1e6:.1f} MB "
    "under the last warm gen: the first served request wrote the 8-forward schedule's AdaLN table (72 rows, 0.39 s before its "
    "first step, which is why it took 13.24 s) because my warm gens ran 4 forwards; a warm gen at the served forwards holds it; "
    f"kept share {k10} on text 10 s, {ki} on image 10 s, {k6} on text 6 s; sparse step {sparse('text', 243)} s in the cell against "
    f"{sparse('image', 243)} s on the image job's preset. "
    + ("" if ready else "Notes sent: `landed:`, sulphur (commit, settings, warm-up), the gap row 10pct-kept 0.55 s, and o93's progress.")
    + "\n"
    f"gap: the 10 s text clip takes 12.70 s (#946 job 048, 3 x 1779 ms + 5 x 1128 ms + 1.73 s of other stages; {said(t10)} s in job "
    f"{job} at host load {min(load)}-{max(load)}) against the 3.7 s target: {gap_left} s left at 8 forwards. This cut: 0.55 s measured "
    "against the preset's 13.25 s. Open cuts, seconds per 10 s clip at 8 forwards (tt-project/t879/GAP.md): 4 forwards instead of 8, "
    "5.7 s measured (#893, #948; halves every per-step cut); low-res first steps, 1.4 s (first 2) to 3.0 s (first 4) measured, 0 s "
    "landed at 10 s so far; plan cache inside the op, at most 0.53 s estimated (#901); member tables, 0.08-0.16 s estimated (#904)."
)
self_check = (
    "Host tests on ad4804c33efe: the affected test files by exact id, 297 passed, 15 subtests; the new tests "
    "fail on the base (ImportError: SolTextCell). `ttp checks --target origin/ltx-rt`: 4 checks passed; its own rerun of the 5 added "
    "tests was SKIPPED (its check script collects none of them), not passed. Lean-code review by a fresh opus agent given only the spec "
    "and the diff (+198/-75, 7 files): pass, no block; its notes are in tt-project/t977/ponytail-ad4804c33efe.json. "
    "Not verified or changed after the fact: (1) denoise tracing is quad-only, so on blx04's 4x8 the trace counts are 0 by "
    "construction: the third trace at the 10 s rung is covered by host tests only, not by a device run. (2) I widened one of my own "
    "judge checks after job 129 failed it: the image job's kept share read 0.2436 against my 0.20 +-0.04; an image job keeps 2867 "
    "sink rows against a text job's 843 and base-code records at tau 1.13 read 0.19-0.27, so the band for image jobs is now "
    "0.19-0.28. The image job's attention line (tau 1.13, pooled term on), its variant and its clip time say it is on the unchanged "
    "preset. (3) The first device job (129) ran on eeae46c15f3, before a clean rebase over 7 landings, one of which edited "
    f"`_denoise`; job {job} reran the proof on the rebased code. (4) Mystic (v1tm) gets the cell too, but timing and quality were "
    "measured on v1t only. (5) The design keeps one pre-pass per rows with a route program per tau, not the spec's pre-pass per "
    "(rows, tau). (6) The pipeline's own warm-up runs one more forward per rung. (7) A 7-10 s text shape that no warm gen covered "
    "builds its tau 1.97 programs on its first request (the reviewer's note; a shape no warm gen covered already built programs at "
    "request time before this change). (8) Whether sulphur's worker sets H3_SOL_TAU or H3_SOL_POOLED is not confirmed: the note asks. "
    "(9) Update (a): no weights rebuild was needed, the v1t converted weights at data/t807 survived #975's clean-up. Update (b): no "
    "chain946 scoring row was rerun: the arm landed here has all 5 seeds on all 4 dimensions; the preset arm's rows (2 seeds, motion "
    "not scored) stay `pending` on the sheet and no landing needs them. (10) Job 156's first served request (text 10 s) took 13.24 s "
    "against 12.87 s for the second: it wrote the 8-forward AdaLN table (my warm gens ran 4 forwards), 0.39 s and 12.0 MB of DRAM; "
    "my judge compares free memory over the served requests from the first one on, so it passed that; free L1 is unchanged from "
    "the last warm gen on. (11) The notes and drivers are not on the code branch (its head must stay the reviewed commit): they "
    "are in the worktree (untracked) and committed on the local branch ttp/t977-notes."
    + (" (12) `ttp push --own --detach` pushed ad4804c33efe to origin/ttp/t977-continue-10eros-max-10-s-text-cell-runs- at 10:29 PST "
       "(the code branch under its own name; not on ltx-rt). (13) land977.sh's part that posts the notes for a commit the review landed was only dry-run (T977_DRY=1 "
       "on an already-landed commit): the four real posts have not run. (14) No `ttp notify` was sent: the spec does not ask for one."
       if ready else "")
)
result = {
    "status": "done",
    **({} if ready else {"outcome": "landed"}),
    "summary": summary,
    "self_check": self_check,
    "artifacts": [
        f"https://github.com/tenstorrent/tt-metal/commit/{sha}" if not ready else f"https://github.com/tenstorrent/tt-metal/commit/{sha} (on origin/ttp/t977-continue-10eros-max-10-s-text-cell-runs-, not on ltx-rt; worktree tt-project/worktrees/t977)",
        LAND,
        "/home/smarton/fasth3/private/sol10-text-9pct-sheet/index.html",
        str(res),
        str(L / "judge.out"),
        "/home/smarton/fasth3/data/t977/out/cell-129-eeae46c15f30/results.jsonl",
        "/home/smarton/fasth3/data/t977/post/vbsum.txt",
        "tt-project/t977/ (the worktree, and local branch ttp/t977-notes): chain977.sh, run977.sh, drive_t977.py, judge977.py, land977.sh, ponytail-ad4804c33efe.json",
    ],
    "metrics": {
        "commit": sha,
        "landed_at": when or "not landed: the review lands it",
        "device_job": f"blx04 {job}",
        "text_10s_clip_s": t10,
        "image_10s_clip_s": i10,
        "text_6s_clip_s": t6,
        "programs_added_served": added,
        "traces_captured_served": traces,
        "free_l1_b_served": l1,
        "free_dram_b_served": dram,
        "kept_share_text_10s": k10,
        "kept_share_image_10s": ki,
        "kept_share_text_6s": k6,
        "sparse_step_s_cell": sparse("text", 243),
        "sparse_step_s_image_10s": sparse("image", 243),
        "motion_smoothness_gap": 0.0003,
        "saved_s_per_10s_clip_vs_preset": 0.55,
        "clip_s_946": 12.70,
        "gap_to_3.7s_s": gap_left,
        "diff_lines": "+198/-75",
    },
    "tried": [
        {"title": "10Eros-Max text over 6 s up to 10 s: Sol tau 1.97, pooled term off, by default", "outcome": "kept",
         "result": f"{'ready as' if ready else 'landed'} {s}; clip 12.70 s against the preset's 13.25 s (#946), {said(t10)} s in job {job}; VBench 4 of 4 within dense's spread on 5 seeds"},
        {"title": "a pre-pass per (rows, tau), as the spec sketched", "outcome": "rejected",
         "result": "one pre-pass per rows with a route program per tau shares the pool program and its outputs; 0 programs added at request time either way"},
    ],
    "context_gaps": ([
        "the spec's Step 5 orders `ttp push`, but `ttp push --land` refuses a code task with no passed review of the exact commit: "
        "the spec did not say that this task's review lands it, nor who posts the notes owed 'the minute it is on ltx-rt'",
    ] if ready else []) + [
        "whether sulphur's worker sets H3_SOL_TAU or H3_SOL_POOLED today (either turns the cell off); the note to sulphur, posted once the commit lands, asks",
        "whether sulphur serves 10 s text jobs from v1t or from Mystic (v1tm): the cell was measured on v1t only",
    ],
    "followups": ([
        {"title": "post-landing notes for #977 (only if its review did not run land977.sh)",
         "spec": "needs #977 (wait with retry_when `landed:#977`). Repo tt-metal (FastH3), no code change, no device job; light. Once "
                 "#977's commit (subject 'minimax_h3: 10Eros-Max text jobs over 6 s up to 10 s run Sol at tau 1.97 with no pooled term "
                 f"by default') is on origin/ltx-rt, run `bash {LAND}` (add the landed sha as its argument if the review changed the "
                 "patch). It posts only what is not yet posted (markers /home/smarton/fasth3/data/t977/land/sent.*): `ttp note "
                 "\"landed: <sha> ...\"`, `ttp note --to sulphur` (commit, settings, off switches, warm-up, what was not measured), "
                 "`tt-project/harness/bin/fasth3-gap-row 10pct-kept 0.55 <sha> 977`, `ttp obligation progress o93`. Nothing to do "
                 "when all four markers exist. If the worktree is gone, the script is on the local branch ttp/t977-notes "
                 "(tt-project/t977/land977.sh). User's words (verbatim), message id 1423: 'Post each commit the minute it is on ltx-rt.'"},
    ] if ready else []) + [
        {"title": "10Eros-Max Mystic (v1tm): device check of the 10 s text cell",
         "spec": "Repo tt-metal, branch ltx-rt at or after " + s + ". Only if sulphur serves 10 s text jobs from Mystic (v1tm): one "
                 "preemptable blx04 broker job, limit 600 s, with tt-project/t977/run977.sh (local branch "
                 "ttp/t977-notes) pointed at the v1tm file through H3_TRANSFORMER_FILE: warm text "
                 "10 s, image 10 s, text 6 s, then each served; judge977.py must pass (0 programs added, 0 traces, free L1 and DRAM "
                 "flat, kept share about 9% on text 10 s, clip about 12.7 s). The cell is on for v1tm since " + s + ", measured on v1t "
                 "only; off switch H3_SOL_ATTN=1 (plain preset). No 1200 setting, no exabox job."},
    ],
}
out.write_text(json.dumps(result, indent=1))
print(f"finish977: wrote {out} ({len(summary)} chars of summary)")
