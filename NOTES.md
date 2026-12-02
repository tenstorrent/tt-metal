# task #1140 notes (Sulphur 3 on H3) — state of 05:50 PST 2026-12-02

Read this first on a wake. Drivers: `/home/smarton/fasth3/tt-metal/tt-project/t1140/` (D). Data: `/home/smarton/fasth3/data/t1140` (R).
Results: `/home/smarton/fasth3/private/sulphur3/` (clips/, pages/index.html, TABLE.txt, RULE.txt: never rewritten).

## A wake's first step (model-free)

    bash /home/smarton/fasth3/tt-metal/tt-project/t1140/tell1140.sh

It sends each new clip's path (note + notify; the notify goes out when the run ends, so end the run soon), notes the
disk freed by the cleaner, and prints `JUDGE ...` lines.
- No JUDGE line: hand off `waiting`, `wake_tier` light, `retry_when`
  `bash /home/smarton/fasth3/tt-metal/tt-project/t1140/tell1140.sh --probe`, and put the TOLD lines in `message`.
- A JUDGE line at light tier: hand off `waiting` with `wake_tier` standard, `retry_after_s` 0, same `retry_when`.
- A JUDGE line at standard tier: do it (below), then `touch R/told/<marker>` (JUDGED-A, JUDGED-BC, JUDGED-land,
  JUDGED-build, JUDGED-safety, FAIL-<chain>); reset `R/told/DEADLINE` (an epoch) when it fired.
- o425: `ttp obligation progress o425 "<evidence>"` every 2 h (last: see the end of this file); the final
  `ttp obligation receipt o425 "<evidence>"` once the main leg and the adapter rows are on the checked page.

## What is running detached

- Sequencer `seq1140.sh` (pid 2652075, log D/seq.log): started s3mw (main leg: alley, optional hedgehog; job 163
  waits in blx04's line), s3aa (done), s3ae (done), s3lx (05:31 PST; Sulphur 3 + LightX2V, ex4 s44 and c4 s42, 4
  forwards; job 167 waits), s3hf (05:39 PST; HyperFlow 8 forwards; its submit is refused while 8 FastH3 jobs wait and
  the chain retries every minute by itself); still to start: s3me (main hedgehog, only if s3mw did not keep it).
- `build1140b` (log `tt-project/state/runs/4159/build1140b.log`): our build of the ltx-rt tip + the merge commit in
  worktree `tt-project/worktrees/t1140-land`; ends by writing D/build1140.done (exit code) and D/COMMIT.build.
- `land1140` (D/land1140.sh, log D/land1140.log, end marker D/land1140.done): waits for that build, makes the tree copy
  R/tree-e73131f2687c with BUILD.wt, waits for a free place, then runs chain `s3ln` (label s3lx, plan ex4s-10-f4-a-s44:
  Sulphur 3 + LightX2V at the tree's defaults on the landing head). It pushes nothing.
- `clean1140` (D/clean1140.sh, log D/clean1140.log, record D/clean1140.freed): deletes each weight cache under R once
  the clips of its last reader are kept.

## The code change (waits for its device run)

Commit e73131f2687c957020102f8e93ead747e17b0cb2 on branch `ttp/t1140-sulphur-3-sulphurai-bring-up-on-h3-fetch-land`
(parent d9c1e2311e22 = origin/ltx-rt at 05:30 PST; 80 added lines): MiniMaxH3TurboPipeline merges its adapter onto a
single transformer file too; HyperFlow on a single file is refused before the weights load; the single-file weight
cache name gains `_merged`. Two new CPU tests pass on it and fail on the base's pipeline file. `ttp checks --target
origin/ltx-rt`: 4 passed (the rerun of the added tests was skipped: the checks script collects none of them).
Ponytail verdict: pass (state/runs/4159/ponytail.json). Committed with SKIP=check-models-do-not-import-tests: that hook
fails on the unchanged tip in an LTX file (LTX work is stopped).

After `JUDGE land` with code 0 and a clip that reads right:
1. `git -C tt-project/worktrees/t1140-land fetch origin ltx-rt`; if the tip moved, rebase the one commit, rerun the two
   tests by id, `ttp checks --target origin/ltx-rt --detach` and the ponytail lane on the new head, and say the device
   run was on the earlier head.
2. Size check `git diff --numstat origin/ltx-rt...HEAD`, then `ttp push --detach` from the `-land` branch.
3. `ttp note "landed: <sha> ..."` and `ttp note --to sulphur "... [Authored by AI]"`: a Turbo pipeline given a single
   file now merges the adapter where it ran silently without it; a pre-merged file plus an adapter path would merge
   twice; HyperFlow on a single file is refused; the single-file cache name gains `_merged`.

## Facts found so far

- Steps 1-2 (sent 02:45 PST): s3.safetensors 40.2 GB, sha256 410bfffc7dd9...0a64 equals Hugging Face's; ComfyUI
  'pruned' layout, 532 tensors, loads unchanged (H3_TRANSFORMER_FILE, layout comfy_pruned); no low-step versions.
  tt-metal main reads it as a regular folder: /home/smarton/models/sulphur-3/h3-layout (SOURCE.json: worst AdaLN
  error 2.14e-4).
- Adapter clips run on that folder with the adapter merged in the tree (LightX2V 312 targets, shift 6/3, 4 forwards;
  HyperFlow 316 targets, shift 12/3, 8 forwards: its 4 time-embedder targets land on base H3's time embedder, which
  Sulphur 3 keeps). The converting job's load record gives `merged_targets` (R/out/<label>/setup.jsonl).
- The ltx-rt tip pins umd d89e5207, which is not on GitHub's tt-umd; build1140.sh fetches it from sulphur's merge tree
  clone (read only). Told sulphur (note 4b9812b520305488).
- run1140.sh: a tree copy with BUILD.wt runs on the build worktree it names (build commit D/COMMIT.build, kernel cache
  R/jit-tip).
- Kept clips (jobs): s3-alley-10-f49-d-s6 (140), s3-ex4s-10-f49-d-s44 (142), s3-alley-10-f49-a-s6 (154),
  s3-ex4s-10-f49-a-s44 (156). All four are on the page with their rows and what I saw (seen1140.json).
- Tree defaults against speed defaults off at 49 forwards: for this file the tree picks no sparse attention, no
  low-resolution steps and no step cache (policy.py has no entry for its digest), so the legs differ only in the
  attention matmul precision and the precomputed AdaLN table. Hedgehog: 34-42 dB before the cut, both legs cut (frames
  104 and 114). Alley (text only): same scene, details differ from frame 0 (about 12 dB): the main leg decides which
  is nearer the reference (JUDGE A).
- Looked at (stills, crops, difference frames; nobody watched motion): see D/seen1140.json and TABLE.txt.

## Tools

- Page and table: `cd /tmp && tt-project/harness/bin/fasth3-cpu python_env/bin/python -I D/page1140.py` (absolute
  paths; about 5 min; one fasth3-cpu process at a time). What I saw goes in D/seen1140.json.
- Two legs of one noise: `fasth3-cpu python -I D/legs1140.py A.mp4 B.mp4 sheet.jpg`.

## Left

Full-steps three-leg compare (after job 163), adapter clips and their rows, the landing, the CPU reference (Sulphur 3
+ LightX2V, 448x256, 124 frames, authors' code: only with free cores of ours and 120 GB MemAvailable, after the
references of tasks #1124 and #1135; not started), the final o425 receipt.

o425 progress recorded: 05:03 PST, 05:42 PST; next by 07:42 PST.

## For the final hand-off (not filed yet)

- Follow-ups: (1) HyperFlow merged in the tree onto a single transformer file (its 4 time-embedder targets need the
  time embedder and AdaLN linears from the base H3 folder; today the pipeline refuses it); (2) a device run of the
  single-file + adapter path (CPU-tested only; tonight's adapter clips run on the folder copy); (3) the reviewer's
  note: one merge hook instead of two; (4) the pre-commit hook `check-models-do-not-import-tests` fails on the ltx-rt
  tip in `models/tt_dit/tools/diffvae_bench.py:756` (an LTX file: held by the LTX stop); (5) the ltx-rt tip pins umd
  d89e5207, absent from GitHub's tt-umd (sulphur told, note 4b9812b520305488).
- `self_check`: the two new tests fail on the base's pipeline file (`AttributeError: ... no attribute
  'merged_targets'` and `... '_transformer'`) and pass on e73131f2687c (`2 passed`).
- The first tip build ended 128 at 05:16 PST: first error line "fatal: git upload-pack: not our ref
  d89e520766e98a10016df312200b6d4f3833ed60"; fixed by fetching that commit from sulphur's merge tree clone.
- Main-leg job 151 ended exit 7 with no clip ("OutOfTime: s3h-alley-10-f49-e-s6: 146 s left, the clip needs about
  235 s"): it was the job that converts the weights; job 163 renders from its cache.
- `seen1140.json`, `page1140.py` and `method1140.py` are tracked in the root since a20f721927cf: after an edit,
  `tt-project/harness/bin/tp-commit "tt-project: t1140 <what>" <paths>`.
