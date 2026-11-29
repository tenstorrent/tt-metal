# t997: land Sol by default for Mystic text and image 4-step jobs, then the 8-step and Turbo cells that pass (#979 rows 2-7)

Continues #979 (read tt-project/t979/NOTES.md, section 'Run 3555'). Order o93. Push branch ltx-rt. Times PST.

## Run 3562 (from 17:09 PST 11-28)

- Stage A head: 84678d5361b1d440baa2cf4ae11e1be09e70efaf on 82a371afa76 (origin/ltx-rt tip at 17:16), task branch
  `ttp/t997-continue-land-sol-by-default-for-mystic-` (code commits only: b44f745ba50 text 4, 84678d5361b image 4;
  +6/-2 lines). Host tests 254 passed; on the base's policy.py the new rows fail (2 failed: text-4-243, image-4-243).
  `ttp checks --target origin/ltx-rt` rc 0 on 84678d5361b1. Lean-code lane (opus): pass, one note (every keyframe job is
  'image', also last-frame and first-and-last-frame jobs); state/runs/3562/ponytail.json.
- Mystic file as judged: /home/sulphur/models/v1/v1tm.safetensors 40222982784 bytes, 2026-11-26 23:43 UTC (0.75 fuse).
- Stage A device job: blx04 job 233 (17:21 PST), chain `chain997a` (tt-project/t997/chain997.sh a <sha> a; plan
  land-a.plan: default arm on mystic-t2v-10s-4, mystic-i2v-10s-4, mystic-r2v-10s-4, mystic-r2v-10s-8, mystic-t2v-10s-8,
  mystic-i2v-10s-8, one seed each, exported). Output /home/smarton/fasth3/data/t979/out-land-84678d5361b1/.
  Proof: `python_env/bin/python tt-project/t997/proof997.py /home/smarton/fasth3/data/t979/out-land-84678d5361b1
  mystic-t2v-10s-4=sol mystic-i2v-10s-4=sol mystic-r2v-10s-4=sol mystic-r2v-10s-8=dense mystic-t2v-10s-8=dense
  mystic-i2v-10s-8=dense` (sparse forwards and md5 of mp4 and audio against #979's Sol or dense arm; exit 0 = pass).
- Stage B scoring: #979's after979.sh was stopped at 15:53 PST when #979 handed off done (54 score lines left).
  Restarted 17:11 PST detached under run 3562 (`after979`); done when /home/smarton/fasth3/data/t979/post.done exists
  (table post/vbsum.txt). A `done` hand-off stops it again: hand off `waiting` on it while it runs.
- Step 0: sulphur asked (note c0a09fa33e9f5530, delivered) whether F3 serves Mystic 4-step reference jobs with a video
  or audio reference. No answer yet. sulphur's worker.py builds video and audio references (lines 936-942), so a yes
  is likely. Narrowing needs the reference types passed down to `_denoise`: its `condition_spec` holds only
  (modality, rows), where an image and a video reference are both 'video'.
- Stage B plan: per passing cell one commit (table row + test row), the `job_kind` host test (pattern:
  test_trace_release_minimax_h3.py:79), checks, lane, one blx04 job (label b: land-b.plan, land-b.stem), push.
  A Turbo row needs the v1t file: a second model load. One job holds one load: ask the coordinator for a third job or
  land the Turbo row on the Mystic job's proof of the shared code path plus its host test row.
- 17:26 PST: job 233 ended 0 (6 clips, about 5 min of device time). proof997.py: pass, saved as
  /home/smarton/fasth3/data/t979/land-proof-84678d5361b1.txt. No switch set: mystic-t2v-10s-4, mystic-i2v-10s-4 and
  mystic-r2v-10s-4 each ran 1 sparse step (`ddds`; 8.90, 9.28, 9.34 s); mystic-r2v-10s-8, mystic-t2v-10s-8 and
  mystic-i2v-10s-8 ran dense (17.15, 16.56, 17.09 s); mp4 and audio md5 equal to #979's Sol or dense clips of seed 4243.
- 17:27 PST: ltx-rt had moved to d67148c1091 (#932: a Non-Turbo step-cache row in policy.py, +3, and its test line).
  Rebased unchanged (patch ids equal): 62bf0f7aa2d (text 4), bfbf5d7663d7 (image 4). Host tests 254 passed again;
  `ttp checks --target origin/ltx-rt` rerun on bfbf5d7663d7. Job 233 stands for the rebased head: #932's row is keyed
  by the Non-Turbo file and read only for text jobs of a t2va pipeline, none of the six cells. ponytail.json names both
  heads and says the rebased one was not re-reviewed.
- Step 0 design, if sulphur says yes: `_generate_ref2va` knows each reference's kind (`prepared[i].kind`), `_denoise`
  only (modality, rows), where an image and a video are both 'video'. Pass a job kind down through
  `_denoise_and_decode` (e.g. 'reference' when every reference is an image, else a kind with no table row, which runs
  dense), with a host test of that choice. About 10 lines plus the test: smaller than rendering and scoring 2 types x 2
  arms x 3 seeds.

## Run 3562, the rest (it hit the 2-hour limit at 19:10 PST with no hand-off)

- Landed on ltx-rt by 19:00 PST 11-28, posted in the chat and sent to sulphur (do not send again): 16839da04fd (host
  test: each job kind of a denoise to the Sol schedule), ee3128632de (Mystic's defaults by the weights' header digest),
  51b94c605bf (reference 8 steps), 2a13c065d65 (text 8 steps). ('image', 8) stays out.
- Stage B device job: blx04 job 246 on tree 1e1ed224eaea (out-land-1e1ed224eaea/, trace_proof_246.json). That tree
  does not hold f86adf8187f (the last-frame job kind): see run 3584.

## Run 3584 (from 19:43 PST 11-28): the t2va keyframe check

- ad97f99e417 (fasth3-opt): the tracked files run 3562 left modified in the project root.
- Check: Mystic (v1tm, 0.75 fuse) on a t2va pipeline, 4 steps, 1344x768, MINIMAX_H3_DYNAMIC_LENGTH=0, last-frame and
  first+last-frame jobs, arms dense (H3_SOL_ATTN=0) and default (no switch: Sol by the 10eros-max preset, the schedule
  sulphur's Mystic workers set with H3_SOL_ATTN=1), seeds 0-2 = the camera-motion cases of
  /home/smarton/fasth3/data/t979/fixtures-cam/cases.json. Cells t2va-mystic-<last|firstlast>-<10s|6s>-4.
- Chain `chain997k` (chain997.sh k 2a13c065d65121e1f110bc8aba01e83993566208 k10 k6; land-k10.plan, land-k6.plan), tree
  snapshot tree-2a13c065d651, detached 19:47 PST. One job a clip length (k10, then k6), 600 s, preemptable.
  Every submit was refused so far: sulphur holds blx04 for its p1 task #7048 (test hold set 19:38 PST, ends when that
  task closes, at the latest 01:38 PST 11-29). chain997.sh gives up after 160 refusals (2 h), so `keepk.sh` (detached
  as `keepk`) starts it again while no job was submitted, and writes chain997k.end when the jobs are over.
- f86adf8187f: its first device run is job k10 (tree 2a13c065d651 holds it; a t2va pipeline passes `keyframe_anchors`
  through the same code). The ref2va last-frame branch has its host test only: one process is one model load, so no
  ref2va cell can ride in a t2va job.
- After the jobs (both wait for chain997k.end; safe to rerun):
  `postk.sh look` (detached as `postk`): background rows /home/smarton/fasth3/data/t979/k/bg/<cell>.jsonl (bgstab.py),
  PSNR and look images (frames979.py through cellsk.py), report k/post/report.txt, page
  /home/smarton/fasth3/private/sol-mystic-ref-sheet/keyframes/index.html, marker k/post/look.done.
  `postk.sh score` (detached as `scorek`): VBench in 2 of the 4 scoring places, table k/post/vbsum.txt, marker
  k/post/score.done (lines left). Report the measure and the look without waiting for it.
- Next wake: read k/post/report.txt and the images under keyframes/png and keyframes/bg (strips, crops, mask and swim
  pictures); write the look per cell in tt-project/t997/lookk.json ({"result": text, "cells": {cell id: text}}) and
  rerun `python_env/bin/python -I tt-project/t997/reportk.py`. Send the result per kind to sulphur
  (`ttp note --reply 75ebe5128dda482f`, ending `[Authored by AI]`; say the default arm is the path its workers serve).
  A kind that holds: rows on the page, nothing lands. A kind that swims or shows damage (the measure alone decides only
  with a mean ratio over its line on 5 or more counted pairs and a mean difference over 0.1 px a frame; else the look):
  its own small commit on the ltx-rt tip that bounds the t2va default for that kind (v1t and v1tm alike), a host test
  per keyframe kind, `ttp checks --target origin/ltx-rt`, the lean-code lane, `ttp push --detach`, the landed note.
  Code: `_is_sol_dense_step` reads `ref_jobs[job]` only on ref2va; on t2va a keyframe job runs to
  `SOL_DEFAULT_ON[preset]`. `sol_ref_job_kind` names both a last frame and a first+last pair 'last-frame': if only one
  of the two swims, it needs a kind of its own.
- 10Eros-Max Turbo (v1t): same coverage gap. On a t2va pipeline the default goes by the preset, not the file, so
  v1t last-frame and first+last jobs run Sol by default unchecked, as Mystic's did.
- origin/ltx-rt moved to d80644b84b6 (another task: LightX2V image LoFi) at about 19:37 PST; the check stays on
  2a13c065d651 (that commit does not touch Mystic).

## Mystic 0.25 (user undecided; no default changes and no device row before the coordinator passes on a yes)

- sulphur stages the file as /home/sulphur/models/v1/v1tm025.safetensors (read-only). At 19:56 PST 11-28 the copy was
  still running (.v1tm025.safetensors.part.3PUn4K, 14.8 of about 40.2 GB, about 0.2 GB a minute).
- Hash: `bash tt-project/t997/digest025.sh` (the tree's safetensors_header_digest; exit 1 while the copy runs) writes
  /home/smarton/fasth3/data/t979/k/post/v1tm025.digest; postk.sh's look step runs it too. Put the hash here: <pending>.
  The same script gives 2a0104fd...c383 for v1tm.safetensors, the constant in policy.py.
- Lines the change must add once the user says yes and its cells pass (H = the hash):
  1. models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py:786
     `EROS_MAX_TURBO_STEMS = ("v1t", "v1tm", "v1tm025")`. Without it `_sol_preset()` is None for the file: no default,
     and H3_SOL_ATTN=1 runs the plain SolSchedule() instead of the 10eros-max preset (tau 1.13, 3 dense steps).
  2. models/tt_dit/pipelines/minimax_h3/policy.py, after line 133:
     `EROS_MAX_V1_TURBO_MYSTIC_025 = "H"` with a comment line (the MysticXXX LoRA fused in at 0.25, served as v1tm025).
  3. policy.py:138 `SOL_DEFAULT_ON_WEIGHTS = {"v1tm": (EROS_MAX_V1_TURBO_MYSTIC,), "v1tm025":
     (EROS_MAX_V1_TURBO_MYSTIC_025,)}`: binds the t2va default of that stem to the judged weights (a stem with no entry
     takes the default with any weights, as v1t does). If the file is served under the stem v1tm instead, the entry is
     `"v1tm": (EROS_MAX_V1_TURBO_MYSTIC, EROS_MAX_V1_TURBO_MYSTIC_025)` and line 1 is not needed.
  4. policy.py SOL_DEFAULT_ON_REF: `EROS_MAX_V1_TURBO_MYSTIC_025: {("reference", 4): get_num_frames(10), ...}`, one
     entry per job kind and step count that passes its verdict on these weights (none carries over from 0.75).
  5. Host tests, models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py: in `_pipeline` add
     `"/models/v1/v1tm025.safetensors": EROS_MAX_V1_TURBO_MYSTIC_025` to `digests`; in the Mystic file table (lines
     37-46) rows `("/models/v1/v1tm025.safetensors", "t2va", {}, _EROS_DEFAULT)`, `(..., "ref2va", {}, _EROS_DEFAULT)`,
     `(..., "t2va", {"H3_SOL_ATTN": "1"}, _EROS)` and `("/models/refused/v1tm025.safetensors", "t2va", {}, None)`; in
     the ref2va job table (lines 150-166) one `("v1tm025", {}, kind, steps, 243, True)` row per table entry, a 362
     (15 s) row False, and `("v1tm025", {}, "last-frame", 4, 243, False)`.
  The low-res step tables (pipeline_minimax_h3.py:677-686) are keyed by weights too and list only v1t: not part of
  this change.
