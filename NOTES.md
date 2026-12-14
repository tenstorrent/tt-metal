# Task 1803: land full-sound on the split recipe (continues task 1783)

## FINAL state at 17:55 PST 12-13 (run 7114): everything ordered is done, hand-off written - read this first

- Landed: 13e7d49f95798ba1904ed4c88609d26ebca1c6a6 on origin/ltx-rt at about 17:43 PST (`ttp push` from the land
  branch); `landed:` note posted 17:45 PST.
- Note to sulphur: 149f5bed423ffe9e (reply to 7eef679da47e66ff; commit, keys, off key, rows, per-job path). `SENT` and
  `ROWS` notes posted 17:46 PST. Obligation o887: receipt recorded 17:46 PST. Its "serve line moved" names no file or
  command in the spec or the update: I moved none, said so in the hand-off (summary and context_gaps).
- Extra read after the landing: background stability on the second scene, card file, split 2 + 2 (task 1783's job 5)
  against one pass at 6 forwards (lh1's ceiling-arm clips), seeds 42 / 43 / 44: swim mean 0.068 / 0.072 / 0.091 against
  0.099 / 0.114 / 0.099 px a frame; no cell swims. File `/home/smarton/fasth3/data/split-voice/rows/BACKGROUND-wom-1803.md`,
  inputs and the still sheet `look-s44.jpg` under `/home/smarton/fasth3/data/split-voice/measures/bg1803/`.
  Stills looked at (seed 44, frames 24 and 150): same person and room, no seam or artifact, split's face slightly darker.
- Hand-off: `python3 $TTP_RUN_DIR/mkresult.py done 13e7d49f95798ba1904ed4c88609d26ebca1c6a6 149f5bed423ffe9e` (run 7114).
- Nothing left to do in this task. Proposed follow-ups are in the hand-off (a test of which sound reaches the audio
  decode; a warm-up for the split + voice rung; default-on after the serving project's one-box proof and the owner's
  agent's word).
- On yyz2-d30u08: ledger entries #10101 and #10107 (staged trees, job files) expire on their own in 3 days.

## State at 17:46 PST 12-13 (run 7114): LANDED on ltx-rt, notes to sulphur next - read this first

- Job lh1 `t1803-lh1-1-010910` (yyz2-d30u08, 400 s, rc 0, on efeadf7e9c7d over 608e213b7de3): card file 2 + 2 with a
  voice, man scene, seeds 44 / 42 / 43: 9.07 / 9.11 / 8.45 s at host load 118 / 114 / 114 (not a speed read); frames and
  sound hashes equal job 5's on 3 of 3. Ceiling arm (card file, one pass, 6 forwards, voice B, second scene), seeds
  42 / 43 / 44: 13.64 / 13.64 / 13.62 s (load 73 / 58 / 86), likeness 0.7135 / 0.7171 / 0.6844 (3 of 3 over 0.68),
  beside the split's 0.748 / 0.722 / 0.665 at 8.25 s. Plain clip (served file, 4 forwards, no voice,
  `MINIMAX_H3_LOWRES_STEPS=0`): frames 4d7b8acdfe042035 and sound 4663521591737bdc equal on head and tip.
- Sound reads of lh1 (`tt-project/t1803/snd1803.sh`, rows `D/snd/t1803-lh1/measures.jsonl`, `D/snd/lufs1803.jsonl`,
  D = /home/smarton/fasth3/data/split-voice): man split clips 0.7694 / 0.7808 / 0.7841 (as job 5), 31-32 words against
  the line's 11 (talks on to 9.6-9.8 s), -18.6 / -18.7 / -19.1 LUFS, peak 0.58-0.70; first-pass tracks 0.527 / 0.555 /
  0.578, the line alone, -14.7 to -14.9 LUFS, peak 1.0. Ceiling clips: the line exactly on seeds 42 and 44, 8 extra
  words before it on seed 43; -16.4 / -16.2 / -17.3 LUFS, peak 0.73-0.81.
- ltx-rt moved to 45a6056d414e (only `MelDecoder.release_trace`): land branch rebased to H2 = 03233f69b13d (same
  patches). `ttp checks --target origin/ltx-rt` passed on H2 (4 checks); ponytail lane on H2: ship, one note (no test
  checks which sound reaches the audio decode: `test_lowres_steps_minimax_h3.py:755`): a follow-up, not fixed here.
- Confirm job lh2 `t1803-lh2-1-013140` (307 s, rc 0, on H2 and tip 45a6056d414e; drivers were run from
  `D/drv1803/`, now copied to `tt-project/t1803/`): card file 2 + 2 with a voice, seeds 42 / 43 / 44: 8.08 / 8.00 /
  8.12 s at load 13.1 / 12.7 / 11.6 (mean 8.07 s; first clip of the process 32.2 s); hashes equal job 5's on 3 of 3.
  Plain clip: 9.22 s on H2, 9.24 s on the tip, frames and sound equal.
- Box ledger on yyz2-d30u08: #10101 and #10107 (trees of both heads and tips, in/t1803, t1803, jobs/t1803-*), 3 days.
- Push: the first try (17:39 PST) failed its code-only check because I switched the worktree to the task branch while
  it ran (the check reads the worktree's HEAD). Lesson: stay on the land branch until the push is past
  `push-branch-code-only`. Second try from H2 at 17:40 PST, marker
  `tt-project/state/pushes/t1803-20261214-014053-4020338.json`; ltx-rt had moved to f83fffad0587 (LTX file only), the
  push rebased to 13e7d49f9579.
- Left after the landing: `ttp note "landed: <sha> split recipe with a voice, per-job path"`, the note to sulphur
  (draft `state/runs/7114/note-sulphur.tmpl`, reply to 7eef679da47e66ff), `SENT split + voice:` and
  `ROWS split + voice ceiling:` notes, `ttp obligation receipt o887`, result.json.

- LANDED 17:43 PST: `ttp push` (marker tt-project/state/pushes/t1803-20261214-014053-4020338.json) pushed
  13e7d49f95798ba1904ed4c88609d26ebca1c6a6 to origin/ltx-rt: the checked head 03233f69b13d rebased over f83fffad0587
  (an LTX-file-only commit; H3 files byte-identical). No device job ran on the rebased sha itself. `ttp note "landed:
  ..."` posted at 17:45 PST. The first push try (17:39 PST) failed its code-only check because the worktree was
  switched to the task branch while it ran: stay on the land branch until a push ends.
- Exact next steps: (1) note to sulphur from `runs/7114/note-sulphur.tmpl` with @SHA@ filled in (reply to
  7eef679da47e66ff); (2) `ttp note 'SENT split + voice: <note id>'` and `ttp note 'ROWS split + voice ceiling: ...'`;
  (3) `ttp obligation receipt o887`; (4) `python3 runs/7114/mkresult.py done <sha> <note id>` writes result.json
  (a later run writes its own from the same facts, never into runs/7114).


## State at 17:10 PST 12-13 (run 7101, 8 compactions: handed off `waiting` on the device job) - read this first

Update steps 1-3 are done (heads-up note 7d71f3e90bf8e7ca; the fixes and the off key; checks rc 0 and
lane verdict pass on land head efeadf7e9c7d77febadbc3d25a5d62277b9cbece, 378 added lines, slop clean).

Step 4 (the device job) runs detached since 17:07 PST: `ttp detach go1803 -- tt-project/t1803/go1803.sh`.
- Drivers are committed on the task branch: ef0c293ccf05 (job1803.sh, job1.procs, drive1783.py) and
  31833224abfe (stage1803.sh, chain1803.sh, go1803.sh).
- Staging ended at about 17:09 PST ("stage1803: done" in `runs/7101/go1803.log`): trees
  `tree-efeadf7e9c7d` (landing head) and `tree-608e213b7de3` (today's tip) on yyz2-d30u08 under
  /mnt/raid/smarton/fasth3-d30u08, inputs `in/t1803`, `bin/job1803.sh`. Ledger entry #10101 (expires 3d)
  names them with the undo.
- The chain then waits on `ttp lock yyz2-d30u08` (held by task 1793's job at 17:05 PST, 1 waiter) and sends
  ONE job: `job1803.sh run <tag> 570 lh1 job1.procs`. Estimated body 310-400 s. Told in a note: end
  about 17:45 PST, before the 19:30 PST time Quad has. If it cannot end by 19:30 PST: `ttp note` at once.
- rc file: `/home/smarton/fasth3/tt-metal/tt-project/state/runs/7101/go1803.rc`; log `.../go1803.log`;
  chain log `D/chain1803/t1803-lh1-1-<HHMMSS>.log` (D=/home/smarton/fasth3/data/split-voice); last line
  `CHAIN_END rc=0|6|7|75`.
- Results: `D/out1803/lh1/results.jsonl` + wav (procs card and plain, landing head) and
  `D/out1803/lh1-tip/results.jsonl` (proc tipplain, today's tip). mp4 stay on the box.

Checks to make on the rows (fields: `clip`, `call_s`, `load1`, `frames_sha256`, `audio_sha256`,
`warm_up_clip`, `stages`):
1. `ec-manfl-10-f2r2-2p-va-s{42,43,44}`: frames_sha256 equal job 5's (`D/out/sv5/results.jsonl`, same clip
   names: dacf9fc8c8f63b2a, bc18da7e9bf86529, 45ab8f7989ef7002), call_s with load1 (job 5: 8.13 / 8.16 /
   8.12 s).
2. `em-manfl-10-f4-eu-s44`: frames_sha256 and audio_sha256 equal between lh1 and lh1-tip. The clip carries
   `MINIMAX_H3_LOWRES_STEPS=0` (the split switched off, not "no keys at all"): say so in the hand-off.
3. Ceiling arm `ec-womfl-10-f6-eu-vb-s{42,43,44}` (card file, one pass, 6 forwards, voice B): likeness
   `sB` beside the split's 0.748 / 0.722 / 0.665.
4. Likeness (task 1735's measure, template `worktrees/t1783/tt-project/t1783/snd5-1783.sh`, label
   `t1803-lh1`, wavs of `D/out1803/lh1`, own folder `D/snd/t1803-lh1`; `snd1803.sh` is NOT written yet):
   on yyz2-c31u02 only if it ends before 20:15 PST, else yyz2-c21u08's host CPUs at nice 19. `sA` for the
   man rows, `sB` for the `-vb` rows; line 0.68.
5. The box-hours row for task 1803 exists (the chain adds it).

Then, in order:
- `git checkout ttp/t1803-continue-land-full-sound-on-the-split-re-land`; `git fetch origin ltx-rt`; if
  origin/ltx-rt is still 608e213b7de3: copy `runs/7101/ponytail.json` to the new `$TTP_RUN_DIR` (or rerun
  the lane if the push asks) and `ttp push --detach`. If the tip moved: rebase, redo checks and lane, and
  say that the device check ran on the head before the rebase.
- After the landing: `ttp note 'landed: <40-character sha> split recipe with a voice, per-job path'`.
- Note to sulphur (`ttp note --to sulphur`, reply to 7eef679da47e66ff, under 4,000 characters): commit
  link, keys `MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_STEPS=2 MINIMAX_H3_LOWRES_SCALE=2/3
  MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2`, off key `MINIMAX_H3_REFINE_SOUND=off`,
  rows (seconds, likeness per seed on both scenes, the ceiling row, CPU VBench rows of the card file
  beside plain, speech after the line, loudness: `D/rows/SECONDS-sv5.md`, `LIKENESS-sv5.md`, task 1783's
  NOTES), per-job path for its one-box proof, and: a voice job that already carries the split keys runs
  2 + 2 once deployed; a pictures-only reference job stays one pass. Then
  `ttp note 'SENT split + voice: <note id>'` and `ttp note 'ROWS split + voice ceiling: <rows>'`.
- `ttp obligation receipt o887 "<evidence>"` once the commit link and the ceiling row are in the chat
  message (result.json `message`).
- Final result.json: `background:`, `verdict:`, `gap:` (target 8.0 s, 8.14 s measured), `reconcile:` lines,
  helper-reuse sentence, self_check (5 failed, 3 passed on the base), cells heads-up, fixes, off-key,
  checks-lane, device-check, ceiling-arm, push, note-sulphur.


## State at 17:02 PST 12-13 (run 7101, 6 compactions)

- Update steps 1-3 are DONE. Land branch `ttp/t1803-continue-land-full-sound-on-the-split-re-land`, head
  **efeadf7e9c7d77febadbc3d25a5d62277b9cbece** (from origin/ltx-rt 608e213b7de3, 378 added lines). Task branch head
  c52db5834562 (same code). `ttp checks --target origin/ltx-rt`: 4 checks passed on efeadf7e9c7d (run dir
  7101 `checks.out`, rc 0). Ponytail lane: pass on that head (`ponytail.json`). `ttp slop`: clean.
- NEXT (update step 4): one device job on yyz2-d30u08 on the landing head. Design:
  - drivers under `tt-project/t1803/` (made from task 1783's job1783.sh, stage5-1783.sh, chain1783.sh, go5-1783.sh;
    the driver drive1783.py is copied byte for byte so the measure is job 5's);
  - two trees staged on the box: `tree-efeadf7e9c7d` (landing head) and `tree-608e213b7de3` (today's tip), both on
    build a29b7b89691c; a process named `tip*` runs on the tip tree and writes to `out/<label>-tip`;
  - procs: card (ref2va card): manfl 2 small + 2 full voice A seeds 44 (warm), 44, 42, 43; then the ceiling arm
    womfl one pass 6 forwards voice B seeds 44 (warm), 44, 42, 43; plain (t2va v1t) manfl-10-f4-eu-s44 on the head;
    tipplain the same on the tip;
  - after the job: frames_sha256 of the 2 + 2 rows against job 5 (s42 dacf9fc8c8f63b2a, s43 bc18da7e9bf86529,
    s44 45ab8f7989ef7002); plain clip frames_sha256 and audio_sha256 equal between head and tip; likeness
    (snd5-1783 measure) for the 2 + 2 rows and the ceiling rows; `fasth3-box-hours add yyz2-d30u08 1803 ...`.
- Then: `ttp push --detach` from the land branch, `ttp note 'landed: <sha> split recipe with a voice, per-job path'`,
  the note to sulphur (reply to 7eef679da47e66ff), `SENT split + voice` and `ROWS split + voice ceiling` notes,
  obligation o887 receipt, result.json.

## State at 16:55 PST 12-13 (run 7101, 4 compactions)

The coordinator's update of 16:35 PST lifted the gate: the landing goes ahead now, as a per-job path. Its steps:
1 heads-up to sulphur (done, note 7d71f3e90bf8e7ca), 2 fixes + off key (done), 3 land branch + checks + lane,
4 one device job on the landing head on yyz2-d30u08 (body 570 s at most; last FastH3 job there told for about
19:30 PST), 5 `ttp push` + `ttp note 'landed: <sha> split recipe with a voice, per-job path'`, 6 note to sulphur
(reply to 7eef679da47e66ff) + `ttp note 'SENT split + voice: <id>'` + `ttp note 'ROWS split + voice ceiling: <rows>'`.
Obligation o887: `ttp obligation progress o887 "<evidence>"`, at the end `ttp obligation receipt o887 "<evidence>"`.

- Code on the task branch: 283b61174aeb (own sound only after a low-res first pass), 74a32b70536b (the split is a
  voice job's own path: a reference request with no soundtrack runs one pass; `MINIMAX_H3_REFINE_SOUND=off` keeps the
  low-res stage's sound, a bad value is refused; one helper `_lowres_keyframe_rows`).
- Land branch `ttp/t1803-continue-land-full-sound-on-the-split-re-land` from origin/ltx-rt 608e213b7de3, head
  **e02886fb1dad** (6 code commits, no conflict, 378 added lines). Both test files: 191 passed on the task head.
- self_check, base = pipeline of 283b61174aeb with the new policy and tests:
  `-k "decodes_its_refine_passs_sound or bad_refine_sound or no_split_keys_or_no_voice or returns_its_own_sound"`
  5 failed, 3 passed: `...only_after_a_lowres_first_pass[env1-forwards1-False]`,
  `test_a_request_with_a_bad_refine_sound_key_is_refused_before_any_device_work`,
  `test_a_reference_request_with_no_split_keys_or_no_voice_runs_its_one_pass[env1-False]` and `[env2-False]`,
  `test_the_refine_pass_of_a_request_with_a_reference_soundtrack_returns_its_own_sound`.
- Never `git checkout <rev> -- <file>` with uncommitted work in that file: it cost 5 minutes at 16:48 PST (the blob
  came back from the loose objects).
- Next: on the land branch `ttp checks --target origin/ltx-rt --detach`, `ttp slop --diff origin/ltx-rt..HEAD`, the
  ponytail lane (opus) on e02886fb1dad, then the device job (set-up of jobs 5 and 6 below), push, notes.

## Earlier state (16:35 PST)

State at 16:35 PST 12-13 (run 7101, 3 compactions).

- Landing condition: only on the owner's or the serving project's word that voice clips run the card file
  (10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix) on the split recipe. Not on record at 16:35 PST: no push without it.
- Step (1) done: 283b61174aeb. `_denoise_refine(..., lowres_first_pass=False)`; `_denoise_and_decode` passes
  `isinstance(first_pass, tuple)`. The keyword is not `after_lowres`: `_denoise` already takes that one.
  Tests: `-k "soundtrack or voice_request or refine_pass"` 35 passed. On the base pipeline (ad70ee324507, same file as
  3eac3ce13fc9) `-k "soundtrack or decodes_its_refine_passs_sound"`: 2 failed, 2 passed. Failing ids:
  `test_a_voice_request_decodes_its_refine_passs_sound_only_after_a_lowres_first_pass[env1-False]` (AssertionError,
  line 746) and `test_the_refine_pass_of_a_soundtrack_request_with_no_lowres_stage_keeps_the_first_passs_sound`
  (AssertionError, line 1051).
- Step (2) open: one helper for the low-res keyframe block (frame job about 2978-3002, ref2va about 3120-3133 and
  3184-3203 of pipeline_minimax_h3.py). `git grep` found no helper for it; it reuses `hold_first_keyframe`,
  `lowres_noise_rows`, `prepare_keyframe_image`.
- Then: land branch `<branch>-land` from origin/ltx-rt (608e213b7de3) with af29dda7adec, 264031bf5552, 6555128dbd4f,
  3eac3ce13fc9, 283b61174aeb and the step (2) commit; `ttp checks --target origin/ltx-rt`; `ttp slop`; the ponytail
  lane (opus) on that head into `$TTP_RUN_DIR/ponytail.json`; `ttp push --detach` only with the word; then the note
  to sulphur with the request keys and the rows of task 1783.

# Task 1783: ErosMax split recipe (2 small + 2 full) with a voice reference

State at 14:05 PST 12-13 (run 7052, 7 compactions so far: from the 8th finish the step at hand and hand off).

## Done
- Step 1: note `FIRST: split + voice:` sent about 13:00 PST.
- Step 2: code af29dda7adec (pipeline_minimax_h3.py, 92 added lines), tests 264031bf5552 (138 added lines).
  172 passed in test_lowres_steps_minimax_h3.py, 10 in test_decode_order_minimax_h3.py.
  On base 46dfa072d6a5 the 4 new ids fail: `reference_job_runs...[anchors0|1]` with
  `TypeError: _first_pass() takes 7 positional arguments but 8 were given`; `anchored_pictures...[pictures0|1]`
  with `ValueError: not enough values to unpack (expected 3, got 1)`. The 2 `free_picture_or_no_stage` ids pass on both.
  Test command: `export PYTHONPATH=/home/smarton/fasth3/data/builds/7521c0d87053/ttnn:$PYTHONPATH` then
  `ttp clip -- /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest <file> -q -x -p no:cacheprovider`.
  Commits touching models/ need `SKIP=check-models-do-not-import-tests git commit ...` (an LTX file of the base
  fails that hook) and black first; check `git log --oneline | head -1` after.
- Updates acked: 13:12 PST (arm D, card file: D1 2 + 2, D2 3 + 2, D3 4 + 2, second job; `FASTEST voice-holding:` note)
  and 13:26 PST (arm D0 = card file one pass 6 forwards Euler in the card job; sound quality per arm with wavs kept;
  one sized line on a small form for free reference pictures; note minutes lost to a bench job).
- Obligation o850: progress recorded about 13:45 PST. Next due by 15:45 PST. Receipt once the deliverable exists.

## Facts for the job
- A voice alone is refused at request level (`packing_ref2va.py:205-206`, "an audio reference must be paired with
  at least one image or video reference"): the spec's voice-only clip cannot be rendered. Say so in the rows; the
  landing commit message must not say "or a voice alone".
- Sound is made by the small forwards alone in the split (A: 2, D1: 2, D2: 3, D3: 4), by all forwards in one
  pass (C: 4, D0: 6).
- Box yyz2-d30u08: `T=/mnt/raid/smarton/fasth3-d30u08`, READY there, no HOLD. Builds on the box: a29b7b89691c,
  d376121a6dc3, f1d42f712847. My head differs from a29b7b89691c outside models/ only in
  `cq_dispatch_subordinate.cpp` (profiler stop fix 7521c0d87053): run my staged tree against `build-a29b7b89691c`
  as task 1777 did (its tree: `tree-3dba04a274bc`, link-dest base for mine).
- Files on the box: `$T/models/v1/v1t.safetensors` (served file), `$T/models/upscaler/upscaler.safetensors`,
  `$T/models/card/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors` (card file),
  voices `$T/t1756/in-man/voiceA-ref-l18.wav` (man, -18 LUFS), `voiceB-ref-l18.wav` (woman).
  ex4 pictures and prompt must be staged again: `/home/smarton/fasth3/data/t1431/frames/ex4-{first,last}.png`,
  `/home/smarton/fasth3/data/t1431/cases.json` key ex4 `video_prompt`.
- Drivers to copy from (project root): `tt-project/t1777/{drive1777.py,job1777.sh,chain1777.sh,stage1777.sh,
  fin1777.sh,measure1777.sh,verdict1777.py,RULE-1777.txt}`; voice request shape from
  `tt-project/t1760/tmp/drive1756.py` lines 280-285, 995-1042, 1189-1196; job env of voice jobs
  `tt-project/t1760/job1760.sh` lines 72-83.
- Likeness: `tt-project/t1760/spk1760.sh <label>` on yyz2-c31u02 (nice 19); loudness `t1760/tmp/lufs1763.py`;
  clipping and noise floor `t1760/read1760.py` `sound()`; line 0.68 from `t1735/judge1735.py`.
- Records: 2 + 2 plain 7.77 s calm (small 2 x 0.656, full 2 x 1.891, upscale 0.31, between 0.27, encodes 0.48,
  decodes 1.56, rest 0.06); 3 + 2 8.45 s; one pass 9.25 s. Card file one pass 6 forwards at -18 LUFS (task 1775,
  another scene): man 0.807, 0.817, 0.773.

## State at 14:02 PST (end of run 7052: handed off `waiting` on the chain)
- Rule file written 13:33 PST, read-only: `/home/smarton/fasth3/data/split-voice/RULE-1783.txt` (sha256 69032ff423923706...).
- Drivers committed b60367ebbec9 under `tt-project/t1783/`: `drive1783.py` (token voice field `-va` man, `-vb` woman;
  `A1783_TASK`; card label `ec`), `job1783.sh` (procs file, several processes under one 570 s body, exit 7 = send
  again), `chain1783.sh <box> <label> <procs>` (occupancy, lock, resend, results to
  `/home/smarton/fasth3/data/split-voice/out/<label>/`, box-hours), `stage1783.sh`, `job1.procs` (sv1: B, A, C,
  woman's voice on seed 42 last), `job2.procs` (sv2, card: D0, D1, D2, D3), `go1783.sh` (stage, sv1, sv2).
- Launched 13:59 PST: `ttp detach go1783 ... -- tt-project/t1783/go1783.sh`; log and rc in
  `/home/smarton/fasth3/tt-metal/tt-project/state/runs/7052/go1783.{log,rc}`. The lock of yyz2-d30u08 was held by
  FastH3 task 1786 since 13:54 PST with 3 waiting: note the minutes lost in the rows.
- Ledger entry #10016 on yyz2-d30u08 (tree-264031bf5552, in/t1783, t1783/, bin/job1783.sh; 3 days): settle at the end.
- Notes sent: the queue note, the card file read. Obligation o850 progress at 13:59 PST (next by 15:59 PST).
- Card file read: nothing in the recipe is gated on file or model name (pipeline_minimax_h3.py:3122-3123,
  4581-4590, 1316); LCM and refine refuse only files with PDD heads or step endpoints (5034, 3335): job 2 shows it.
  Task 1763 (`tt-project/t1760/NOTES.md:340-354`, `t1760/tmp/rows-lcm.txt`): LCM one pass on the card file, 8
  forwards: man 0.776/0.773/0.755 at 17.90 s, no other-gender voice, 11 picture lines missed: voice jobs stayed at
  6 forwards Euler, 13.3 s a clip (`t1756/NOTES.md:138`). No record of v1t with a voice at 4 forwards.
  Serving and the card file: not on record whether a voice job on it costs serving a file swap (tasks 1773/1775
  say only that it goes to the f201 A/B after its intake step).
- Not verified before the job: ref2va weight leaves of v1t and the card under this tree (if a job reports a
  missing leaf: `chain1783.sh yyz2-d30u08 <label> <procs> build`); the small stage traced on ref2va never ran on
  a device; cold kernels may cost a second send (exit 7, the chain sends again by itself, up to 4 sends).
- Sized line for free reference pictures (update of 13:26 PST, not built): the small form needs each free picture
  prepared and encoded at the low size too (about 15 code lines in `_call_ref2va` beside the anchored ones, about
  60 test lines); risk: the identity is fixed in the small forwards from a 2/3-size picture, so picture likeness
  must be measured; a reference video needs a second, low-size encode of the whole clip (seconds per job); one
  job to test it: about 6 box-minutes.

## Next steps (in order)
1. Read `go1783.log` (tail) and the records under `/home/smarton/fasth3/data/split-voice/out/sv1` and `sv2`:
   seconds per clip and stage split per arm, noise hashes equal per seed over A, B, C, which tokens were refused.
   If sv2's D1-D3 are refused: the reason with file:line is the answer of cell card-split-2p2.
2. Measures (build `tt-project/t1783/fin1783.sh` from `t1777/fin1777.sh` + `measure1777.sh`, B as base): likeness
   on yyz2-c31u02 (`t1760/spk1760.sh` way), LUFS, peak, noise floor, clipping, spectrogram look, picture lines,
   VBench by `fasth3-score --device --list`, pairs B left A right in `/home/smarton/fasth3/private/split-voice/`.
3. Clips back to `/home/smarton/fasth3/data/split-voice/`, pairs to `/home/smarton/fasth3/private/split-voice/`,
   likeness, sound quality, picture lines, VBench (`fasth3-score --device`), notes `ROWS split + voice:`,
   `PATHS split + voice:`, `ROWS split + voice card:`, `FASTEST voice-holding:`.
5. Landing when the lines hold: `-land` branch from origin/ltx-rt with code + tests only (230 added lines),
   ponytail review, `ttp checks --target origin/ltx-rt`, `ttp push --detach`, `landed:` note, note to sulphur,
   `SENT split + voice:` note, obligation receipt, ledger settled, `tp-commit --check`, result.json with cells
   first-note, cpu-test, seconds-split-voice, seconds-split-plain, seconds-onepass-voice, likeness, picture-lines,
   verdict, card-split-2p2, card-split-next, card-onepass, sound-quality, fastest-voice-setting.

## State at 14:45 PST 12-13 (run 7069, after the 3rd compaction)

Done: both device jobs (sv1 ended 14:06 PST, sv2 14:12 PST, rc 0, all 22 clips kept in
/home/smarton/fasth3/data/split-voice/out/{sv1,sv2}/). Tables: /home/smarton/fasth3/data/split-voice/rows/SECONDS.md
(rows1783.py) and rows/SOUND.md (snd1783.sh: likeness on yyz2-c31u02, loudness, floor, spectrograms in snd/).

Results so far:
- Seconds, mean of the timed clips: B 2 + 2 plain 7.71, A 2 + 2 voice 8.15, C one pass 4 voice 9.79, D0 card one pass 6
  13.64, D1 card 2 + 2 8.02, D2 card 3 + 2 8.75, D3 card 4 + 2 9.63. Rule line 2 (A within 0.4 s of B) misses by 0.04 s
  (A minus B +0.44: forwards +0.27 for more rows, prompt stage +0.15, rest +0.03).
- B's frames equal task 1777's plain 2 + 2 clips by frames_sha256 on the three seeds: plain jobs are unchanged.
- Likeness to the man's recording (line 0.68), seeds 42, 43, 44: B (no voice) 0.02, 0.03, 0.03; A 0.07, 0.07, 0.02;
  C 0.02, 0.05, 0.03; D0 0.05, 0.03, 0.06; D1 0.06, 0.07, 0.01; D2 0.07, 0.06, 0.09; D3 0.08, 0.06, 0.03. Every arm sits
  at the level of a clip with no voice, one pass included. The same request form, recording and files reached 0.54 to
  0.68 (served file) and 0.76 to 0.82 (card file) on the man scene of tasks 1735 and 1756 (rows on yyz2-c31u02,
  /mnt/raid/smarton/fasth3-t1756/work/measures-man-{v1t,card}.jsonl). Read: the hedgehog scene (two cartoon animals
  speak) does not take the man's voice on either file, so these jobs cannot tell whether 2 + 2 keeps a voice.
- Sound: loudness A -15.2, C -14.6, B -13.7 LUFS; the 23 words of the line are recognised whole on every clip.

Running: fin1783 (finall1783.sh detached: picture lines B against A, C against A, B against D1 with task 1777's chain
on the delivered mp4 files, VBench on the device scorer, pairs in /home/smarton/fasth3/private/split-voice/).
Check: ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7069/fin1783.rc

Next: (1) a third job on the man scene (pictures and prompt of /home/smarton/fasth3/private/voice-ref/set, on the lane
at t1756/in-man/): A and C on the served file, D1 on the card file, seeds 42 to 44, to see whether 2 + 2 keeps the voice
where one pass holds it; the driver's token needs the case `man`. (2) Notes ROWS / PATHS / FASTEST, verdict by the rule
(line 2 misses by 0.04 s: a proposal, nothing pushed), result.json with `message`, ledger entry #10016 closed.

## State at 14:42 PST 12-13 (run 7069, after the 5th compaction)

Done since the last section:
- Picture lines of A against B (rule line 3) read from `data/split-voice/measures/em-sv1783/TABLE.md`: hold
  (nothing worse than B beyond B's own spread over the seeds; still camera on all six clips).
- VBench line 4, device read: subject and background of A under B's range by at most 0.0010 (all within 0.002
  of the bar), imaging inside. CPU scoring launched: detached `vbcpu1783` (table `data/split-voice/measures/cpu/CPU.md`).
- Rule line 2 (seconds): A - B = +0.44 s against a 0.4 s line: misses by 0.04 s. By the spec: rows and pairs as a
  proposal, nothing pushed (`no_push`).
- Likeness on the hedgehog scene is at the no-voice level for every arm, one pass included (0 of 3 everywhere):
  the scene, not the split. Job 3 (label sv3) runs the man scene of task 1756: A, C on the served file; D1, D0 on
  the card file; each a warm-up then seeds 44, 42, 43.
- `go3-1783` staged job 3's inputs on the box (sha256 lines in its log) and then failed rc 2: chain1783.sh
  compares the procs file with `stage/in/t1783/<name>`; fixed (copy there, stage3-1783.sh does it now) and the
  chain relaunched as detached `go3b-1783` (rc file `tt-project/state/runs/7069/go3b-1783.rc`).
- `fin1783` still makes em-svd1783 (card D1 against B); em-svc1783 (C against A) is made.

Next steps, in order:
1. Notes due 15:30 PST from the rows in hand: `ROWS split + voice:`, `PATHS split + voice:`,
   `ROWS split + voice card:`, `FASTEST voice-holding:`.
2. When `go3b-1783` ends: extend `snd1783.sh` / `snd1783.py` to sv3 (stems `em-manfl-10-f2r2-2p-va`,
   `em-manfl-10-f4-eu-va`, `ec-manfl-10-f2r2-2p-va`, `ec-manfl-10-f6-eu-va`), run it, read likeness on the man
   scene, then decide rule lines 1, 6, 7 there and send the `FASTEST voice-holding:` note again with it.
3. Read `measures/cpu/CPU.md` (line 4 on CPU), `measures/em-svc1783/TABLE.md` (background against dense
   full-resolution steps), `measures/em-svd1783/TABLE.md`.
4. result.json with `message`, `no_push`, cells; close ledger entry #10016 once no job of mine needs the box.

## State at 14:55 PST 12-13 (run 7069, after the 6th compaction)

Job 3 (label sv3, the man scene, rc 0, 14:40-14:46 PST) and its likeness rows (snd3-1783, rc 0) are in.
Table: /home/smarton/fasth3/data/split-voice/rows/LIKENESS-sv3.md; rows data/split-voice/snd/t1783-sv3/measures.jsonl.

- Seconds, man scene (seeds 44, 42, 43): A 8.05, 8.01, 8.06 (8.04); C 9.79, 9.83, 9.87 (9.83); D1 8.05, 8.11, 8.00 (8.05);
  D0 13.62, 13.63, 13.64 (13.63).
- Likeness, man scene (seeds 42, 43, 44; line 0.68): A 0.294, 0.428, 0.365 (0 of 3); C 0.709, 0.627, 0.621 (1 of 3);
  D1 0.527, 0.555, 0.578 (0 of 3); D0 0.807, 0.817, 0.774 (3 of 3; as task 1756's card row, so the driver is right).
- So 2 + 2 carries the voice only in part: about 0.29 (served file) and 0.25 (card file) under one pass of the same file.
  The split arms say exactly the 11-word line (WER 0 on 6 of 6) and stop at about 4.7 s; one pass goes on with made-up
  words on 5 of 6 clips.
- Verdict by RULE-1783: line 1 (voice) misses and it is the split's own, line 2 (seconds) misses by 0.04 s (+0.44 s),
  line 3 (picture) holds, line 4 (VBench) waits for the CPU read (detached job vbcpu1783, table
  data/split-voice/measures/cpu/CPU.md), line 5 holds but for 1 clipped sample in 100,000. Nothing is pushed
  (`no_push`): rows and pairs as a proposal. Code commits af29dda7adec and 264031bf5552 stay on the task branch.

Next (in this order):
1. Job 4 (label sv4, the man scene): card file 3 + 2 (D2) and 4 + 2 (D3), served file 3 + 2 (A3): the ordered card arms
   on the scene where the voice can be read. Drivers job4.procs, go4-1783.sh, snd4 (snd3-1783.sh with sv4).
2. Notes: ROWS split + voice, PATHS split + voice, ROWS split + voice card, FASTEST voice-holding (drafts in
   scratch/notes-draft-1783.md; man-scene rows from this section). Due 15:30 PST.
3. `ttp obligation progress o850`, ledger entry 10016 on yyz2-d30u08, `tp-commit --check`, result.json (status done,
   `no_push`, `message` for chat c3897f6) by 15:44 PST.

## State at 15:03 PST 12-13 (run 7069, after the 7th compaction): all rows in, hand-off next

- Job 4 (sv4, the man scene, 14:54-14:57 PST): D2 card 3 + 2: 8.84 / 8.78 / 8.80 s (seeds 44, 42, 43; mean 8.81),
  likeness 0.680 (0.6802) / 0.739 / 0.714 (seeds 42, 43, 44): 3 of 3. D3 card 4 + 2: 9.58 / 9.50 / 9.59 s (9.56),
  likeness 0.741 / 0.791 / 0.734: 3 of 3. Served 3 + 2 was refused by my driver's own recipe table
  (`drive1783.py` lines 95-100; rc 6): not rerun (the served file's one pass holds 1 of 3).
- CPU VBench (line 4), `/home/smarton/fasth3/data/split-voice/measures/cpu/CPU.md`: subject A under B's range by
  0.0010 and 0.0002 (seeds 43, 44), background by 0.0006 and 0.0008 (seeds 42, 44), imaging holds: line 4 misses
  by the letter, by the size of B's own seed range.
- Verdict: lines 1 (voice; the split's on the served file), 2 (seconds, by 0.04 s) and 4 (VBench, by at most
  0.0010) miss; 3 (picture) and 5 (sound) hold. Nothing pushed (`no_push`); code af29dda7adec and tests
  264031bf5552 stay on the task branch.
- Fastest voice-holding setting (rule line 7): D2, the card's file, 3 small + 2 full, 8.81 s, +0.81 s to 8.0 s.
- Notes sent (texts in `scratch/note-*.txt`): ROWS, PATHS, WHY voice, ROWS card, FASTEST voice-holding, line 4 on
  CPU with the sized line and the box minutes.
- Left: ledger entry #10016 on yyz2-d30u08, `tp-commit --check`, result.json.
- 15:04 PST: `fin5-1783` (detached): picture lines of D2 (card 3 + 2, hedgehog scene, job sv2) against served plain
  2 + 2 (B), label em-sve1783: `/home/smarton/fasth3/data/split-voice/measures/em-sve1783/TABLE.md`. On raw clips
  D2 is a little better than B on every line (text flicker 0.34-0.36 against 0.36-0.39, leaves 0.22-0.24 against
  0.24-0.26, luma offset -4.0 to -4.6 against -5.6 to -6.3, sharpness 1.08-1.19 against 0.99-1.13, last frame
  29.5-29.6 dB against 28.3-28.6 dB), still camera. Pairs: `/home/smarton/fasth3/private/split-voice/pair-em-sve1783-s{42,43,44}.mp4`.
- Ledger entry #10016 on yyz2-d30u08 stays open to its end date (2026-12-16 13:59 PST): follow-up jobs reuse the tree.
- The hand-off builder: `scratch/result1783.py <result.json> <text file with the D2 picture sentence>`.
- 15:07 PST: `fin5-1783` ended rc 0. VBench first read on the device, D2 against B (seeds 42 / 43 / 44): subject
  0.9781 / 0.9772 / 0.9776 against 0.9785 / 0.9792 / 0.9791; background 0.9849 / 0.9836 / 0.9840 against
  0.9873 / 0.9875 / 0.9870; imaging 0.7832 / 0.7820 / 0.7800 against 0.7834 / 0.7833 / 0.7812. No CPU read of D2.

## State at 15:18 PST 12-13 (run 7069, 8th compaction): send-back closed, the 15:11 PST order is next

Read this section first. The hand-off of this run is `waiting` on the detached CPU scoring `vbd2-1783`.
- Hand-off check send-back (new-test check), closed:
  - The new tests on base 46dfa072d6a5 (a checkout of it with the test file of 264031bf5552):
    `python -m pytest models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py -q -p no:cacheprovider -k
    "reference_job_runs_the_stage or voice_request_with_anchored_pictures or voice_request_with_a_free_picture"`
    gives 4 failed, 2 passed: `reference_job_runs...[anchors0|1]` with `TypeError: _first_pass() takes 7 positional
    arguments but 8 were given`, `anchored_pictures...[pictures0|1]` with `ValueError: not enough values to unpack
    (expected 3, got 1)`. The 2 `free_picture_or_no_stage` ids pass there by design (they guard the one-pass path).
  - De-slop "long functions +1" was the test helper `_frame_request` (74 -> 90 lines, limit 80): its reference
    stand-ins are now `_stand_in_reference_encoders`, `_frame_request` is 80 lines. Test commit 6555128dbd4f;
    182 passed on the head (the two test files). The pipeline file is as in af29dda7adec, so the staged tree
    `tree-264031bf5552` on yyz2-d30u08 still is the measured code.
- Coordinator's order of 15:11 PST (exceptions of message ids 5116 and 3131), acked; in this order:
  1. D2 (card file, 3 + 2) picture against plain 2 + 2 on clips we have. Picture lines: `scratch/d2pic.txt` and
     `data/split-voice/measures/em-sve1783/TABLE.md`; pairs `private/split-voice/pair-em-sve1783-s{42,43,44}.mp4`.
     CPU VBench of D2 (hedgehog, 3 clips): detached `vbd2-1783`, list `data/split-voice/measures/cpu/vbcpu-d2.list`,
     logs `measures/cpu/vb-D2-s{42,43,44}.log` (the `VB {json}` line); B's CPU rows are in `measures/cpu/CPU.md`.
     Then the note `ROWS split + voice card D2 picture: ...`.
  2. Sound rows updated in the full forwards of the split too (about 20 lines in `pipeline_minimax_h3.py`, with its
     CPU test), a dated rule block before any clip, then one device job on yyz2-d30u08 (body at most 570 s): card
     file at 2 + 2 and 3 + 2 with it, served file at 2 + 2 with it, man scene and one more scene with a speaking
     person, seeds 42-44. Reads: likeness per seed against 0.68, seconds with the stage split, speech (does it stop
     at the line), loudness and clipping, wavs. A new tree must be staged on the box for the changed code.
  3. If that job has room, else one more job: served file at 6 and 8 forwards in one pass with the voice, and the
     card file at 3 + 2 on the second scene. `drive1783.py` lines 95-100 hold the recipe table: add the new arms.
  At most 2 more jobs, about 12 box-minutes. Notes: `ROWS split + voice full-sound: <holds at <s> | misses: which
  line>` with the gap to 8.0 s, and an updated `FASTEST voice-holding:`. Nothing is pushed unless each rule line
  holds. Chat time given: rows about 18:15 PST, at the latest 19:00 PST; FastH3's last job on the box ends about
  19:30 PST. The box is shared with tasks 1789, 1793 and 1795.
- Order o882 (Flash, message id 5482) is task 1793's: nothing changed here for it.
- The earlier hand-off text of this run (message, cells, metrics, tried) is in `scratch/result1783.py`'s output;
  the final hand-off of the task carries the follow-up "land the change on the owner's yes".

## Run 7087 (from 15:21 PST 12-13): the full-sound lever, jobs 5 and 6

- Step 1 of the 15:11 PST order is done (note 15:24 PST).
- Step 2, code: commit 3eac3ce13fc9 `minimax_h3: the refine pass of a request with a reference soundtrack returns its
  own sound` (`_denoise_refine` returns `(video_rows, sound)`; the sound is the stepped copy when
  `layout.num_condition_audio_rows`, else the first pass's rows as before). CPU tests: the two test files give
  183 passed on the head; with the previous head's pipeline file 5 fail (the new test and the 4 changed ones).
  Caveat for the hand-off: any request with a reference soundtrack and a refine pass now takes the refine pass's
  sound (no served cell: serving refuses references on the split).
- Rule block: `/home/smarton/fasth3/data/split-voice/RULE-1783-fullsound.txt` (read-only, 15:36 PST, before any clip
  of job 5; lines 9-13 and the verdict). `RULE-1783.txt` is untouched.
- Job plan (at most 2 jobs, about 10 box-minutes):
  - job 5, label `sv5`: proc `card` (ref2va, card) = man f2r2 (warm-up + seeds 44, 42, 43), man f3r2 (warm-up + 3),
    woman f2r2 (3, voice B), woman f3r2 (3, voice B); proc `served` (ref2va, v1t) = man f2r2 (warm-up + 3), woman
    f2r2 (3, voice B). Every clip also saves `<clip>-p1.wav`, the first pass's sound of the same clip (the control).
  - job 6, label `sv6`: served file, one pass with voice A on the man scene at 6 and 8 Euler forwards
    (warm-up + 3 each).
- Still to do before job 5 (nothing staged yet at 15:40 PST): `drive1783.py` (case `wom` in the token regex, the
  two v1t one-pass 6 / 8 voice entries of RECIPES, the `-p1.wav` capture around `_denoise_refine` and
  `_decode_audio`), `job1783.sh` tree name -> `tree-3eac3ce13fc9`, `job5.procs`, `job6.procs`, `stage5-1783.sh`
  (new tree with `--link-dest` against `tree-264031bf5552`; cases.json and frames with the woman scene of
  `/home/smarton/fasth3/private/voice-ref/set-woman`), `go5-1783.sh`; `ttp machines change add` for the new tree;
  then `ttp detach ... -- tt-project/t1783/go5-1783.sh`.
- After the jobs: likeness per seed for both sounds (spk1760.sh on yyz2-c31u02), speech stop, loudness / clipping /
  noise floor, picture twin check against jobs 3 and 4, seconds with the stage split; notes `ROWS split + voice
  full-sound: ...` and `FASTEST voice-holding: ...`; chat time about 18:15 PST, at the latest 19:00 PST.

### Run 7087, state at 15:44 PST (4th compaction)
- Done: code 3eac3ce13fc9 (full-sound lever, 183 tests pass), rule block `/home/smarton/fasth3/data/split-voice/RULE-1783-fullsound.txt` (15:36 PST), driver edit (case `wom`, served one pass 6 / 8 with a voice, `<clip>-p1.wav` = the first pass's sound of the same clip, decoded after the timed call).
- Not yet: job5.procs / job6.procs / job6b.procs, `job1783.sh` tree name -> `tree-3eac3ce13fc9`, stage5-1783.sh, go5-1783.sh, snd5-1783.sh, the plan check of the driver, the ledger entry of the new staged tree, the launch (`ttp detach go5-1783 ...`).
- Job 5 (label sv5): served 2 + 2 with voice on man (voice A) and woman (voice B) scenes, seeds 42-44; card 2 + 2 the same; card 3 + 2 the same (least critical last). Job 6 (sv6): served one pass 6 and 8 Euler with voice A on the man scene; job6b adds the card woman 3 + 2 rows if job 5 dropped them. At most these 2 jobs.
- Next step exactly: write those files, plan check with `python_env/bin/python tt-project/t1783/drive1783.py <procs>`, commit, ledger entry, launch, `ttp note`, hand off `waiting` on the detach's `retry_when` when the jobs outlast the run.

## state at 15:55 PST 12-13 (run 7087, after the 5th compaction)

Done since 15:44 PST:
- Drivers committed (d34b31e7f403): `tt-project/t1783/job5.procs` (label sv5: served file 2 + 2 with voice on the man
  and the woman scene, card file 2 + 2 and 3 + 2 on both, seeds 42-44, 21 tokens), `job6.procs` (label sv6: served file
  one pass 6 and 8 with voice, man scene), `job6b.procs` (job 6 plus the card woman 3 + 2 rows if job 5's deadline cut
  them), `stage5-1783.sh` (stages tree-3eac3ce13fc9 on yyz2-d30u08), `go5-1783.sh` (stage, job 5, job 6; one send a job).
- Box ledger #10068: `tree-3eac3ce13fc9` on yyz2-d30u08 (expires in 3 d; #10016 is the older tree).
- Launched 15:48 PST: `ttp detach go5-1783 ... -- tt-project/t1783/go5-1783.sh`. Log
  `tt-project/state/runs/7087/go5-1783.log`, rc file `go5-1783.rc` beside it; chain logs
  `/home/smarton/fasth3/data/split-voice/chain/t1783-sv5-*.log`. Staging done 15:49 PST; job 5 started 15:47:55 PST
  (served proc ended 167 s in, 7 rows, host load 42: the box is shared, read seconds with the load).
- Sound reads: `tt-project/t1783/snd5-1783.sh [sv5] [sv6]` (tracks to yyz2-c31u02, likeness + speech + loudness; the
  first pass's sound `<clip>-p1.wav` is a track of its own) and `snd5-1783.py` (tables in
  `/home/smarton/fasth3/data/split-voice/rows/LIKENESS-sv5.md`, rows in `rows/sound5.json`). Tested on jobs 3 and 4.

Next, in order:
1. `tail tt-project/state/runs/7087/go5-1783.log` for `go5-1783: job5 rc=` and `go5-1783: job6 rc=` (wait check:
   `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7087/go5-1783.rc`).
2. After job 5: `tt-project/t1783/snd5-1783.sh sv5` (detached, about 5 min), again with `sv5 sv6` after job 6.
3. Read against `/home/smarton/fasth3/data/split-voice/RULE-1783-fullsound.txt` lines 9-13: likeness per seed (man by
   sA, woman by sB), first-pass sound of the man scene against jobs 3 and 4 within 0.03, speech end, loudness within
   2 LU, clipped share, noise floor within 3 dB, picture twin of jobs 3 and 4, seconds against 7.71 s and 8.0 s.
4. Notes `ROWS split + voice full-sound: ...` and `FASTEST voice-holding: ...`; `ttp obligation progress o850` by
   17:24 PST; pairs and wavs to `/home/smarton/fasth3/private/split-voice/`; hand-off with `no_push` unless every
   rule line holds.

## state at 16:05 PST (run 7087, after the 6th compaction)

Both allowed jobs have run on yyz2-d30u08: no further device job.
- Job 5 (label sv5, tree 3eac3ce13fc9, 15:48-15:54 PST, 378 s, 21 rows): complete in
  `/home/smarton/fasth3/data/split-voice/out/sv5` (results.jsonl 21 rows, 18 mp4, 36 wav). The chain's
  pull was cut by its 150 s timeout (slow link, box load 40-100 from other tasks); finished by hand
  with three rsync calls (records, wav, mp4).
- Job 6 (label sv6, served file one pass at 6 and 8 forwards with the voice, 15:56-16:00 PST):
  complete in `out/sv6` (results.jsonl 8 rows, 6 mp4, 6 wav). The chain printed rc=7 "plan not done
  after 1 jobs" though `done` and `done-served` exist and every clip is here; the box load was about
  100 at its end, so its seconds carry that load.
- Seconds of job 5 (`rows/SECONDS-sv5.md`, from `tt-project/t1783/rows5-1783.py`): AF man 8.70
  (load 60, not a clean read), AF woman 8.40 (load 54), D1F man 8.14 (load 27) against D1 8.05
  (load 14), D2F man 8.87 against D2 8.81, D2F woman 8.86, D1F woman 8.25. Full-sound costs at most
  +0.06 to +0.09 s, not separable from the load. Sum of the parts = clip within 0.02 s.
- Picture twin (rule line 13): all 9 man-scene clips have the frames hash of jobs 3 and 4.
- Sound reads: detached `snd5a-1783` (`tt-project/t1783/snd5-1783.sh sv5`) measures job 5's 36 tracks
  on yyz2-c31u02; log and rc in run 7087's folder. Result: `rows/LIKENESS-sv5.md`.

Next steps, in order:
1. `python -I tt-project/t1783/rows5-1783.py > $D/rows/SECONDS-sv5.md` again (adds C6, C8).
2. When snd5a is done: `tt-project/t1783/snd5-1783.sh sv5 sv6` (detached) for job 6's tracks and the
   final `rows/LIKENESS-sv5.md`.
3. Judge `RULE-1783-fullsound.txt` lines 9-13; copy wavs and clips to
   `/home/smarton/fasth3/private/split-voice/`; notes `ROWS split + voice full-sound:` and
   `FASTEST voice-holding:`; hand-off (no_push unless every line holds).

## State at 16:20 PST 12-13: every job and read of the 15:10 PST order is done; only the hand-off is left

Results (10 s, 1344x768, seeds 42 / 43 / 44, yyz2-d30u08, tree 3eac3ce13fc9 for jobs 5 and 6):
- Rows: `/home/smarton/fasth3/data/split-voice/rows/SECONDS-sv5.md`, `rows/LIKENESS-sv5.md`, `rows/sound5.json`;
  pairs and wavs: `/home/smarton/fasth3/private/split-voice/sv5` (54 files) and `sv6` (12 files).
- Voice (line 0.68 on 3 of 3), the clip's own sound with full-sound:
  served 2 + 2 (AF) man 0.312 / 0.563 / 0.376, woman 0.529 / 0.497 / 0.442: 0 of 3 on both scenes.
  card 2 + 2 (D1F) man 0.769 / 0.781 / 0.784 (3 of 3), woman 0.748 / 0.722 / 0.665 (2 of 3, seed 44 under by 0.015).
  card 3 + 2 (D2F) man 0.784 / 0.810 / 0.775 (3 of 3), woman 0.692 / 0.702 / 0.670 (2 of 3, under by 0.010).
  served one pass 6 (C6) 0.723 / 0.532 / 0.620, one pass 8 (C8) 0.630 / 0.508 / 0.638: more forwards do not bring
  the voice on the served file. It is the file, not the forwards.
- Seconds (mean): AF man 8.70 and woman 8.40 (host load 60 and 54: marked, not taken again); D1F man 8.14, woman 8.25;
  D2F 8.87 / 8.86; C6 13.56; C8 17.49; beside A 8.04, D1 8.05, D2 8.81, C 9.83, B (plain 2 + 2) 7.71.
  The lever itself costs at most 0.06-0.09 s.
- Speech: every clip has the line. Man scene: full-sound tracks go on with made-up words after the line to about
  9.5 s (as one-pass clips do on 2 of 3 seeds); first-pass tracks of the 2 + 2 arms stop at the line.
- Sound: own tracks 0.7-5.1 LU quieter than the first-pass tracks, peak 0.63-0.91, nothing clipped.
  Loudness of C6 and C8 is unread: yyz2-c31u02 is on a machine-wide hold (hold 39) until 23:30 PST.
- Picture twin: 9 of 9 man-scene clips carry the frames hash of jobs 3 and 4.
- Verdict by RULE-1783-fullsound.txt: line 9 misses on the served file, so nothing is pushed (`no_push`): a proposal.
  Fastest setting that holds the voice: the card file at 2 small + 2 full with full-sound, 8.14 s (+0.14 s to 8.0 s),
  3 of 3 on the man scene, 2 of 3 on the second scene. It needs commit 3eac3ce13fc9 and the card file in serving.

Notes sent: `ROWS split + voice full-sound`, `FASTEST voice-holding`, `LOAD d30u08`, the reply to sulphur's note
60850f3720b69997 (our note 87b1123a82214691) and `SENT sulphur scorer paths`. Their texts: `scratch/note-*.txt`.

Checks: `ttp checks --target origin/ltx-rt` passed on 6ee80e593523 (4 checks); the ponytail lane passed on the same
head with two notes to handle before a landing: (1) return the refine pass's sound only when the first stage was
low-res (or a `shortcut:` comment), (2) one helper for the low-res keyframe block.

Box ledger on yyz2-d30u08: #10016 (tree-264031bf5552) and #10068 (tree-3eac3ce13fc9) stay open with their end dates;
a follow-up job reuses #10068.

Left: `ttp obligation progress o874`, `tp-commit --check`, result.json in the run folder (status done, no_push).
Open points for follow-ups: card one pass 6 on the second scene (the ceiling for seed 44), AF seconds on a calm host,
loudness of C6 and C8 after the hold.

## 16:40 PST: send-back of the new-test check, closed
The four new tests were run on the base commit 46dfa072d6a5 (its pipeline file under the head's test file, then
restored): 5 failed, 2 passed. The failing lines are in `self_check` of the hand-off (`scratch/result1783b.py`); the
log is `base-newtests.log` in the run folder of run 7087. `..._free_picture_or_no_stage_asked_runs_one_pass_as_before`
passes on the base as on the head: it guards unchanged behaviour.
