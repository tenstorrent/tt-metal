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

## Next steps (in order)
1. Rule file `/home/smarton/fasth3/data/split-voice/RULE-1783.txt` before any clip is opened, never rewritten.
2. Drivers in the worktree under `tt-project/t1783/` (own commits): job 1 = arm B (2 + 2 plain, t2va pipeline),
   arm A (2 + 2 with the man's voice) and arm C (one pass, 4 forwards Euler, voice), each a warm-up clip on seed 44
   then seeds 44, 42, 43, hedgehog ex4 first + last, 10 s, 1344x768; if room the woman's voice on seed 42 in arm A.
   Job 2 = card file: D0, D1, D2 (D3 with room). Each job at most 600 s (body 570 s).
3. Stage my head's tree on the box (ledger entry with `ttp machines change add`), `ttp occupancy yyz2-d30u08
   --step test`, launch detached under `ttp lock yyz2-d30u08`, note the job, `fasth3-box-hours add` after.
4. Clips back to `/home/smarton/fasth3/data/split-voice/`, pairs to `/home/smarton/fasth3/private/split-voice/`,
   likeness, sound quality, picture lines, VBench (`fasth3-score --device`), notes `ROWS split + voice:`,
   `PATHS split + voice:`, `ROWS split + voice card:`, `FASTEST voice-holding:`.
5. Landing when the lines hold: `-land` branch from origin/ltx-rt with code + tests only (230 added lines),
   ponytail review, `ttp checks --target origin/ltx-rt`, `ttp push --detach`, `landed:` note, note to sulphur,
   `SENT split + voice:` note, obligation receipt, ledger settled, `tp-commit --check`, result.json with cells
   first-note, cpu-test, seconds-split-voice, seconds-split-plain, seconds-onepass-voice, likeness, picture-lines,
   verdict, card-split-2p2, card-split-next, card-onepass, sound-quality, fastest-voice-setting.
