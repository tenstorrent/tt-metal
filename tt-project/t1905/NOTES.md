# Task 1905: reference voice on the no-person scene, pictures apart from the prompt (ErosMax as served, 2 seeds)

no_push: test clips, scores and table rows only.

## Plan (09:40 PST 12-14)
One broker job on yyz2-d30u08, tag `v1`, budget 570 s, one ErosMax load (v1t, comfy_pruned, 8 dense forwards, ref2va,
first + last picture, 10 s 1344x768), voice male3, 8 clips in this order (the plain twins of seed 43 last):
- arm (a): the owl pictures (task 1900's ex1) + a prompt that keeps the owl scene, has the owl keep its beak closed and
  has a man say the man's line off screen in a calm voice. `kit/in/owl/`.
- arm (b): the man's prompt (private/voice-ref/set/prompt.txt) + start and last pictures of an empty room. `kit/in/room/`.
  The pictures are cut from our own generated clip tt-project/baselines/t19/conv_gen0.mp4 (frames at 2.67 s and 2.75 s,
  the part right of the man, x 1335-1920, mirrored to 16:9 and scaled to 1344x768): a soft purple studio wall with LED
  strips, a lamp and a window; no person, no mascot, no user data.
- tags: a-s42-male3, b-s42-male3, a-s43-male3, b-s43-male3, a-s42-plain, b-s42-plain, a-s43-plain, b-s43-plain.

Files: drive1905.py, box/r1905.sh, plan-eros.json, stage1905.sh (kit -> box), chain1905.sh (gate, send, fetch, score),
rows1905.py (prep, table). Data: /home/smarton/fasth3/data/t1905 (ledger 10519 on blx04).

Gate (message id 5963): the chain sends only when no job of tasks 1891, 1895, 1901, 1903 runs or waits at the broker.

## State
- 09:35 PST: broker idle (nothing runs or waits). Kit written.
- 09:37 PST: kit staged on yyz2-d30u08 (`stage1905.sh`: 11 files, hashes match), box folder
  `/mnt/raid/smarton/fasth3-d30u08/t1905` in the ledger as change #10524 (data folder on blx04: #10519).
  No-device collect check on the box passed (`r1905.sh collect erosmax`: 1 test collected).
- Kit committed as 5deee4e86648 on fasth3-opt.
- 09:39 PST: chain started detached: `ttp detach --step none t1905-chain --idle-ok "waits on the yyz2-d30u08 broker"
  -- tt-project/t1905/chain1905.sh v1` (pid 3846671). Log `tt-project/state/runs/7442/t1905-chain.log`,
  code file `tt-project/state/runs/7442/t1905-chain.rc`.
- 09:39 PST: the gate is closed: broker job 264 of task 1891 (`t1891/job.sh run s2 570`) runs on yyz2-d30u08.
  The chain looks every 60 s (last look in `/home/smarton/fasth3/data/t1905/gate.last`), sends job v1 once no job of
  tasks 1891, 1895, 1901, 1903 runs or waits, and gives up after 70 looks (`chain.status` = `gate closed`, code 75):
  then start the same chain again, nothing was sent.
- Plan note posted. No job sent yet, no rows yet.

## Result (09:57 PST 12-14): done
- 09:46-09:50 PST: the gate opened, the chain sent broker job 266 (tag v1) on yyz2-d30u08; exit 0, 8 of 8 clips
  (`broker/v1.rec`, `/home/smarton/fasth3/data/t1905/chain.status` = `v1 0 fetched yes clips 8 rows yes`). The job
  log's only "error" matches are the "Unable to set process priority" warnings. Box time recorded with
  `fasth3-box-hours` (no seconds are a result of this task).
- Scores (`rows1905.py` through `fasth3-cpu`): `/home/smarton/fasth3/data/t1905/rows/table.md`, `ecapa.json`,
  `stats.json`. ECAPA span / whole against male3, line 0.68:
  - (a) owl pictures, prompt: a man says the line off screen: 0.32 / 0.33 (seed 42), 0.37 / 0.37 (seed 43);
    against its plain twin 0.60 / 0.59 and 0.72 / 0.72.
  - (b) empty-room pictures, the man's prompt: 0.68 / 0.68 (seed 42), 0.65 / 0.65 (seed 43); against its plain
    twin 0.13 / 0.14 and 0.13 / 0.13.
  - plain twins against male3: -0.07 to 0.00.
  - beside them, task 1900 (seed 42): owl pictures + owl prompt -0.08 / -0.07; man's pictures + man's prompt
    0.63 / 0.63.
  - sound: 8 of 8 tracks with speech, 0 clipped samples, level -16 to -20 dB, noise floor -43 to -70 dB; in arm
    (a) the voice clips have less speech (share 0.32) than their twins (0.72, 0.55).
- Answer: both. The prompt is the larger part that could be isolated (-0.08 -> 0.32 / 0.37 on the same owl
  pictures, still under the line). A person in the pictures is not needed (0.68 / 0.65 on an empty room).
  Not separated: in arm (b) the model brings the man into the room on its own (frame 120 of all four (b) clips), so
  (b) has a speaker in view and (a) has none; whether the rest of the gap on the owl scene comes from the owl
  pictures or from having no speaker in view is open (follow-up proposed in the hand-off).
- `hold1905.py` (new; through `fasth3-cpu`): every clip starts and ends on its pictures (luma PSNR first / last:
  arm (a) 24.0 / 27.4-27.8 dB, arm (b) 31.1-31.7 / 31.2-32.0 dB; `rows/hold.json`). The strips in `look/` sample
  frame 240 of 243, not the last frame. Arm (b) seed 42 cuts from the man to the empty room in the last 2 frames
  (the prompt asks for a man, the last picture has none: the test's own doing); seed 43 leaves over about 6 frames.
- Stage table: section "State 09:56 PST 12-14: the reference voice on the no-person scene, pictures apart from
  the prompt ... (task 1905)" in `/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md`, before
  `## Twin check`. The two notes cite it as "State 10:05 PST 12-14" (written ahead of the clock; a line under the
  heading says so).
- Notes: `ROWS eros voice prompt:` posted 09:55 PST; rows to sulphur, inbox id e2e46286043d0ee1 (text in
  `/home/smarton/fasth3/data/t1905/out/note-sulphur.txt`).
- Nothing of this task runs or waits. Ledger: #10519 (data folder on blx04), #10524 (box folder).

## Next step
None for this task. Open question for a follow-up: one job that splits "owl pictures" from "no speaker in view".
