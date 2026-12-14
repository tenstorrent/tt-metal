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

## Next step
1. Wait for the chain: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7442/t1905-chain.rc`.
2. Read `/home/smarton/fasth3/data/t1905/chain.status` (`v1 <code> fetched <yes|no> clips <n> rows <yes|no>`),
   `tt-project/t1905/broker/v1.rec`, `/home/smarton/fasth3/data/t1905/rows/table.md`, the strips in
   `/home/smarton/fasth3/data/t1905/look/`. On a failure: first error line and last 20 lines of
   `/home/smarton/fasth3/data/t1905/jobs/v1-erosmax.log`. Code 7 with fewer clips: report what is there; one more
   job with a new tag (v2) goes on where v1 stopped only if the arms at seed 42 are not complete.
3. Rows under a new dated heading of `/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md` (beside task
   1900's section, before `## Twin check`), with the caveats of the plan above.
4. `ttp note "ROWS eros voice prompt: ..."` (rows, one sentence: pictures, prompt, or both), then
   `ttp note --to sulphur` (text kept in `/home/smarton/fasth3/data/t1905/out/note-sulphur.txt`).
5. tp-commit, result.json (cells: job, ecapa, twins, sound, table, note-sulphur; `message` for the chat; no_push).
