# t1110: does the fp32 torch reference with the Mystic 0.25 weights repaint the background?

Case: LTX ex4 (hedgehog), start frame only, seed 42, video-half prompt, Mystic 0.25 (`/home/sulphur/models/v1/v1tm025.safetensors`),
8 forwards all dense. Tree: ltx-rt tip 2c54fa19e0ee (copy: `/home/smarton/fasth3/data/t1110/tree-2c54fa19e0ee`).
No push: a measure and a look.

## Where things are
- Rule, written 15:19 PST 12-01 before any new clip was opened, never rewritten:
  `/home/smarton/fasth3/private/fine-noise/repaint-reference/RULE.txt`. Results go beside it: `TABLE.txt`, `clips/`, `strips/`, `bgkept.jsonl`.
- Data (at most 10 G): `/home/smarton/fasth3/data/t1110/` (`dev/` the device job's output, `in/` the case's start frame and
  prompt, `time/` one-block timings, `ref-<cell>/` the reference run, `jit/` a copy of the kernel cache: remove at the end).
- Ledger entries on blx04: #6877 (data folder, undo `rm -rf /home/smarton/fasth3/data/t1110`), #6878 (result folder).
- Scratch: `/tmp/t1110.NjBGfR` (remove at the final hand-off).

## Scripts (this folder)
- `drive_t1110.py`, `run1110.sh`, `blx04-submit.sh`, `chain1110.sh`: the device control, one 600 s preemptable broker job a
  chain step, one model load, one request a cell (order in `CELLS`; `cells.<label>` narrows a chain). Each cell leaves in
  `dev/`: `<cell>.key0.png` (the prepared start frame), `.presentation.pt`, `.prompt.pt`, `.cond.pt`, `.noise.pt`, `.rows.pt`
  (final latent rows before the decode), `.audiorows.pt`, `.yuv` (decoded frames), `.ok`; rows in `renders.jsonl`.
- `post1110.sh [cell...]`: each ok cell -> the crf 17 export (`clips/dev-mystic025-dense-<cell>.mp4`), the strip, the bgkept line.
- `ref1110.py`: the fp32 torch reference of the start-frame recipe (`time`, `encode`, `run`, `decode`, `mp4`); `time1110.sh`
  times one block at candidate cells. All CPU work through `tt-project/harness/bin/fasth3-cpu` (one process, 4 threads).
- `bgkept.py` (copy of the chat agent's measure), `strip1110.sh` (stills at 0/25/50/75/100%).

## State
- 15:26 PST first read of the chat agent's existing clips (arm unverified): 4 s kept_min 0.56 and 6 s 0.55 keep the
  background by stills, 10 s 0.372 repaints from 50%. So the repaint likely needs about 10 s.
- 15:48 PST chain `chain1110-ctl` (detached from run 4036) submitted broker job 008. Its log: `chain1110-ctl.log`, state
  `chain1110-ctl.state`, end marker `chain1110-ctl.done`, results `chain1110-ctl.results`.
- 15:52 PST coordinator update: chart where the repaint starts (10 s at lower sizes; 8 s and 6 s at 1344x768; 10 s at
  1344x768 is not rendered again: the chat agent's all-dense clips of 15:18-15:22 PST in `/home/smarton/chat-run/drift2/`
  stand for it, bgkept 0.38 / 0.59 / 0.25 for seeds 42-44); send the chart by `ttp notify` when it exists; reference only
  if a repainting cell fits about 3 h of CPU, else notify the sizing and propose the nearest cell. Cell order changed
  for it before job 008 started (seed 44 cells added).
- Job budget: 2 jobs plus one retry. Chain `ctl` (T1110_MAXJOBS=2) is job 1 and its retry; a second chain is job 2.
- Reference hours, measured (one fp32 block on 4 threads through fasth3-cpu, `time/*.log`; x 50 blocks x 8 forwards):
  8 s at 448x256 29.1 s a block = 3.2 h (0.40 h a forward); 10 s at 448x256 38.8 s = 4.3 h (0.54 h a forward);
  10 s at 672x384 114.6 s = 12.7 h (1.6 h a forward). By the same scaling 4 s at 1344x768 and 10 s at 896x512 are
  about 28 h, 10 s at 1344x768 about 4.6 days. Plus the encode (127 s measured at 448x256), the 40 G load, the decodes.
- 16:02 PST encode smoke test passed (`test/`, 448x256: 376 tokens, vision grid 1x16x28, 127 s).
- 16:08 PST sweep check (update item 4): see the note of that time; job 008 was queued at 15:48 PST, before the
  update, behind jobs 005-007 of other tasks.

- 16:03 PST detached from run 4036: `runtest1110` (a tiny end-to-end run of `ref1110.py run`, `decode`, `mp4`: 22 frames at
  448x256, no device dump; output `/home/smarton/fasth3/data/t1110/test/run/`, about 30 min; not a result: check that
  `test/run/ref.mp4` opens on the start frame and holds a picture) and `post1110` (`waitpost1110.sh ctl`: waits for
  the chain's end marker, then `post1110.sh` and the strips and bgkept lines of the relayer's three served 10 s
  clips, `strips/relayer-served-mystic025-dense-10s-1344x768-s4x.png`). Their logs and `.rc` files: `tt-project/state/runs/4036/`.
- `chart1110.py ROWS.tsv bgkept.jsonl`: the table from hand-written rows (clip, where, attention, length, size, seed,
  forwards, export, stills 50%, stills 100%, strip) plus the bgkept numbers, their band and the line by the rule.

- 16:07 PST coordinator update: job 008 stays; a later job of ours goes only once a job of task #1109 (the strength
  sweep) with a higher id is in the broker's queue or recent list, or 30 minutes after our last job ended (then a
  note): `run1110.sh ... check` waits for that (the chain calls it before every submit). The moment the control's
  clips are scored: `ttp notify` (normal) kept_50, kept_100, kept_min, strip and clip paths per length, size and seed,
  whether a 10 s 1344x768 seed 42 clip from blx04 is among them (no: taken out on the 15:52 PST update), and when the
  reference can end. Task #1111 cleared the fuse arithmetic (the served file is Turbo + 0.25 x the Mystic LoRA, our
  tree adds nothing at load): a reference that repaints points at the weights on this base, one that keeps at our port.
- 16:15 PST run 4036 handed off waiting on `post1110` and `runtest1110`. The smoke test holds this task's one
  fasth3-cpu place until about 16:41 PST (8 forwards x 280 s), so the post step starts after it.

## Next step
0. On the wake: `tail tt-project/state/runs/4036/post1110.log`, `cat tt-project/t1110/chain1110-ctl.results`,
   `/home/smarton/fasth3/data/t1110/dev/renders.jsonl` (ok cells, `step_s`), `dev/run.last.log` (lines with `attention: `
   say dense); the smoke test's `test/run/ref.mp4` (first frame against `test/key.png`). A failed job: its last 20 log
   lines and first error line (`/var/log/tt-device-broker/*_<id>.log`).
1. When `chain1110-ctl.done` exists: read `dev/renders.jsonl` and `dev/run.last.log` (dense confirmed by the log lines with
   `attention: `, 8 forwards a cell); `bash tt-project/t1110/post1110.sh`; read each strip by RULE.txt; write the length
   chart; `ttp notify` it.
2. Pick the cheapest cell that repaints (stills and kept_min < 0.40) whose reference fits about 3 h (hours from
   `time/*.log`: 50 blocks x 8 forwards x one block's seconds). None: notify the sizing, propose the nearest cell, stop.
3. Reference of the picked cell, detached (one fasth3-cpu process at a time; device-clip post work first, the lock is
   per task): `ttp detach ref1110 --cores 4 --idle-ok ... -- bash tt-project/t1110/refrun1110.sh <cell>`. It writes
   `/home/smarton/fasth3/data/t1110/ref-<cell>/` (`<step>.log`, `<step>.done`, `fwd<i>.pt` after each forward: a
   rerun resumes) and ends with `all.done`. Steps: the device's final rows through the fp32 torch VAE
   (`clips/dev-latents-torchvae-mystic025-dense-<cell>.mp4`), encode, run, decode, `clips/ref-fp32torch-mystic025-exact-<cell>.mp4`,
   strips and bgkept lines for both.
4. `TABLE.txt`, the answer by RULE.txt, `ttp notify`, `ttp obligation receipt o379`, result.json.
