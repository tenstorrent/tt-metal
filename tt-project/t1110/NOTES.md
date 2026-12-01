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

## Next step
1. When `chain1110-ctl.done` exists: read `dev/renders.jsonl` and `dev/run.last.log` (dense confirmed by the log lines with
   `attention: `, 8 forwards a cell); `bash tt-project/t1110/post1110.sh`; read each strip by RULE.txt; write the length
   chart; `ttp notify` it.
2. Pick the cheapest cell that repaints (stills and kept_min < 0.40) whose reference fits about 3 h (hours from
   `time/*.log`: 50 blocks x 8 forwards x one block's seconds). None: notify the sizing, propose the nearest cell, stop.
3. Reference of the picked cell, detached, through fasth3-cpu:
   `ref1110.py encode --key dev/<cell>.key0.png --prompt-file in/prompt-video.txt --dev dev/<cell> --out ref-<cell>/embeds.pt`,
   then `run --ckpt /home/sulphur/models/v1/v1tm025.safetensors --embeds ... --key ... --dev dev/<cell> --out ref-<cell>`
   (saves `fwd<i>.pt` after each forward, resumes), then `decode` of `ref-<cell>/final.pt` and of `dev/<cell>.rows.pt`
   (same fp32 torch VAE), `mp4`, strips, bgkept.
4. `TABLE.txt`, the answer by RULE.txt, `ttp notify`, `ttp obligation receipt o379`, result.json.
