# LightX2V v1.3, forward 1 on a device, read per block (FastH3 task 1876)

Ordered by the owner's agent in message id 5771 (02:16 PST 2026-12-14). Measurement only: no code change, no fix proposed
(project ltx-rt-mac owns the diagnosis).

## What was run

- Tree: ltx-rt bd5ff4ccf50e, `MiniMaxH3TurboPipeline` (base H3 + the 4-step adapter).
- Adapter: `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors`, rank 128, alpha 8.0,
  sha256 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b.
- Case: hedgehog ex4 start picture, seed 44, 107 frames, 1344x768, forward 1 (sigma 1.0). Sequence on the device 34,892
  rows: text [0,1272) | start picture [1272,2280) | audio [2280,2636) | target video [2636,34892).
- Box: yyz2-d30u08, through its broker (preemptable, limit 600 s). Not a timing job: no seconds row.

| broker job | tag | what | rc file (rc) | chip clock inside the job | 1-minute host load |
|---|---|---|---|---|---|
| 147 | dev-f1 | forward 1 from the authors' noise and picture rows with our own prompt rows (first try, not used for the rows) | dev/dev-f1/job.rc (0) | 1350 MHz on 32 chips | 19.44 after the load, 24.0 at the end |
| 152 | dev-f1-ptext | forward 1 from the authors' noise, prompt rows and picture rows ("same noise arm") | dev/dev-f1-ptext/job.rc (0) | 1350 MHz on 32 chips | 9.8 after the load, 8.02 at the end |
| 161 | dev-fed | the authors' fp32 block 0 inputs fed in before block 0 ("fed arm") | dev/dev-fed/job.rc (0) | 1350 MHz on 32 chips | 9.12 after the load, 6.81 at the end |

(The chips idle at 800 MHz before and after each job; 1350 MHz is read while the model is loaded.)

- Authors' side (CPU, yyz2-d26u08, 8 threads at nice 19): diffusers `MiniMaxH3Transformer3DModel` with the adapter
  unmerged (PEFT), forward 1 in fp32 and once more with the blocks, context_embedder, token_refiner and norm_out in bf16
  (the bf16 control). No 3.5-5 h render was made: one forward each.
- Rows: a fixed row subset chosen before any compare (video 363 rows, audio 45, text 80); the velocity is read in full.
- Reading rule: `RULE.txt` in this folder, written 02:55 PST before any compare, not rewritten.

## Files (blx04, /home/smarton/fasth3/data/lightx2v-block-read/)

- `RULE.txt`, `RESULT.md` (this file)
- `velocity-first.json` (job 152), `velocity-fed.json` (job 161): velocity level, in full
- `tables/T-blocks0-5.md` (+ .json), `tables/T2-ctl.md`: the first rows (04:04 PST)
- `tables/T-blocks-first.md` (+ .json, .rule.json): blocks 0-21 with the fed arm (04:35 PST)
- `velocity-ctl.json`: velocity level with the bf16 control column
- `tables/T-blocks-all.md` (+ .json, .rule.json): all 50 blocks, last norm, velocity (once the authors' fp32 run ended)
- `dev/<tag>/`: job.log, job.rc, scalars.json, points.json, v.pt, va.pt of each device job
- `sub/<tag>/`: the device's row subsets per point; `pkg-b0/`: the authors' block 0 inputs as fed
- Scripts: tt-metal `tt-project/t1876/` (sub1876.py, cmpsub1876.py, rule1876.py)
