# Task 2062: ErosMax 4 + 1, 5 + 1 and 3 + 1 (colour step + second-pass sound) beside the served 8 + 3

No verdict of ours: ltx-rt-mac owns the criteria, the visual read and the verdict. Every clip is kept.
Luma lines are read on raw clips; the serving host corrects them for users. Against Console: not measured.

## Request keys of each arm (written before any render)

All arms: tree 0f426385c2fe2381ed95a535656dd03b070dac67 (the `serve:` line), build 91b739f8f40b, weights
erosmax-v1/v1t.safetensors with the learned upscaler, first + last picture (home.png as both), 10 s, 1344x768,
seeds 42-44, the prompt of task 2055. Serving's worker env: H3_SOL_ATTN=0 (dense), to_qkv hifi2, SDPA and FF-up
lofi, MINIMAX_H3_AGMM_MODE=balanced, H3_VAE_TILE_OVERLAP=32, MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1.
Per request: MINIMAX_H3_PROMPT_KEYFRAMES=1, MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned,
MINIMAX_H3_LCM_DEVICE_STEP unset.

| arm | small + full | SAMPLER | LOWRES_STEPS | REFINE_STEPS | steps | colour step | second-pass sound |
|---|---|---|---|---|---|---|---|
| srv (8 + 3 as served) | 8 + 3 | lcm | 8 | 3 | 9 | no (not in the tree's table) | on, by the tree's table |
| fast31a / fast31x10 (fast 3 + 1 as served) | 3 + 1 | euler | 3 | 1 | 4 | on, by the tree's table | on, by the tree's table |
| e41 / e41x10 | 4 + 1 | euler | 4 | 1 | 5 | on: MINIMAX_H3_REFINE_COLOR=const | on: answered in the job (T2062_SOUND_ROW=1) |
| e51 / e51x10 | 5 + 1 | euler | 5 | 1 | 6 | on: MINIMAX_H3_REFINE_COLOR=const | on: answered in the job (T2062_SOUND_ROW=1) |
| e31cs / e31csx10 | 3 + 1 | euler | 3 | 1 | 4 | on: MINIMAX_H3_REFINE_COLOR=const | on: T2062_SOUND_ROW=1 |

- On the serve tree fast 3 + 1 already has both: policy.py `REFINE_SOUND_ON` holds (3,3,1,"euler") and
  `REFINE_COLOR_CONST` holds the 1344x768 10 s first + last row of 3 + 1 Euler. So e31cs is fast 3 + 1 as served with
  the two set by key: the same settings; its difference from fast31a is run to run.
- 4 + 1 and 5 + 1 are in neither table. The colour step is a request key. The second pass's sound is not: serving
  them needs a `REFINE_SOUND_ON` row (4,4,1,"euler") / (5,5,1,"euler") on ltx-rt (a follow-up of a landing, not done here).
  In the job the driver answers `refine_sound_listed` with yes for a cell that sends T2062_SOUND_ROW=1.

## Jobs (yyz2-c21u08, tt-buddy's broker, send.sh, each 570 s, preemptable, BROKER_BOX_QUIET=1)

- j1: srv, fast31a, e41, e51, e31cs; seeds 42-44 single clips, exported with sound (15 kept clips; about 449 s planned).
- j2: fast31x10, e41x10, e51x10: 10 requests at once each, seeds 42-51 (about 414 s planned).
- j3: fast31x10, e31csx10 (about 280 s planned).
- Cells: e41-s42..44 and e51-s42..44, e31cs-s42..44 from j1; e41-b10, e51-b10 from j2; e31cs-b10 from j3.
- No 8 + 3 at once on this box: task 2055's 14.03 s (blx04) is the only at-once 8 + 3 figure.
- A job that ends with 7 is sent again as <job>-<next try>; done-<cell> files skip what is finished.

## Kit

drive2062.py (cells, single clips), b10_2062.py (10 at once), run2062-box.sh (the job body), stage2062-box.sh
(job files, inputs, tree-0f426385c2fe as hard links of the lane's tree-d6bd9cd803a3 + 4 files), chain2062-box.sh
(j1 -> j2 -> j3, copy back to /home/smarton/fasth3/data/t2062/out/<job>, state file box-chain.state there).

## State

- 03:05 PST 12-17: kit written, nothing staged or sent yet. Next: stage under `ttp lock --cpu yyz2-c21u08`, ledger
  entries, first reply to 66b2e2f9d47efc9b, scale note, `ttp detach t2062-box ... chain2062-box.sh`.
