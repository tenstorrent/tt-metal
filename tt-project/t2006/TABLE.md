# Task 2006: step times, fast ErosMax forms, sparse attention (records only, 12-16 PST; no device job, no new measurement)

## Part 1: seconds per forward, 10 s 1344x768 (same token count for ErosMax and base H3: ErosMax is the H3 architecture)
| model / forward | s per forward | job / box / date / commit | clock / load |
|---|---|---|---|
| ErosMax small (896x512 low-res) | 0.63-0.67 | task 1995 job 158 (0.67); task 1971 job 067 | blx04, 12-16, ltx-rt 02551066d492; clock 1350 MHz, load 20-30 |
| ErosMax full | 1.79-1.92 | task 1995 job 158 (1.92, 11 forwards = 11.1 s, clip 13.63 s); task 1777 | blx04 / calm yyz2-d30u08 |
| HyperFlow 8 (dense, full size) | 2.24-2.25 (first+last: 2.52-2.55) | tasks 1586/1122, hyperflow-times row 12 (19.15 s clip, c21u08, 12-12, task 1712) | see TABLE.md of hyperflow-times |
| LightX2V 4 | 2.60 | task 1122, clip 12.32 s | |
| Flash (author's CPU-side times) | 13.54 / 14.20 / 15.22 s a clip | hyperflow-times TABLE.md | |

Is a full-size HyperFlow forward slower than a full-size ErosMax forward? Yes on record: about 0.3-0.45 s (17-25%).
The two were never timed in one job on one box and clock, so the gap carries box and clock differences.
Per-step x steps: HyperFlow 8 x 2.245 = 17.94 s; clip 19.64 = 0.16 + 0.12 + 17.94 + 0.01 + 1.32 + 0.08 (encodes, set-up, forwards, other, decode, other; residue 0).
ErosMax 8+3 web default: 8 x 0.67 + 3 x 1.92 = 11.12 s forwards; clip 13.63 s (task 1995); residue (encode, upscaler, decode, export) 2.5 s.
Spec's "~23.4 s a clip / ~2.6 s a step" for HyperFlow: not on record. Records: 19.15-20.0 s text and start picture, 22.2-22.7 s first+last; 2.6 s is the LightX2V forward.

Why (each cause, with evidence):
- Resolution: no. Same 1344x768, same tokens, both models.
- CFG / second forward per step: no. Pipeline has cfg_parallel=None (pipeline_minimax_h3.py:1278); one forward per step in both.
- Low-res first steps: yes, this is most of "ErosMax steps are cheaper on average": ErosMax fast recipes run their early forwards at 896x512 (0.67 s), HyperFlow runs all 8 full size.
- Attention kind: ErosMax (10eros-max) runs Sol-sparse by default (policy.py:110); v1t (the served low-step file) runs dense (policy.py:132). HyperFlow runs dense (preset exists policy.py:91, not default-on). So no sparse advantage for v1t; not the cause for v1t.
- Matmul precision: ErosMax pruned files carry LoFi to_qkv/FF-up/ring-SDPA and BALANCED all-gather pins (pruned_speed_defaults, pipeline_minimax_h3.py:2243), except v1t stems drop them unless flags ask (policy.py:139) and serving's env turns most back on (task 1997). Base H3 is ACCURATE/HiFi (agmm_config.py:105-113), but hyperflow-times line 8 says HyperFlow runs "LoFi on". Probable cause of the 17-25%: not known from records.
- Step cache, padding / dynamic length, adapters folded: not known from records for this gap.
Settling job (not run): one blx04 broker job, 10 s 1344x768, arms HyperFlow 8 dense and ErosMax v1t full-size forwards dense with the same flags, one box, one clock, 2 clips each, drop first; about 12 minutes.

## Part 2: fast ErosMax forms (10 s 1344x768)
| recipe (small + full, sampler) | request kind | s/clip, job, box | quality status | on ltx-rt | default | served today / key | second-pass sound |
|---|---|---|---|---|---|---|---|
| 3 + 1 Euler | first+last (stream) and quality fast | 5.97 (6.24 with export) task 1971 job 067 blx04, clock 1350 MHz; 6.48 ef10 | listed in PROMPT_TEXT_ONLY, level with frames-in-prompt (policy.py ~237-262); fl6 5 s miss (task 1971 VERDICT) | yes | yes for listed jobs | served | fix d9b4f57fe8db on ltx-rt, NOT in serve c3aa12b56948; key MINIMAX_H3_REFINE_SOUND=off turns it off |
| 2 + 2 | first+last stream | 7.77 task 1777, calm yyz2-d30u08 (as served 9.25) | holds on seeds 42-44 (task 1777, 11:34 PST 12-13), gap -0.23 s to 8.0 | split keys sent to sulphur (note 341f48e3ad5c39ed); not in PROMPT_TEXT_ONLY list as read | no | no; needs the owner's agent's word after sulphur's one-box proof | not confirmed from records |
| 3 + 2 | first+last stream | 8.45 task 1777 | holds (task 1771, 10:40 PST 12-13) | same as above | no | no | same |
| one pass 4 Euler (as served stream) | first+last / text | 9.25 (task 1777); text 8.71 (task 1971) | reference | yes | yes | served | one pass: n/a |
| 4 + 2 | | | missed on 8+3 job 118 (task 1971) | | no | no | |
| 4 + 3 LCM (picker's 4) | start picture | 10.98-11.52 (task 1971 fl10p4) | listed for start-frame at 10 s: background kept on 3 seeds, 30% less fur flicker; single-seed misses on timing job | yes | listed | served on pick | |
| 6 + 2 | | | missed (task 1971 job 118) | | no | no | |
| 8 + 2 | | task 1994 still running | pending | | no | no | |
| 8 + 3 LCM (web default) | start picture | 14.42 (13.65 with MINIMAX_H3_LCM_DEVICE_STEP=1; 13.35-13.63 task 1997) | served baseline | yes | yes | served | chroma trim list policy.py ~580 |
Sampler key MINIMAX_H3_SAMPLER (Euler when unset); low-res scale/upscale keys MINIMAX_H3_LOWRES_SCALE/_UPSCALE; refine passes MINIMAX_H3_REFINE_STEPS; none of the 2 + 2 keys re-read this run: "not confirmed from records" beyond note 341f48e3ad5c39ed.
Commits on ltx-rt and NOT in serve line c3aa12b56948 (git merge-base --is-ancestor): d9b4f57fe8db, c378b3b31b80, 43af2ee2c2d5, b8e76868a126.

Fast checkbox: 3 + 1 Euler (about 6.0 s) is the one that is already listed, level with frames-in-prompt, and under the 8.0 s target with 2 s to spare; it needs serve to take d9b4f57fe8db (sound) first. 2 + 2 (7.77 s) holds and is also under 8.0 s but is not listed and needs the owner's agent's word. Open: serve line lacks the sound fix; 4+2/6+2 miss; 8+2 pending.
gap: clip time against the target (8.0 s for the 10 s clip); 3+1 at 5.97-6.5 s is under it, 2+2 7.77 s is under it, 8+3 web default 13.6 s is 5.63 s over; open cuts for the web default (task 1997 list): LCM device step 0.77 s measured, others estimated; gap left 5.63 s before the cuts.

## Part 3: sparse attention today (origin/ltx-rt)
- Sol schedule: SolSchedule (policy.py:70); first dense_steps forwards dense, the rest sparse. Presets (policy.py:91): 10eros-max tau 1.13, dense_steps 3, dense_layers 0; hyperflow dense_steps 3, no sinks; lightx2v dense_steps 2.
- Default-on only for 10eros-max (policy.py:110); v1t runs dense (policy.py:132); Mystic fuses have per-job entries (policy.py:132).
- Dense-sparse-dense: no served form runs it. The key H3_SOL_SPARSE_STEPS=<first>-<last> (policy.py:367, sol_sparse_steps policy.py:371; step test pipeline_minimax_h3.py:4574, job form 4620; commit 46dfa072d6a5, 12-13) makes forwards after <last> dense; unset by default.
- Flash: FLASH_DENSE_FORWARDS = 4 (pipeline_minimax_h3_flash.py:89); a 4-forward request runs all dense (flash.py:433); 6 forwards run the base-class Sol schedule.
- Records on the user's tip: sparse on the last forwards hurt (v1t Sol on the last step made background 1.2x worse; HyperFlow Sol on the last 5 forwards missed); NVIDIA-style schedule (task 1581: dense steps 2 + dense blocks 0,1,45,46) missed flicker 3 of 3. No dense-sparse-dense arm with a dense last forward on record as a clean measure. Not imagined as an idea; untested as a default.
- Whether our Sol/Flash match their authors' code: not checked here (ltx-rt-mac's job).

sources: private/h3-warm-seconds, private/hyperflow-times/TABLE.md, private/gap-table/index.html, data/stream-2p2/SECONDS-calm.md, tt-project t1771 t1777 t1971 t1994 t1995 t1997 notes, origin/ltx-rt policy.py, pipeline_minimax_h3.py, pipeline_minimax_h3_flash.py.
model card: not re-read this run; 10Eros-Max card settings in policy.py:92 comment (tau 1.13, 2 of 8 dense; we run 3 dense).
conclusion: not resolution; ErosMax steps are cheaper because the early forwards are low-res (0.67 vs 1.92 s) and the full forward is 17-25% faster than HyperFlow's for a cause not known from records. Fast checkbox fits 3 + 1 Euler (about 6.0 s) once serve takes d9b4f57fe8db.
