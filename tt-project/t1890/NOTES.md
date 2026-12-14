# Task 1890: Flash sparse route, capture + policy isolation + sink control (design by ltx-rt-mac)

Run 7369 started 04:59 PST 12-14. no_push: nothing of this goes on ltx-rt. Hand-off only to the run folder's result.json.

## Done
- check-1880-figure (05:05 PST): ltx-rt-mac's reading stands. 94.7673 % is the measured final-mask agreement on the
  106 sampled blocks of the 1880 fixture; 98.85 % is an estimate over the 512 x 512 grid assuming equal hits. The 286 of
  483,224 threshold-only differences come from bf16 against fp32 key centroids; the device pool outputs (q_bar,
  kc_local) are allocated bf16 (sol_prepass.py:528-534 at bd5ff4ccf50e), so a CPU fp32-against-bf16 read proves no
  device dtype repair. Note to ltx-rt-mac: 8ab920916ca372c3 (text in /home/smarton/fasth3/data/t1890/notes/first.txt).

## Design of the capture (part A)
- Driver `drive1890.py` = wrapper over the staged `drive1842.py` (the voice packet's base driver), seeds [42] after one
  warm clip of seed 41, Flash 6 forwards, 1344x768 243 frames, mesh (4,8), TP 4 x SP 8, bf16.
- Keys: H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2 T1882_EDGE_LAST=2
  MINIMAX_H3_DYNAMIC_LENGTH=0 MINIMAX_H3_LOWRES_STEPS=0 (schedule S; the edge-last patch is task 1882's).
- Arms: t6 = first + last (fl2va_bf16, 47 kept blocks, edge kept 45), v6 = first + last + voice (ref2va_bf16, 49 kept,
  edge kept 47). Captured: forward 3, kept block 2 (interior) and the edge block.
- Per call: Q and K after the fused norm + rotary op (one op: after-norm and after-rotary cannot be read apart), real
  rows, 56 heads, bf16 as float16 files per shard; the interior block's mask words (one uint32 0/1 word per head, Q
  block, K block: not bit-packed) read before `_sol_attention` frees them; one log line per attention call.
- Geometry: v6 rung 79872 = 9984 rows/device, 156 blocks/shard, nb_pad 160, logical 78205 (last shard 129 full blocks
  + 61 rows); t6 rung 77824 = 9728 rows/device, 152 blocks/shard, nb_pad 160, logical 77690 (149 full + 58 rows).
- Box: yyz2-d30u08 through its broker only (`send.sh` of the broker-box kit, budget 570, -t 600 --preemptable).
  Rig to copy from (read only): /mnt/raid/smarton/fasth3-d30u08/t1870 (bin/drive1842.py, in/hedgehog, job.env).
  My folder on the box: /mnt/raid/smarton/fasth3-d30u08/t1890.

## Next step
1. Write drive1890.py and arm1890.sh here, stage them on the box (ledger entry), run `arm1890.sh <arm> collect`.
2. Send t6 then v6 through the broker; FIRST note; then parts B and C on CPU (yyz2-d26u08 or blx04 via fasth3-cpu).

## Driver design (05:25 PST, settled; files drive1890.py + arm1890.sh in this folder)
- Wrapper over the staged drive1842.py (like the packet kit's drive1870.py: importlib load, `d.SEEDS=[42]`, `d.WARM=d.WARM[:1]`,
  hooks act only while `d.NOW["seed"] == 42`). Refuses env other than H3_SOL_ATTN=1, MINIMAX_H3_LOWRES_STEPS=0, MINIMAX_H3_DYNAMIC_LENGTH=0.
- Edge-last patch copied from tt-project/t1882/drive1882.py (`T1882_EDGE_LAST=2`): set_sol_request leaves the last two kept blocks dense.
- Forward counter = wrapped `MiniMaxH3Transformer3DModel.forward`; per attention call one line in calls.jsonl
  (forward, kept index, original block, path sparse/dense from a wrapped `_sol_attention`, `_sol["on"]`, `_sol["dense_step"]`).
- Q / K: class patch of `type(attn.norm_q).forward` / `type(attn.norm_k).forward` (1843's `_patch_b0` pattern), read at forward 3 on
  kept 2 and the edge block with ConcatMesh2dToTensor (sp axis -> dim 2, tp axis -> dim 1) = [1,56,rung,128]; saved as uint16 bf16 bits.
  Norm + head split + rotary is one fused op: after-norm and after-rotary cannot be read apart.
- Mask: class wrap of `SolPrepass.forward`; the mask is one uint32 word (0/1) per (head, Q block, K block), [S,56,nb_pad,S*nb_pad]
  (sp -> dim 0, tp -> dim 1); read before `_sol_attention` frees it; also `constants.tensors["const_or"]` and `["valid_blocks"]`.
- Identities in meta.json: weights, inputs sha256, tree commit, build key, sha256 of loaded libs (/proc/self/maps), box, AICLK, noise sha.
- Sending: `FASTH3_HARNESS=$PWD/tt-project/harness tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1890 <tag> 570 "<what>" -- bash /mnt/raid/smarton/fasth3-d30u08/t1890/bin/arm1890.sh <arm>` under `ttp detach --step none`.

## State 05:38 PST 12-14 (run 7369, after the 6th compaction)
- `drive1890.py` and `arm1890.sh` are written and compile (`py_compile`, `bash -n`, `ttp killscan` clean). Not yet run on the box.
- Checked against the tree at bd5ff4ccf50e: `SolPrepass.mask_reuse` defaults to 1 (the route runs on every sparse
  call); Flash with 6 forwards and `H3_SOL_DENSE_STEPS=2` runs forwards 1-2 dense, 3-6 sparse by the base rule (no
  patch like 1882's for 4 forwards needed); the request tuple is `(rung // sp, logical_n, sink_tokens)`.
- Arms: `t6` = first + last (fl2va_bf16, edge kept index 45), `v6` = first + last + voice (ref2va_bf16, edge kept 47).
  Env: `H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2 T1882_EDGE_LAST=2`,
  `T1890_FORWARD=3 T1890_INTERIOR=2 T1890_EDGE=<45|47>`.
- Dump folder on the box: `/mnt/raid/smarton/fasth3-d30u08/t1890/out/<arm>/dump/`: `f3-k002-{q,k}.u16.npy` and
  `f3-k<edge>-{q,k}.u16.npy` (bf16 bit patterns, [1,56,rung,128]), `-sum.f32.npy` (block sums over real rows),
  `-tail.u16.npy`, `f3-k002-{qbar,kc}.u16.npy` (device centroids), `f3-k002-mask.u8.npy` + `.bits.npy` (the device
  mask, [8,56,160,1280]), `f3-k002-hostvec-*.npy` / `-const-*.npy`, `layout-*.npy`, `calls.jsonl` (one row per
  attention call), `meta.json` (identities, hashes, errors), then `DONE` or `INCOMPLETE`.
- Order o932 (05:33 PST update) is for task 1891 (hang of 33060df8d39f): it touches no cell here; nothing changed for it.

## Exact next step
1. Stage `/mnt/raid/smarton/fasth3-d30u08/t1890/` (bin/drive1890.py, bin/arm1890.sh by `ttp copy -- rsync`; on the
   box copy `t1870/bin/drive1842.py` and `t1870/in/hedgehog`; write `DEV.sha256`, `job.env`); ledger entry.
2. `ssh yyz2-d30u08 bash /mnt/raid/smarton/fasth3-d30u08/t1890/bin/arm1890.sh t6 collect` (import check, no device).
3. `FASTH3_HARNESS=$PWD/tt-project/harness tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1890 t6a 570
   "<what>" -- bash /mnt/raid/smarton/fasth3-d30u08/t1890/bin/arm1890.sh t6` under `ttp detach --step none`; read
   `out/t6/dump/meta.json`; then v6; FIRST note; parts B and C on CPU.

## State 05:43 PST 12-14 (run 7369, after the 7th compaction)

- Rig staged on yyz2-d30u08: `/mnt/raid/smarton/fasth3-d30u08/t1890/` (bin/drive1890.py sha256 c616888b0d6d…,
  bin/arm1890.sh a821e5deb0c1…, bin/drive1842.py 873c0df36ae7…, in/hedgehog, job.env, DEV.sha256). Ledger entry
  #10392 (undo: rm -rf of that folder; expires 2026-12-21). After an edit of a staged file: copy again with
  `ttp copy -- rsync`, then on the box `cd $Q && find bin in job.env -type f | sort | xargs sha256sum > DEV.sha256`.
- Import check passed (`arm1890.sh t6 collect`: 1 test collected, rc 0).
- t6 capture sent 05:39 PST: broker job 183, tag `t6a`, detached wrapper `cap1890-t6a`
  (log and rc under tt-project/state/runs/7369/). At 05:40 PST queued behind job 182 (task 1886).
- Layout rows from the packet index (`/home/smarton/fasth3/data/flash-fl-voice-packet/index/tokens-layout.json`):
  v6 tag runs [0,11) text, [11,1021) picture 1 placeholders, [1021,1027) text, [1027,2037) picture 2, [2037,2293) prompt,
  [2293,2803) sound (reference voice), [2803,4819) picture-condition rows, [4819,5629) sound (target), [5629,78205) video.
  t6: [0,6) [6,1016) [1016,1022) [1022,2032) [2032,2288) text prefix, [2288,4304) picture-condition rows,
  [4304,5114) target sound, [5114,77690) video.
  So the text_audio sink of v6 = rows [0,2293) + [2293,2803) + [4819,5629) = 3613 rows.

## CPU script design (iso1890.py, not written yet)

Inputs per arm (compact files only, fetched with `ttp copy -- rsync` to /home/smarton/fasth3/data/t1890/<arm>/):
f3-k002-{q,k}-sum.f32.npy, f3-k002-qbar.u16.npy, f3-k002-kc.u16.npy, f3-k002-mask.bits.npy, layout-*.npy, meta.json,
calls.jsonl. Reuse tt-project/t1880/route_cmp1880.py as a module (set its NB / L2S globals per case).
1. Device mask [8,56,160,1280] to real block indices r = s*nb + b; everything at b >= nb or at pad K blocks is zero;
   pad centroids are exactly 0.
2. Device-mask check: our route on CPU (torch_reference formulas of test_sol_prepass_minimax_h3.py:48-74) from the
   device centroids and from the block sums; mismatches split into threshold pairs (arithmetic; margin) and policy
   pairs (band, sink, force, full_row, q_row: must be zero or listed).
3. Isolation with hits fixed: base = ours; switch singly to NVIDIA's sink set, tail (ragged last block a normal key
   block), forced first key block (none); D_sink, D_tail, D_force, the pair and triple intersections, the union.
4. Apart: centroid rounding (fp32 against bf16 key centroids), arithmetic.
5. The same on the saved 1880 fixture.
6. Part C on CPU: text_audio sink blocks (blocks holding a row of text_indices or of a sound span) against the prefix
   sink with hits fixed; acceptance checks.

## Exact next step

1. Read job 183: `tail tt-project/state/runs/7369/cap1890-t6a.log`, on the box `out/t6/dump/meta.json`
   (DONE / INCOMPLETE, errors, targets_ok, kept_blocks, calls by forward, mask ones). Failed: quote the last 20 log lines
   and the first error line, fix, stage again, send as t6b.
2. Send v6 (tag v6a, wrapper cap1890-v6a), `ttp note "FIRST flash route capture: ..."`.
3. Write and run iso1890.py, `ttp note "ROWS flash route capture: ..."`, reply to ltx-rt-mac with
   `ttp note --reply 6efd183ceb90cfcc`.
4. Part C device patch only if small (read SolRouteConstants.set, the factorized constants and the cache identity in
   sol_prepass.py at bd5ff4ccf50e first); else send ltx-rt-mac the exact change.
5. Hand off by 06:29 PST or at the 8th compaction. Order o932 (task 1891's) changed nothing here.

## State at 05:51 PST 12-14 (8th compaction: hand-off after this)

- **Job 183 (t6, first + last) is done and good**: `out/t6/dump/DONE`, meta.json `complete True, missing [], errors []`,
  37 files (4.77 GB; 33 compact files = 220 MB). 282 attention calls logged (6 forwards x 47 blocks); sparse calls by
  forward: 0, 0, 43, 43, 43, 43; dense blocks on sparse forwards: kept 0, 1, 45, 46 (= original 0, 1, 48, 49).
  calls.jsonl at forward 3: kept 2 `ops [sol_attention, sparse_ring_sdpa], sparse true, request_held true`; kept 45
  (original 48) `ops [ring_joint_scaled_dot_product_attention], sparse false, request_held false`. Sol request
  (9728, 77690, 5114), tau 1.25. Box AICLK 1350 on 32 chips at start and end, load1 4.3. wall 119.6 s, job 140 s.
  `unknown_attn_calls 2`: two attention calls not tied to a block of the six forwards; still to look at (meta.json).
  Model files in `identity.model` carry bytes; sha256 is None for the big weight files: take them from the packet's
  `index/weights-sha256.txt`.
  meta.json keys: arm, box, calls, clip_done, clip_row, complete, denoise, dense_blocks_by_forward, edge_kept, errors,
  files (name -> shape, dtype, bytes, sha256), forward, identity (build_home, build_key, inputs, libraries_loaded,
  model, noise, source_commit, sources), interior_kept, missing, mode, ops_wrapped, other_denoise, requests, schedule,
  seed, sparse_calls_by_forward, switches, task, unknown_attn_calls, wall_s.
  Constants are uint8 `[8, 4, 160, 1280]` (base, const_or, q_full, valid_blocks: one copy per TP column).
- **Job 184 (v6, first + last + voice) sent** 05:48 PST: tag `v6a`, wrapper `cap1890-v6a`
  (`tt-project/state/runs/7369/cap1890-v6a.{log,rc}`). Read it like job 183 (`out/v6/dump/meta.json`; edge kept 47).
- **Copy of the compact t6 files to blx04 started** 05:49 PST, detached as `fetch1890-t6`
  (`ttp copy -- rsync -a --partial --max-size=60m yyz2-d30u08:.../t1890/out/t6/dump/ /home/smarton/fasth3/data/t1890/t6/`),
  rc file `tt-project/state/runs/7369/fetch1890-t6.rc`; ledger #10399 (blx04, expires 2026-12-21). After it: check each
  file's sha256 against `meta.json` `files`. Do the same for v6 into `/home/smarton/fasth3/data/t1890/v6/`.
- **Notes sent**: to ltx-rt-mac 9d95baf870a6a358 (05:50 PST; first capture's identities + the yes/no question of the
  05:45 PST coordinator update: one preset-per-forward job, run only on its yes; text in
  `/home/smarton/fasth3/data/t1890/notes/second.txt`). Chat note `FIRST flash route capture:` sent 05:50 PST.
  Its answer comes through a coordinator update. Yes: one more arm through the broker (both arms in one job, at most
  600 s), read like task 1792's per-forward table, note `ROWS flash preset per forward:`, cell `preset-per-forward`.
  No: say so in the hand-off.
- **Part C device patch, reading so far (small)**: at bd5ff4ccf50e the sink reaches the device pre-pass only as the
  integer `sink_tokens`: (1) `route_factors` (`models/tt_dit/layers/sol_prepass.py:225-252`):
  `in_prefix = real & (shard*geo.rows + local*geo.block < sink_tokens)` gives `sink_cols` and `prefix_rows`;
  (2) `build_constants` (:108-180; host constants: prefix-query band rows near :145-157 and `sink_row`);
  (3) the cache identity `request = (geo.logical_n, sink_tokens)` in `SolRouteConstants.set` (:304-349);
  (4) the pipeline's request tuple `sol = (rung // sp_factor, logical_n, sink_tokens if schedule.sinks else 0)`
  (`pipeline_minimax_h3.py:4543`). No other file reads it (grep of transformer_minimax_h3.py and policy.py: none).
  Rig patch: wrap `route_factors` and `build_constants` so the predicate is "block holds a row of text_indices or of a
  sound span" (v6: 57 blocks instead of 88), and add the sink set's hash to `_request`. Still to check: whether the
  sparse kernel or the pooled side takes the prefix length from somewhere else (sol_route_*.cpp read only the constants).
- Dump formats: see the header of `drive1890.py` (`_grab_qk`, `_grab_means`, `_grab_mask`): `*-sum.f32.npy`
  [56, rung/64, 128] sums over real rows per 64-row block; `qbar.u16` [8,56,160,128]; `kc.u16` [56,1280,128];
  `mask.bits.npy` = packbits of [8,56,160,1280]; device column g = s*160 + b, real block r = s*nb + b (nb 152 on t6,
  156 on v6).

Exact next step (next run): 1 read job 184 and its dump like job 183; fetch its compact files. 2 write
`tt-project/t1890/iso1890.py` (design above) and run it with `tt-project/harness/bin/fasth3-cpu
/home/smarton/fasth3/tt-metal/python_env/bin/python -I` on t6, v6 and the 1880 fixture: isolation table,
device-mask check, sink control on CPU. 3 `ROWS flash route capture:` note and the reply to ltx-rt-mac (6efd183ceb90cfcc).
4 Part C device patch if still small: one interior capture on v6 with the text_audio sink. 5 hand off.
