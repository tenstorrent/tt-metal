# t1896 notes (voice-row substitution control, Flash first + last + voice, hedgehog seed 42)

Design: ltx-rt-mac note 14e2619b8e43ece6 (reply route `ttp note --reply 14e2619b8e43ece6`). No verdict of ours.

## Done (run 7404, 12-14)
- 07:48 PST step 1: TIME note, plan note to ltx-rt-mac (note id d86231bc34c0447b, text in note-time.txt).
- 07:45 PST step 2: CPU prep, `prep1896.py` -> `/home/smarton/fasth3/data/t1896/prep/` (R.npy, R2.npy, Q.npy, D.npy,
  D32.npy, prep.json). `FIRST voice control:` note posted.
  - D-Q 0.001649 relative RMS (over rms(R)); before the bf16 cast the port rows equal Q bit for bit: statistics,
    order and config match, D-Q is the cast alone.
  - Q-R 0.02823 (groups 0.0213 / 0.0260 / 0.0319 / 0.0320, cos 0.999608): the encoder.
  - D-R 0.028277; R2-R bit-equal (two author preparations agree); bf16(R)-R 0.001656; left == right half.
  - sha256 prefixes: R ccea2c1ec8a914f8, Q (= D32) cf84d917edd11778, D af4b187b8f75760b, bf16(R) 029c3192d9b7abad.
- 07:47 PST step 3: RULE at `/home/smarton/fasth3/data/t1896/RULE` (read-only, sha256 prefix 14288945489adc8b).
  Never rewrite it.

## Rig facts read from tree 0ef5cfaa8ead (worktree t1886, read only)
- `_denoise` (pipeline_minimax_h3.py 5032-): each call uploads condition rows (`_tt_cond_video`, `_tt_cond_audio`,
  bf16) and runs `transformer.prepare_static_sources` (refiner + proj_in + audio_proj_in -> `_pending_prefix`
  segments (segment, first row)); the first `forward` writes them into `_source_table` in `prologue`. So a second
  `_denoise` call refreshes the cached projections. `keep_prompt=True` keeps the prompt tensor for repeat calls.
- After forward, 5504-5508: `ttnn.multiply_(video_velocity, coef)`, `ttnn.add_(self._tt_video.value, ...)`: the
  step write. Stop before it: read the velocities in a `transformer.forward` hook, then raise a private exception.
- Time levels: `_timestep_rows` hook; attention padding validity: `_tt_logical_n` (logical length) + `pad_to`.
- Source table rows: [text | cond video | cond audio | target audio | target video] in table order
  (`_static_prefix_rows` = prompt_cap + cond video cap + cond audio rows).

## Rig design (07:53 PST, nothing written or sent yet; 0 of 6 forwards used)
- `drive1896.py`: load `tt-project/t1842/drive1842.py` as module `d` the way `tt-project/t1870/drive1870.py` does
  (`T1870_BASE` pattern), `d.SEEDS = [42]`, `d.WARM = []` (no warm clip: forward budget). Env: `T1809_MODE=ref`,
  `T1809_CELL=voice`, `T1809_FORWARDS=6`, `MINIMAX_H3_AUDIO_T_SHARD=0`, `MINIMAX_H3_LOWRES_STEPS=0`,
  `H3_SOL_ATTN=0`, `MINIMAX_H3_DYNAMIC_LENGTH=0`; record them per job.
- Hook `MiniMaxH3FlashPipeline._denoise` (bind args with `inspect.signature`): on the request's call run the arms
  in order, each the original `_denoise` with `audio_rows` cloned and rows [:510] set (D unchanged, sham = D's own
  rows written again, R = R.npy, Z = zeros; R0 / Z0 also zero `video_rows[:2016]`); arms from env `T1896_ARMS`.
- Hook `MiniMaxH3Transformer3DModel.forward`: read kwargs back from the device (targets, assembly / adaln /
  timestep / out indices, rope cos / sin, timestep + endpoint tensors, logical_n, pad_to, traced), read
  `transformer._pending_prefix` segments (refined text, picture projection, voice projection) before the call,
  call the original, `ttnn.synchronize_device`, read both velocities, then raise a private exception (not a
  RuntimeError) so no scheduler write happens. After the last arm raise `d.Stop` (no decode).
- `_denoise` facts (tree 0ef5cfaa8ead): 5231 `prompt_device = ttnn.reshape(prompt_embeds, ...)` then 5282
  `if not (first_stage or keep_prompt): ttnn.deallocate(prompt_device)` -> pass `keep_prompt=True` in every arm.
  5185 `warm = (state.warm if rows_pins else state.warm_table) and cond_bound`; 5543-5545 set `state.warm` after
  a full loop only -> check that an arm stopped at forward 0 leaves `traced` False in all arms; record it.
- Read 07:58 PST: an exception at forward 0 skips `state.warm = True` and the read-back into the host rows (both
  after the `finally`), so every arm runs untraced on the same path; still clone the host rows per arm.
  `_pending_prefix` = [(refined text, 0), (picture projection, prompt_cap), (voice projection, prompt_cap +
  cond video cap)], consumed by `prologue` at the first forward -> read them in the forward hook before the call.
- Box facts (yyz2-d30u08, host bh-glx-803-d30u08): tree `/mnt/raid/smarton/fasth3-d30u08/tree-0ef5cfaa8ead`
  (COMMIT 0ef5cfaa8ead29bf1e51078c78cf12f53c338ca8) + `build-a29b7b89691c`; inputs `t1870/in/hedgehog/` (first.png,
  last.png, prompt.txt, voice.wav e5c8efda351bf96d = R's source) -> `T1809_IN`, read only; flash weights
  `/mnt/raid/smarton/fasth3-t1793/flash`; job.env = `TT_METAL_HOME=/mnt/raid/smarton/fasth3-d30u08/build-a29b7b89691c`.
- Timing read from task 1870's arm v6 log (same case): load 37.5 s, reference encode 4.9 s, first untraced forward
  4.2 s -> D, sham, R, Z fit ONE job (budget 570 s).
- Arm script pattern: `tt-project/t1870/arm1870.sh` (env -i, hostname check, DEV.sha256, collect mode, mask check,
  32 chips, heartbeat, exit 0 on DONE / 7 stopped / 6 failed). Kit: `tt-project/harness/templates/broker-box/send.sh
  run yyz2-d30u08 1896 <tag> 570 "<what>" -- bash <Q>/bin/arm1896.sh <tag>`; probe: `send.sh probe yyz2-d30u08 1896 <tag>`.

## Rig design, settled 08:05 PST (6th compaction; no rig file written yet, 0 of 6 forwards used)
- `drive1896.py` env: `T1870_BASE` (staged drive1842.py), `T1896_OUT` (dump dir), `T1896_ARMS` (job a1 `D,sham,R,Z`;
  conditional job a2 `R0,Z0`), `T1896_ROWS` (folder with R.npy, D.npy, D32.npy), `T1896_LEDGER` (forwards.log; the
  job refuses unless used + arms <= 6). Refuse on a wrong env (LOWRES_STEPS=0, H3_SOL_ATTN=0, AUDIO_T_SHARD=0,
  DYNAMIC_LENGTH=0, T1809_MODE=ref, T1809_CELL=voice, T1809_FORWARDS=6) or when `OUT/DONE` / `OUT/started` exists.
- Private stop `_Halt(BaseException)` raised from the forward hook after the velocity read; `_denoise` wrapper
  catches it per arm; after the last arm it raises `d.Stop` (base's `except Stop` writes `stopped`, no decode).
- `_denoise` wrapper: refuse when `self._warming`; per arm clone host rows, write rows [:510] through one
  substitution function (D: untouched; sham: D's own rows; R: R.npy; Z: zeros; R0/Z0 also `video[:2016] = 0`),
  `keep_prompt=True`.
- Forward hook: one forward per arm, hard cap; before the call read `_pending_prefix` segments per device tensor
  (sha256), `pipe._tt_cond_audio.value` (consumed voice rows), `pipe._tt_cond_video.value`, the target rows and every
  other kwarg (shape, dtype, sha256; `logical_n` value, `pad_to`, `traced`); after the call synchronize, read
  `out[0]` (72576 x 96) and `out[1]` (810 x 32) to npy. No host fallback: a failed read is an error in the record.
- `_timestep_rows` hook records host t and r per slot. `meta.json` + `DONE` last.
- `rows1896.py` (numpy only, run on the box CPU with `-I`): cross-arm checks and the RULE rows -> `rows.json`.
- Base driver facts: `d._run(mesh_device)` loads the pipeline, `for seed in WARM + todo`, `pipeline(prompt,
  references=refs, **kw)`; `except Stop` -> writes `stopped`, returns; `except Exception` -> `_fail`.

## Next step (exact)
1. Write `drive1896.py` on `tt-project/t1842/drive1842.py` + hooks of `tt-project/t1870/drive1870.py`: no warm
   clips; hook `_denoise`, per arm (D, sham, R, Z) call the original with cloned host rows, `keep_prompt=True`,
   stop after forward 0. Dump per arm under the rig sink.
2. Arm + send scripts from kit `tt-project/harness/templates/broker-box/` (send.sh, job.sh); pattern
   `tt-project/t1870/arm1870.sh`. Rig folder `/mnt/raid/smarton/fasth3-d30u08/t1896` (ledger entry needed).
3. `device-lint.sh yyz2-d30u08 1896 <command>`, read `tt-device-mcp status` (tasks 1891 / 1893 go first), send one
   job `-t 600 --preemptable`. Then rows by RULE, conditional pair, note to ltx-rt-mac, ROWS note, result.json.

## 08:16 PST (7th compaction): facts from the tree read, status
- Flash sets `condition_video_short_rows = 8192`: our 2016 endpoint rows sit in `_tt_cond_video_short` (not
  `_tt_cond_video`); the rig reads both and records which holds a value.
- Pipeline: `self.mesh_device`; `self.arena_caps` fields `prompt / condition_video_rows / condition_audio_rows /
  video_rows / audio_rows`. Flash inherits `_denoise` (hooks `_before_denoise`, `_before_step`, `_timestep_rows`,
  `_step_endpoints`). No `endpoint_timestep` forward kwarg: time levels come from the `_timestep_rows` hook only.
- No randomness inside `_denoise` before forward 0; scheduler only read. `MINIMAX_H3_STEP_CACHE` must be unset
  (else `step_cache.start` bypasses `forward`). Never bind the `_Halt` exception (it would pin the forward's outputs).
- `state.warm` stays False after a halted call: all arms run untraced on the same path and padding rung.
- `drive1896.py` written 08:14 PST (has a no-device self test: `T1896_SELFTEST=1 python drive1896.py`). Not yet
  written: `arm1896.sh`, `rows1896.py`, `stage1896.sh`. Nothing staged, no job sent, 0 of 6 forwards used.

## 08:22 PST (8th compaction): status, hand-off due
- `drive1896.py` edits after a0eff55d6e68: the source-table read after the forward uses the voice segment's own
  first row (`live["voice_row"]`, from `_pending_prefix`); a prefix segment over 4,000,000 elements is read on the
  first + last device only (the voice projection on all).
- The driver has not been executed yet (no self test, no collect). Still to write: `arm1896.sh` (pattern
  `tt-project/t1870/arm1870.sh`, tree-0ef5cfaa8ead, `MINIMAX_H3_AUDIO_T_SHARD=0`, arms as argument, modes
  `selftest` / `collect`, test id `-k test_t1896`), `rows1896.py` (numpy only, checks + RULE rows -> rows.json),
  `stage1896.sh` (pattern `tt-project/t1870/devstage1870.sh`). Nothing staged, no job sent, 0 of 6 forwards used.
- Next: write + self test them, stage to `/mnt/raid/smarton/fasth3-d30u08/t1896/` (ledger entry), `selftest` and
  `collect` on the box, read `tt-device-mcp status` (tasks 1891 / 1893 first), send a1 with
  `send.sh run yyz2-d30u08 1896 a1 570 "voice-row control D/sham/R/Z" -- bash <Q>/bin/arm1896.sh a1 D,sham,R,Z`.

## 08:50 PST (10th compaction): hand-off of run 7404. 0 of 6 forwards used, no device job sent.
- Written, committed (60efb7578af4, 39ce0b9c3cbe): `drive1896.py`, `arm1896.sh`, `stage1896.sh`, `rows1896.py`.
  No-device self test of driver + rows script passed (scratch `/home/smarton/fasth3/data/t1896/selftest/`: o1
  D,sham,R,Z ledger 4; o2 R0,Z0 ledger 6; o3 a 7th forward refused). Not exercised: pytest collection, device path.
- 08:48 PST: kit STAGED on yyz2-d30u08 at `/mnt/raid/smarton/fasth3-d30u08/t1896/` (9 files, DEV.sha256
  1ec9b2fda1c09e42); machine ledger entry #10491 (expires 12-21, undo: remove that folder). `selftest` / `collect`
  on the box not run yet. Re-stage after any change of the rig files (stage1896.sh rewrites DEV.sha256).
- Order 5947 (task 1895) changes nothing here. Coordinator update 08:40 PST: ltx-rt-mac's note 97119b03d94b1a0a
  (reply route `ttp note --reply 97119b03d94b1a0a`); read its design file before any send; RULE may take its
  lines only while no device result exists (keep the first file beside it with its hash, say why it changed).
- Design file (read only, execute nothing):
  `/home/smarton/work/ltx-rt-mac/t487/run2529/voice-control-transfer/retained/2514/voice-conditioning-next-control.md`
  (sha256 0ad8e13a..., verified), manifest `voice-conditioning-manifest.json` (db22d724..., a 53-file hash list
  only), `source-fixture-bindings.json` (prompt_as_sent f5588a0c... = file minus last newline; file hash
  98462429... = our rig's prompt.txt prefix; local twin `tt-project/t1870/prompt-served.txt`).
- Gaps of RULE + rig against the design (design line numbers, read by a subagent 08:47 PST; check each line
  yourself before changing the rig):
  1. L39 'If sham is unexpectedly large, the injection/cache/replay is invalid' (no number): RULE only reports
     D-sham. Add an 'invalid replay' label; ask ltx-rt-mac for the number in the rows note, do not invent one.
  2. L39 denominator 'max(RMS(D velocity),1e-12)'; L36 'A zero reference RMS uses absolute error', 'max absolute
     error, finite counts': add the clamp, max abs and finite counts to rows1896.py.
  3. L38 'All unchanged input tensors must have identical bytes': judge the target rows in (video, audio) and
     every other unchanged input across arms (now reported only; big tensors hashed on first + last device).
  4. L29 'only target rows receive scheduler writes', L30 'plus the updated target state', L38 'write-mask': the
     rig halts before the step write, so none is captured. Either capture the write on a copy or say in the note
     that the single-forward rig makes no scheduler write at all (state read back unchanged after the halt).
  5. L29 padding '[78205,79872)', 'zero participation of padded keys', '810 target audio rows': assert 78205 /
     79872 / 810 and the offsets; the rig compares only logical_n and pad_to between arms.
  6. L38 'atol=1e-6 and rtol=1e-6' for the fp32 normalization (prep: R2-R and D32-Q bit-equal: record it).
  7. L50 'records actual loaded identities', L26 'checkpoint/config/cache identity': add weights / config hashes,
     TT_DIT_CACHE_DIR lineage, interpreter, command; L11 names native tree 759b1ee379de and an encoder hash.
  8. L28 'Save the actual mean [2,32,255], statistics [32], and R': prep saves R, hashes mean + statistics only.
  9. L30 'Reset to the same input state before every arm, including cache state', 'all relevant cached projected
     values refreshed': record the cache state per arm and judge the projections (now saved, not judged).
  10. L41 'R->Z is weak' (no number): RULE narrows the trigger to audio 'not detected'; the 2x line matches.
      'Keep their slots/time/positions and picture-conditioned prompt embeddings fixed': judge a2 against a1.
- Next (exact): (a) amend RULE (keep `RULE.v1`, sha256 14288945489adc8b...) and rows1896.py / drive1896.py for
  gaps 1-10, rerun the local self test (`fasth3-cpu`, build `/home/smarton/fasth3/data/builds/7521c0d87053`);
  (b) `bash tt-project/t1896/stage1896.sh`; on the box `bash <Q>/bin/arm1896.sh x selftest` and `... x collect`;
  check prompt.txt full sha256 98462429d45915d22ff151638a16e7f0e956843c90551044d92eef606064bb6b; (c) read
  `ssh yyz2-d30u08 "tt-device-mcp status"` (tasks 1891 / 1893 first), then `ttp detach --step none t1896-a1
  --idle-ok "waits on the yyz2-d30u08 broker" -- tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08
  1896 a1 570 "voice-row control D/sham/R/Z" -- bash /mnt/raid/smarton/fasth3-d30u08/t1896/bin/arm1896.sh a1
  D,sham,R,Z`; probe `send.sh probe yyz2-d30u08 1896 a1`; (d) rows1896.py on the box CPU, conditional job a2
  `R0,Z0` only if R-Z is not detected in audio; (e) rows to ltx-rt-mac (`ttp note --reply 97119b03d94b1a0a`),
  `ROWS voice control:` note, result.json.

## 09:05 PST (task 1903, run 7425): gaps verified, edit plan, box reads
- All ten gaps above checked against the design file lines (sha256 0ad8e13ae154...): they hold. One more from L28:
  per-channel values and earlier / last-15 / last-row buckets plus rows 30 and 74 in the prep rows (CPU only).
- Box reads 08:57 PST: prompt.txt sha256 matches 98462429...; `<Q>/forwards.log` empty, no `out/`; broker: job 251
  (t1891 g7) running, 252 (t1900 e1) and 253 (t1901 a1) queued. Weights `F=/mnt/raid/smarton/fasth3-t1793/flash`
  (`SHA256SUMS.ref2va_bf16`, `ref2va_bf16/` 26 G 8 files); caches `<T>/cache/jit`, `<T>/cache/dit/minimax-h3`.
- Tree fact (0ef5cfaa8ead transformer `prologue`): the sequence is `ttnn.embedding(assembly_indices, source_table)`;
  source table = static prefix rows (text, picture projection, voice projection at their `first_row`) + projected
  `audio_1BAC` rows from `_static_prefix_rows` + projected `video_1BVC` rows. So the design's sequence offsets are
  derived from the saved `idx-assembly_indices.npy` plus those row ranges, never hard-coded.
- Record keys the driver adds (rows1896.py judges them): `rec["layout"]` {logical_n, pad_to, voice_rows,
  endpoint_rows, target_audio_rows, target_video_rows, static_prefix_rows, voice_first_row, sequence (runs of
  [start, stop) per kind, from assembly_indices), how}; `rec["halted before any scheduler write"]`;
  `rec["scheduler step calls during the arm"]` (0 wanted); meta `selftest`, `identities` (interpreter, command, cwd,
  tree, build, weights folder listing + SHA256SUMS hash, model config hashes, cache dirs).
- rows1896.py changes: den max(rms(D),1e-12) + reference RMS, abs RMS, max abs, finite counts; 'invalid replay'
  label with no number of ours (asked); judged checks f (unchanged inputs byte-identical across arms), g (layout
  78205 / 79872 / 810 / 510 / 2016 and offsets; not applied to a self-test dump), h (projections: sham == D, R and Z
  differ, source table after == projection before); a2 judged against a1; identities block.
- RULE: first file kept as `RULE.v1` (14288945...), amended RULE written before any device result.
- Order from here: RULE.v1 + RULE; driver edits; rows edits; prep edits + rerun; self test; commit; stage; send a1.

## 09:08 PST (task 1903, run 7425): RULE amended, driver records the layout

- RULE amended before any device job (0 of 6 forwards): `/home/smarton/fasth3/data/t1896/RULE` sha256
  445e92f2105da9181a749bb7f30137bcfc1fb92e04e5874acdc83114ebd9d881 (6804 bytes); the first writing is kept as
  `/home/smarton/fasth3/data/t1896/RULE.v1`, sha256 14288945489adc8b5985c8a3871f94e6bc2d30508fce73f14c1d9dd100af7536.
- drive1896.py: `rec["layout"]` per arm (rows per kind and the sequence ranges, read from `assembly_indices`, the
  prefix segments' first rows, `_static_prefix_rows`, the stream capacities and `logical_n`); a real arm whose layout
  is not 78205 / 79872 / 810 and the design's ranges gets `layout:` error lines (check e fails, the forward still runs).
- Still to do in step (a): driver: scheduler-write count + `halted before any scheduler write`, `meta["selftest"]`,
  identities block; rows1896.py changes 1-7 (see the 09:05 section); prep1896.py (mean, statistics, buckets) and
  its rerun; stage1896.sh (RULE.v1, count 10); local self test o1/o2/o3 again; then (b) stage, (c) job a1.

## 09:13 PST (task 1903, run 7425, after the 5th compaction)

Done since 09:08 PST:
- drive1896.py (commit 9563a5df95b1): per arm a count of scheduler step calls (`step`, `step_coefficient`, before and
  after the forward; after the forward 0 is wanted) and the flag "halted before any scheduler write"; meta
  `identities` (interpreter, module files, versions, tree COMMIT, flash weights folder with names / bytes / mtime and
  its sums file, model config hashes, cache folder names); meta `selftest`; the inputs record hashes every file in the
  rows folder (RULE.v1 too).
- selftest1896.sh (new): local no-device self test, `timeout 280 tt-project/harness/bin/fasth3-cpu bash
  tt-project/t1896/selftest1896.sh`; 09:10 PST: `SELFTEST1896 PASS` (o1 D,sham,R,Z; o2 R0,Z0; o3 refused, ledger 6).
- stage1896.sh: RULE.v1 goes in the kit's `in/` (10 files).

Order from here (the device job first, it needs only the driver, the arm script and the kit):
1. `bash tt-project/t1896/stage1896.sh`; on the box `arm1896.sh x selftest`, `arm1896.sh x collect`.
2. `ssh yyz2-d30u08 "tt-device-mcp status"`; no job of 1891 / 1893 running or waiting -> send a1 (command in the spec).
3. While a1 waits: rows1896.py changes (den max(rms D, 1e-12); reference RMS, absolute RMS, max abs, finite counts;
   D-sham reported, not judged; checks f, g, h; a2 against a1; identities and the not-tested lines). The reader runs
   after the job: its copy in the kit can be re-staged between jobs, or it runs here on the fetched meta and dumps.
4. prep1896.py additions (means, statistics, channel and row buckets, allclose line): lowest priority, no device.

## 09:40 PST (task 1903, run 7425): job a1 ran, rows read, check h open

- Stagings: 09:14 PST `STAGED 1cee2bcbd5c66c7a` (the kit job a1 ran with); 09:35 PST `STAGED 9909578610551975`
  (only rows1896.py differs: the reader with checks f, g, h). RULE amended 445e92f2105da918..., RULE.v1 14288945489adc8b...,
  both in the kit's `in/`.
- Job a1 = broker job 259 on yyz2-d30u08: queued 09:15, started 09:24 PST, rc 0, 80 s; arms D, sham, R, Z each halted
  after forward 0, errors 0; ledger 4 of 6; send log `tt-project/state/runs/7425/t1896-a1.log`; box-hours row added.
  Dump: `$Q/out/a1/dump` (36 files, 146M), reader output `$Q/out/a1/rows.out`.
- Reader (box CPU): checks a-g pass; check h FAILS: the driver's flag "source table voice rows equal the voice
  projection read before the forward" is False in all four arms.
- Rows (relative RMS over rms(D); floor 1e-6): audio velocity D-sham 0 (bit-equal), D-R 0.1405, R-Z 0.5378, D-Z 0.5488;
  video velocity D-sham 0 (bit-equal), D-R 0.03906, R-Z 0.1237, D-Z 0.1215. R-Z audio is detected: job a2 (R0, Z0) is
  not called for.
- Check h evidence so far: projection sha D bbd153bc66c4 / R ca9c553c46a2 / Z 0e211772dda1; table rows at 211072 after
  the forward D e126ae39d446 (sham the same) / R 39aed848b68a / Z d23773d9ff59. The projection files are bf16-exact, so
  a bf16 cast does not explain it. The table rows differ per arm (refreshed), but are not the projection's bytes.
  Next: read transformer_minimax_h3.py L540-670 in tree 0ef5cfaa8ead (how `_pending_prefix` goes into `_source_table`,
  what the forward writes at those rows afterwards).
- prep2 (`/home/smarton/fasth3/data/t1896/prep2`): hashes equal to prep/; saved r_mean, a_mean, latents_mean / std;
  Q-R per channel min 0.008679, median 0.026603, max 0.046970; rows 0-239 rms diff 0.015428, last 15 rows 0.001978,
  row 30 0.143752, row 74 0.067997.
- Left: settle check h (or report it failed), rows note to ltx-rt-mac (`ttp note --reply 97119b03d94b1a0a`), the
  `ROWS voice control:` note, result.json with `no_push`.

## 09:45 PST (task 1903, run 7425): check h diagnosed as a rig read, job a3 (D,R) launched to re-read it

- Job a1's check h flag was False in all four arms. Cause, from code and a1's meta.json: the driver compared the
  source table's 510 voice rows read from the mesh's FIRST device (`local_device_to_torch` stops at the first local
  coordinate) with the voice projection read from the LAST device (`parts[-1]`). The projection segment
  `[1,1,2432,1344]` is split by channel over the mesh (32 device tensors, 4 distinct digests x 8 devices), so the two
  sides were different shards. A bf16 cast does not explain it (the projection files are bf16-exact).
  a1's other h facts hold: table hash sham = D, R and Z differ from D. a1's rows.out keeps "7 of 8".
- Fix (commit ea8972563fe4): drive1896.py hashes the projection and the table rows per device and compares the two
  lists; the first-device table key keeps a1's meaning. New `h1896.py <a1 dump> <a3 dump>` links a3 to a1 (velocity
  bytes, last-device projection, first-device table hash equal to a1's; table = projection on every device).
  Local self test PASS after the change. Kit re-staged 09:41 PST: `STAGED 5271c65286085421` (11 files); on-box
  collect rc 0 and selftest rc 0.
- Job a3 = arms D,R (ledger 4 -> 6 of 6; a2 = R0,Z0 is not called for: R-Z audio 0.5378 against floor 1e-6).
  Sender `tt-project/t1896/send-a3.sh` (commit 4fea0a11f82a) waits until no job of tasks 1891 / 1893 runs or waits on
  the broker (at most 15 min, then rc 75, nothing sent), then `send.sh run yyz2-d30u08 1896 a3 570 ...`.
  Launched 09:43 PST: `ttp detach --step none t1896-a3 --idle-ok ...`; log and rc:
  `tt-project/state/runs/7425/t1896-a3.{log,rc}`. At 09:45 PST it waited behind broker job 264 of task 1891.
  retry_when: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7425/t1896-a3.rc`
- Library hashes on the box (`$T/build-a29b7b89691c/build_Release/lib`, sha256 first 16): libtt_metal.so
  bbe81fce56340928, _ttnncpp.so cfa142c53decac7a, _ttnn.so 89cf6c9936df549a, libtt_stl.so 0e814f95dff1b5c6.
- Next, in this order: (1) when the rc file exists: rc and broker job id from the log; rc 0:
  `bin/fasth3-box-hours add yyz2-d30u08 1896 <seconds> "a3 check h re-read D,R"`; (2) on the box:
  `cd $Q/cwd && nice -n 19 timeout 150 $T/venv/bin/python -I -B $Q/bin/h1896.py $Q/out/a1/dump $Q/out/a3/dump`;
  (3) rows note to ltx-rt-mac (`ttp note --reply 97119b03d94b1a0a`, under 4,000 characters): a1 = broker job 259 rc 0
  80 s kit 1cee2bcbd5c66c7a, pair rows per stream beside the floor, checks a-g pass, check h as it stands (a1 flag False
  by the read, a3's per-device result), a2 not called for, both RULE hashes, paths, the two questions (number for an
  'unexpectedly large' sham; number for a 'weak' R->Z); (4) `ttp note "ROWS voice control: ..."`; (5) result.json with
  the rows in `message`, `no_push`, what task 1870's constructed CPU reference would still add (design L40).

## 09:49 PST (task 1903, run 7425): job a3 read, rows note sent, task complete

- Job a3 (arms D,R): broker job 265 on yyz2-d30u08, sent 09:46:01 PST, rc 0, 60 s, kit 5271c65286085421; ledger 6 of 6;
  DONE "D R"; 24 dump files in `$Q/out/a3/dump`. Box-hours row added (60 s).
- `h1896.py $Q/out/a1/dump $Q/out/a3/dump` on the box CPU: rc 0, `H1896 PASS: arms D, R` (output in
  `$Q/out/a3/h1896.out`, sha256 first 16 b655b409dc371f0e; a1 meta 6626b574bb9b85ae, a3 meta f594153bd4b237d9).
  Both arms: table rows = projection on 32 of 32 devices (4 distinct projection hashes); a3's last-device projection,
  first-device table hash (D e126ae39d4468872, R 39aed848b68aca7d), audio and video velocity bytes all equal a1's.
  So check h's last clause holds for D (and sham, whose bytes at both read points are D's) and R. Z was not re-read.
- Job a2 (R0, Z0) not run: not called for by the RULE (R-Z audio 0.5378 against floor 1e-6), and no forward is left.
- Rows note to ltx-rt-mac: `ttp note --reply 97119b03d94b1a0a`, filed as fc78ecd9bd167a2c (3,913 characters, sha256
  2d12db9b1407), text in `tt-project/t1896/rows-note.txt`. It asks the two numbers (an 'unexpectedly large' sham; a
  'weak' R->Z). ROWS milestone note posted. No verdict of ours. Nothing pushed.
- Left on the box: `$Q` (kit, out/a1, out/a3, about 250 MB); machine ledger entry 10491 stays open for it.
- What task 1870's constructed CPU reference would still add: the authors' velocity at this forward-0 state. Our rows
  are device against device; the design (L40) picks the encoder only if R cuts the target-audio velocity error
  against the authors' by 50% or more. From D-R audio 0.1503 abs rms (triangle inequality) that can hold only if D's
  error against the authors' velocity is at most 0.30 abs rms (0.28 of D's rms): arithmetic, not a measurement.
