# t1663: per-forward device compare of arm lxr-fl against the CPU reference of the authors' code

State log (times EST, 2026-12-09). Run 6336 started 11:18.

## Facts (read 11:20-11:30)
- Reference (task 1542, CPU fp32, seed 44, 243 frames, 1344x768): /home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/
  forward00..03.pt (x, xa, timestep, v, va), text-state.pt (prompt_embeds, text_token_tags), final-latent-video.pt.
  Saved time = 1 - sigma; clean = x + sigma v. x is 74592 x 96: 2016 picture rows first, then 72 x 1008.
- Device twin (task 1524, blx04 job 194, tree bb3645e89ac9): /home/smarton/fasth3/data/t1524/lxr-fl/arm.json
  video_sha 756ec1996d7212f7, audio_sha f5a87675ae07fbcc, condition_sha 87c0e8f4c39335bb, rows_sha 72624fb479a3bf12,
  frames.yuv crc32 922194386.
- Tip origin/ltx-rt c1c2bd5c8ad3, build key a29b7b89691c (31 commits after bb3645e89ac9; pipeline_minimax_h3.py and
  utils/cache.py changed).
- Lane: yyz2-d30u08, /mnt/raid/smarton/fasth3-d30u08, lock `yyz2-d30u08`, READY. Has build-a29b7b89691c,
  DONE-check-a29b7b89691c, tree-a29b7b89691c (not the tip tree), base parts, no transformer_ref, no ref2v adapter,
  no transformer_ref cache leaf. Cache sub-leaves there: text_encoder TP4_0_SP8_1_mesh4x8_bf16_FSDP, vision_tower
  ..._cf6a64fa08ceb, vae_encoder ..._c34c39a1570f6, vae_decoder ..._c8fc6af4adeba, audio_decoder TP1_0_mesh4x8_fp32.
- Sources on blx04: /home/smarton/models/minimax-h3/transformer_ref (62 G),
  /home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors (1.3 G),
  /home/smarton/fasth3/data/t1524/dit_cache/minimax-h3/transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0 (63 G, copy -L),
  ex4 pictures and prompt: /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/.
- Hook points (driver only): wrap pipeline.encode_prompt (encoder output); wrap pipeline._before_step (x before each
  forward from pipeline._tt_video.value, target rows only); patch transformer.forward on the instance (v before the
  in-place multiply); on_event(DenoiseStep) (x after each step); decode hook (final rows). Our Euler:
  x += step_coefficient * v on device in bf16, so our v likely has the opposite sign of the reference's.
- Bases: tt-project/t1524/drive_t1524.py (driver), t1588/job1588.sh (lane body, stop path), t1588/stage1588.sh
  (tree staging), t1542/cmp1542.py (compare).

## Done
- nothing staged, no job run yet (11:31).

## Next step
1. Stage on the lane (detached): tip tree (t1588/stage1588.sh tree c1c2bd5c8ad3 a29b7b89691c), transformer_ref,
   adapter, cache leaf, ex4 inputs; ledger entry `ttp machines change add yyz2-d30u08`.
2. Write drive1663.py, job1663.sh, cmp1663.py; job under `ttp lock yyz2-d30u08` via ttp detach.
3. Compare, `ttp note "FIRST: ..."`, stage check, hand on.

## State at 11:46 EST (run 6336, after the 5th compaction)

- First staging (`stage1663.sh all`, rsync of tree + 62 G transformer_ref + adapter + 63 G leaf) FAILED at 11:34 EST
  at the tree rsync: the ssh route to yyz2-d30u08 drops now and then ("route (bridge or tunnel) down: the loopback
  forward refused the connection"). 226 of 14,912 tree files landed in `$T/tree-c1c2bd5c8ad3` (partial).
- That route was wrong anyway: blx04 -> box by rsync is about 3.8 MB/s (task 1588's notes), 126 G would take 9 h.
- New route (as task 1588 did for Flash): `transformer_ref` is fetched ON the box from public Hugging Face with no
  token (`box1663.sh`, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, own HF_HOME) and checked against blx04's sha256 list
  (`in/t1663/SHA256SUMS.transformer_ref`); only the 1.38 G adapter goes by rsync (with retries); the cache leaf is
  built on the box inside the job (`T1663_BUILD=1`, the resumable writer of t1588/drive_flash1588.py; a build job is
  not one of the two diagnostic jobs). The tree goes by `rsync -c --copy-dest=$T/tree-a29b7b89691c` with retries.
- Ledger entry #8731 on yyz2-d30u08 (expires 5d) names the folders; other lane files of mine: `DONE-ref1663`,
  `tmp/box1663.log`, `tmp/hf-ref1663.log`, `bin/box1663.sh`, `bin/job1663.sh`, `jobs/1663*`, the leaf's
  `.…t1663-staging` dir while a build is under way.
- No device job has run yet. Obligation o569: call `ttp obligation progress o569 "<evidence>"` at each commit of
  evidence and before a `waiting` hand-off; `receipt` once the deliverable exists.
- Next: write box1663.sh + new stage1663.sh, start it detached; patch drive1663.py (BUILD switch, dump hooks, noise
  sha check, stop path, lxr-fl only), job1663.sh (from t1588/job1588.sh), cmp1663.py (from t1542/cmp1542.py),
  chain1663.sh (under `ttp lock yyz2-d30u08`); launch detached; hand off `waiting` on it.

## 11:51 EST: staging by fetch on the lane runs (stage1663b)
- `stage1663.sh` rewritten (retries; tree by `-c --copy-dest`; transformer_ref fetched on the box from public
  Hugging Face by `box1663.sh`, judged by blx04's sha256 list; only the adapter copied). Started detached as
  `stage1663b` at 11:46 EST: `STAGE1663 SMALL OK (14912 tree files here)` at 11:46:47; fetch + adapter copy run.
  rc file: tt-project/state/runs/6336/stage1663b.rc; done line `STAGE1663 OK`, marker `$T/DONE-stage1663`.
- Still to write: drive1663.py patch (dump hooks, build switch, stop path), job1663.sh, cmp1663.py, chain1663.sh.
- Next: write those, commit, `ttp detach --idle-ok "waits on the lane job" chain1663 -- bash tt-project/t1663/chain1663.sh`.

## 11:58 EST (after the 7th compaction, 38 of 120 min)
- stage1663b still runs: small part OK 11:46:47; the adapter rsync's 1st try broke at 11:52:31 (tunnel), it retries (30 tries).
- Writing of patch1663.py -> drive1663.py, job1663.sh, chain1663.sh and cmp1663.py handed to two subagents (device side; compare).
- Decided: every job runs with T1663_BUILD=1: a transformer cache miss converts and writes the leaf (resumable writer of task 1588) and
  that job renders nothing (stopped file, exit 7); the rendering job always loads the leaf as a cache hit, as task 1524's guard wanted.
  The chain sends at most 6 jobs of 570 s, stops at the first with a done file, fetches out/t1663 (no frames.yuv) and runs cmp1663.py.
- Next: review the subagents' reports, commit, `ttp detach --idle-ok "waits on the lane job" chain1663 -- bash tt-project/t1663/chain1663.sh`,
  `ttp obligation progress o569`, hand off waiting on the chain's rc file (wake tier standard).

## 12:25 EST: chain1663 runs (detached from run 6336)
- Staging ended OK 12:17 EST (`STAGE1663 OK`; REF_OK 16 files; adapter sha equal).
- Files committed in ad7a0e73b854: patch1663.py -> drive1663.py (777 lines), job1663.sh, chain1663.sh, cmp1663.py
  (self-test on synthetic dumps passes: gate OK, x offset 0, v offset 2016, sign -1, `FIRST: forward 1 output`).
- chain1663: pid 2763687, log `tt-project/state/runs/6336/chain1663.log`, rc `tt-project/state/runs/6336/chain1663.rc`,
  per-job logs `/home/smarton/fasth3/data/t1663/chain/j<N>.log`, state `/home/smarton/fasth3/data/t1663/chain/state`.
  Ends with `CHAIN1663 DONE jobs=<n> cmp_rc=<rc>` or `CHAIN1663 FAILED: <why>`.
- Forward hook facts (subagent read of the tip): the pipeline calls `transformer(**inputs)` at
  pipeline_minimax_h3.py:5098; Module.__call__ reaches the instance's `forward`; in one cold clip `traced` is False
  for all 4 forwards; the step cache is off.
- Next step on wake: `tail -n 5` of the chain log; read `/home/smarton/fasth3/data/t1663/CMP-1663.txt` (NOISE line
  first, then the encoder rows, the loss-per-forward table, the FIRST line); compare our arm.json (rows_sha, crc, y_mean)
  with the twin `/home/smarton/fasth3/data/t1524/lxr-fl/arm.json`; `ttp note "FIRST: ..."`; then step 3 of the spec.
  If the chain failed: read the last job log's first error line and last 20 lines; a relaunch of the same chain goes on
  with the next tag (state file).
- Count for the stop condition: jobs that only build the leaf or stop on time before the clip are not among the two
  diagnostic device jobs; the first job with a done file is diagnostic job 1.
- Lane files of mine beyond ledger 8731: bin/box1663.sh, bin/job1663.sh, jobs/1663-*, DONE-ref1663, tmp/box1663.*,
  tmp/hf-ref1663.log, hf-home, models/minimax-h3/.cache (second ledger line added in this run).

## 13:05 EST: compare rows are in (run 6352); stage check is next

- chain1663 ended `CHAIN1663 DONE jobs=2 cmp_rc=1`: its compare call used `python3 -I` (no torch there). Rerun by hand:
  `harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I t1663/cmp1663.py $D/lxr-fl /home/smarton/fasth3/data/t1542/ref-lxr-fl-s44 > $D/CMP-1663.txt`
  (D=/home/smarton/fasth3/data/t1663), rc 0. Rows: `$D/CMP-1663.txt`, numbers `$D/cmp1663.json`.
- Diagnostic device job 1 = j2 on lane yyz2-d30u08 (12:35-12:36 EST, tree c1c2bd5c8ad3). Noise gate OK; x00 against the
  reference's forward00 x: PCC 0.999999.
- Reference: the authors' code on CPU in fp32, seed 44 only, 243 frames, 1344x768 (task 1542).
- Loss per forward, pooled rows of latent frames 12-42 (x, v, clean prediction; ours against the reference):
  forward 1: 1.0000, 0.7363, 0.4755; forward 2: 0.9996, 0.7729, 0.5280; forward 3: 0.9972, 0.7827, 0.5430;
  forward 4: 0.9768, 0.7818, 0.5488; final latent 0.5488 (frames 0-3: 0.9834, 68-71: 0.9958).
  The split is in forward 1 with an equal x: each forward loses about the same, so it is the conditioning or the forward.
- Encoder output (ours: device, bf16, 4096 rows; reference fp32, 2288 rows; tags equal), `enc1663.py`, `enc1663b.py`:
  text rows match (0.9997-1.0000). Picture 1 tokens (rows 6-1015) pooled PCC 0.7338; picture 2 tokens (1022-2031) 0.9765.
  The reference has four huge-norm tokens in picture 1 (rows 58, 34, 64, 62: 21631, 21448, 16209, 15870); ours has two
  (58: 24899, 64: 18790); rows 34 and 62 are ordinary in ours (283, 250). 337 of 2020 picture tokens are under PCC 0.98.
- Code read at origin/ltx-rt: the encoder (Qwen3-VL, 50 layers, output hidden_states[50]) and its vision tower run on the
  device in bf16 (HiFi4), no clamp, no fp32 option; ids are padded with id 0 to 4096 rows, those rows are kept out of the
  refiner's windows and out of the packed sequence. `loader_minimax_h3.py:158-163` notes HiFi4 was needed for
  "massive-activation rows" in fl2va.
- Next (stage check): diagnostic device job 2 = the same arm with the reference's encoder output (text-state.pt, first
  2288 rows) put in place of ours before forward 1. v00 PCC in frames 12-42 near 1: the encoder output is the stage.
  Still about 0.74: the device forward is. This is the mirror of the spec's CPU check and needs no 140 GB staging.

## 13:15 EST: stage check started (run 6352): chain1663b, device job 2 (the encoder swap)

What is known (reference: the authors' code on CPU, fp32, seed 44 only, 243 frames, 1344x768; task #1542's folder `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44`):
- Noise equal; x of forward 1 PCC 0.999999. Forward 1's v already differs in the middle (latent frames 12-42: PCC 0.7363),
  the clean prediction 0.4755; forwards 2-4: v 0.7729, 0.7827, 0.7818; final latent 0.5488 (frames 0-3 0.9834, 68-71 0.9958).
- Encoder output: text rows equal (0.9997-1.0000), picture 2 tokens 0.9765, picture 1 tokens 0.7338. The reference has four
  huge rows in picture 1 (58, 34, 64, 62: norms 21631, 21448, 16209, 15870), ours two (58, 64); 34 and 62 are ordinary in ours.
- So the first place is the encoder output. Not yet shown: that the middle follows it.

The stage check (replaces the spec's 2 h CPU check: the same question asked the other way round, on the device, in one
job of about 3 min, with no staging of the authors' transformer to a CPU host): driver job `j2s` of `drive1663.py`,
three arms from the same noise:
- `lxr-fl-b`: as it is (run to run: encoder output and v against the first job's `lxr-fl`)
- `lxr-fl-refenc`: the reference's encoder output (`stage/ref-embeds.pt`, made by `mkref1663.py`) in rows 0-2287 before forward 1
- `lxr-fl-ref4`: only its rows 34, 58, 62, 64
How to judge (table `/home/smarton/fasth3/data/t1663/CMP-1663b.txt`, last line `STAGE: `):
- refenc's forward 1 v in frames 12-42 near 1 against the reference: the encoder output is the stage, and it is ours (the bf16
  device encoder). Still about 0.74: the device forward is the stage. ref4 near 1: the four huge rows carry it alone.
- arm.json `enc` of each swapped arm: `moved_rms` (how far the rows moved), `upload_rel_rms` (what bf16 on upload costs).
  A refenc v equal to b's: the swap did not take.

Where things are: chain log `state/runs/6352/chain1663b.log`, rc file `state/runs/6352/chain1663b.rc`, job logs and state
`/home/smarton/fasth3/data/t1663/chainb/` (tags j3..j6), dumps `/home/smarton/fasth3/data/t1663/<arm>/`.
Next step: read `CMP-1663b.txt`, then the hand-on: the cause with the loss per forward, one follow-up of kind code, the reply
to sulphur (`ttp note --reply ab375718822603d0`), obligation o569 progress, result.json with the chat message.
Stop condition count: 2 device jobs of the diagnosis (j2, j3) and no CPU check so far.

## 13:30 EST: device job 2 done; the compare moved to the lane host (run 6352)

- Device job 2 (tag j3, driver job j2s, yyz2-d30u08 under its lock): 13:20:38-13:22:10 EST, 94 s, rc 0, all three arms
  have their record (lxr-fl-b, lxr-fl-refenc, lxr-fl-ref4). Log: `/home/smarton/fasth3/data/t1663/chainb/j3.log`.
- Coordinator update of 13:20 EST: no CPU step on the project host; the compare runs on yyz2-c31u02 or on the lane host
  under its lock at nice 19. So:
  - `cmp1663.py` and `cmp1663b.py` now refuse to run on the project host (`off_project_host()`; override
    `T1663_CMP_ON_PROJECT_HOST=1` only on an order).
  - `chain1663b` (still running) fetches the three arms' dumps to `/home/smarton/fasth3/data/t1663/<arm>/`; its own
    compare step is refused by that guard, so it will end `CHAIN1663B FAILED: compare ...` with rc 1. That is expected
    and is not the result.
  - `chain1663c` (started 13:27 EST, `ttp detach`; log `tt-project/state/runs/6352/chain1663c.log`, rc file
    `tt-project/state/runs/6352/chain1663c.rc`) stages the compare scripts and the reference's compare files (312 MB,
    no block-ckpt.pt) to the lane (`in/t1663/cmp/`, `in/t1663/ref/`), runs `cmplane1663.sh` there under the lane's lock
    (4 threads, nice 19, no device) and fetches the tables to `/home/smarton/fasth3/data/t1663/lane-cmp/`.
- Next step (the wake): `tail -n 4 tt-project/state/runs/6352/chain1663c.log`; on `CHAIN1663C DONE` read
  `/home/smarton/fasth3/data/t1663/lane-cmp/CMP-1663b.txt` (last line `STAGE: `; judge it as the 13:15 EST section
  says; check the `enc` records there: `moved_rms`, `upload_rel_rms`), write the `FIRST:` line with its PCC rows, then
  the hand-on (cause, loss per forward, one follow-up of kind code, reply to sulphur, obligation o569). On
  `CHAIN1663C FAILED`: read `/home/smarton/fasth3/data/t1663/chainc/cmp.log` and `rsync.log`; a relaunch of
  chain1663c.sh is safe (it only restages and reruns the compare).
- Stop-condition count: 2 device jobs (j2, j3), 0 CPU checks. The swap job stands in for the spec's 2 h CPU check
  (same question the other way round: the reference's encoder output into our device forward).

## 13:55 EST: the stage is named (device forward 1); hand-on (run 6359)

Tables: `/home/smarton/fasth3/data/t1663/lane-cmp/CMP-1663b.txt` (stage table), `CMP-lxr-fl-b.txt`, `CMP-lxr-fl-refenc.txt`,
`CMP-lxr-fl-ref4.txt` (per forward). Reference: the authors' code on CPU, fp32, seed 44 only, 243 frames, 1344x768
(task #1542, `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/`).

- **Stage: our device forward 1** (the references transformer on the device). Not the encoder output, the noise, x, the
  sigmas or run-to-run variation.
  - v PCC against the reference, latent frames 12-42, forwards 1-4: 0.7363, 0.7729, 0.7827, 0.7818; clean prediction
    0.4755, 0.5280, 0.5430, 0.5488; final latent 0.5488. x of forward 1: 1.0000 (same noise by sha).
  - Forward 1 v by latent frame: 0: 0.9998, 4: 0.9502, 8: 0.8246, 12: 0.7746, 24: 0.7346, 36: 0.7412, 42: 0.7799,
    54: 0.9675, 71: 0.9995. Pooled 0-11 / 12-42 / 43-71: 0.9873 / 0.7363 / 0.9985; all rows 0.8459.
  - Second run from the same noise (lxr-fl-b): bit-equal (largest difference 0.0000).
  - The reference's encoder output put into our forward (lxr-fl-refenc; the swap took: 0.999999 against the reference's
    rows): forward 1 v 0.7385, final latent 0.5504. Only its 4 very large rows (lxr-fl-ref4): 0.7390, 0.5522. So the
    encoder output moves 0.002-0.003 of a gap of 0.26.
  - Audio rows: va PCC 0.9725 / 0.8726 / 0.8419 / 0.8866.
- `_call_ref2va` (origin/ltx-rt c1c2bd5c8ad3, pipeline_minimax_h3.py lines 2979-3140) read in full: draw order, picture
  rows at t 0.999, layout, the common denoise path. Nothing in it differs from how the reference was run.
- The project's records on the same forward (other tasks; not measured here):
  - #1296, #1305, #1306: plain-reference arm of the same adapter, 158 frames. Forward 1 video rows PCC 0.775 as served;
    with the CPU's text rows and picture latents in: 0.762 / 0.751 (moved, not toward the CPU). Per block (#1306, blx04
    job 675 against one CPU fp32 forward): inputs entering block 0 agree (0.005 relative), B00 0.032, B01-B17
    0.014-0.020, B30 0.107, B38 0.334, B49 0.602; the authors' own fp32 block on the device's input lands where the
    device's block lands (the growth is the model's own response to a difference already there). No single block.
  - #1196 (LightX2V forward 1, 448x256): the device's per-block error is up to 5.06 times the authors' bf16 error as
    served, 2.82 with fp32 accumulation in attention, 2.20 with that and to_out at HiFi4.
  - Flash: #1517, #1536, #1577, #1609, #1608, #1623, #1638: no single block or op; attention's ring SDPA op holds most
    of the attention half's extra error; fp32 accumulation closed 62 % of the gap to the authors' bf16 and costs time;
    the kernel route was answered no; the choice is with the user as a proposal.
  - #1337 (the authors' forward 1 in bf16 on the host): queued behind the study pause; not run.
- So: the anchored arm's figure (0.736 mid-clip, 0.846 all rows) matches the plain arm's (0.775): the anchored layout
  adds no fault that these rows show. Is it ours: yes, it arises inside our device forward with equal inputs. Which
  block or op: not found on this arm.
- Not known: the per-block curve of this arm (243 frames, anchored); whether the authors' own bf16 leaves fp32 as far
  (#1337); whether fp32 accumulation in attention moves this arm's forward 1 or removes the push-in and the 3-4 levels
  at frames 8-24; which timestep-table row each token reads is in no save; one seed, one case.
- Coordinator update 13:50 EST: the next check (which block or op of forward 1 first differs) is a follow-up of the
  hand-off, not started here. What it needs:
  - Held now: ours per forward only (x00-x03, v00-v03, rows.pt, text-state.pt, arm.json of four arms; here under
    `/home/smarton/fasth3/data/t1663/<arm>/`, on the lane under `/mnt/raid/smarton/fasth3-d30u08/out/t1663/<arm>/`);
    the reference per forward only (forward00-03.pt, layout.pt, noise, text-state.pt; a copy of forward00-03.pt,
    final-latent-video.pt, text-state.pt, record.json on the lane in `in/t1663/ref/`). `block-ckpt.pt` of the reference
    is one state inside forward 4 (the resume file), not forward 1. No per-block state of forward 1 on either side.
  - CPU: one forward 1 of the authors' code with a save after each block: about 2.1 h (task #1542: 126 min to the end
    of forward 1 with the load, 24 threads, peak 166 GB) on yyz2-c21u08's host CPUs, where #1542's weights and inputs
    were staged (`/mnt/raid/smarton/fasth3-c21u08/cpu1542/`), or on yyz2-c31u02 after a copy. Another 2.1 h if each
    block is also run on the device's input (#1306's rule). Full fp32 saves: about 90 GB (#1306: 57 GB at 158 frames).
  - Device: one job of at most 600 s on yyz2-d30u08 under its lock gives ours, by the records (#1306's job 675 saved
    the rows entering block 0 and 50 block outputs of the 158-frame clip in 2 min; this task's three-arm dump job at
    243 frames took 94 s). Not measured with block saves at 243 frames. The saver of `tt-project/t1306/drive_t1306.py`
    must be ported into `drive1663.py` for tip c1c2bd5c8ad3. Staged files of ledger #8731 are reused.
- Stop-condition count at the end: 2 device jobs, 0 CPU checks; the stage is named.
