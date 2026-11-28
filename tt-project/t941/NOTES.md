# t941: LightX2V Sol-Attn on by default, one cell per commit

Branch `ttp/t941-lightx2v-sol-on-by-default-one-cell-at-a` (worktree `tt-project/worktrees/t941`), base 68f6f0cb4f26
(the unlanded preset stack of #933 and Review #945; origin/ltx-rt was 3a8e260ebf2 at 01:34 PST 11-28).

- Commit A `6507e1c5a524`: preset `lightx2v` (= `SolSchedule()`: 2 dense + 2 sparse steps, 2 dense blocks, sinks,
  tau 1.0) on by default for the 4-step fl2v adapter (`minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16`, task t2va),
  clips up to 6 s (158 frames). Off switch `H3_SOL_ATTN=0`.
- Commit B `26121cf25773`: the limit covers 10 s (243 frames).
- CPU: `test_sol_schedule_minimax_h3.py` 36 passed at each head; `ttp checks --target origin/ltx-rt` passed on B
  (run 3391, 4 checks).

## Device check (blx04 broker, one job per head, one model load each)

`chain941.sh <name> a:<A> b:<B>` -> `run941.sh <plan> <sha>` -> `drive_t941.py` in the snapshot
`/home/smarton/fasth3/data/t941/tree-<sha12>`; rows in `/home/smarton/fasth3/data/t941/out/<plan>/results.jsonl`,
`done` there = the head passed. Chain results: `chain941<name>.results` (one line per try), `chain941<name>.done`
(fail count).

Every shape's first clip runs untimed before any audio trace exists (longest first), then the audio traces of all
lengths are captured, then the timed clips run.

- plan a (head A): default check; text 6 s and image 6 s with no Sol variable (forwards 3 and 4 sparse), two timed
  clips each; text 10 s (over the limit, all dense); `H3_SOL_ATTN=1` 6 s (same clip as the default when the default
  repeats byte for byte); `H3_SOL_ATTN=0` 6 s (no Sol request, other clip, the default's sparse forwards under 0.9x
  its ones).
- plan b (head B): the same at 10 s, text 6 s still sparse, text 11 s (277 frames, over the limit, all dense), off
  switch at 10 s.

Jobs:
- broker job 033 (plan a, ran 01:40-01:43 PST 11-28): FAILED on the driver, not on commit A. The default check and both
  6 s cells passed (text 5.54 / 5.33 s, image 6.32 / 6.31 s, forwards 3 and 4 sparse); the 10 s over-limit clip then
  died in the audio decode (`audio CCL is not prepared for this decoder/shape; warm before capture`,
  vocoder_ltx.py:497): a second clip length's first decode while the 6 s audio trace was live. Its rows:
  `out/a/results.<T0>.jsonl`. Chain `chain941h` stopped by pid before plan b.
- chain `chain941i` (fixed driver), launched 01:51 PST 11-28: plan a then plan b.
- broker job 035 (plan a, head A, 01:50:53-01:53:41 PST): FAILED, and not on the driver. Rows `out/a/results.jsonl`:
  the 10 s over-limit clip ran all dense (24.7 s, first clip), text and image 6 s ran [dense, dense, sparse, sparse]
  with audio decoded untraced. Then the audio decode traces of 6 s and 10 s were captured and replayed (the state the
  pipeline's own `_capture_audio` warm-up makes), and the next 6 s clip threw on its first sparse step:
  `TT_THROW: Statically allocated circular buffers in program 7824 clash with L1 buffers on core range
  [0-0 - 10-3]. L1 buffer allocated at 1467648 and static circular buffer region ends at 1474944`
  (program.cpp:2725, from `ttnn.transformer.sparse_ring_sdpa`, attention_minimax_h3.py:356). The Sol op was 7,296
  bytes of L1 short. Log `/var/log/tt-device-broker/2026-11-28_095043_035.log` line 407.
  With one audio trace live (job 033) four timed 6 s Sol clips ran. Which allocation holds that L1 is not known.
  A server that alternates 6 s and 10 s clips reaches the two-trace state (sulphur's `_h3_guard_audio_trace` keeps
  both), so a Sol default can throw there; `H3_SOL_ATTN=0` is the way out. The same Sol op serves 10Eros-Max.
- broker job 037 (plan b): cancelled by me while queued (it would have captured three audio traces); chain941i
  stopped by pid. `chain941i.done` was written by the kill and removed.
- chain `chain941j`, plan c on head B 26121cf25773 (one job, launched about 02:35 PST 11-28): first clips with
  audio untraced (11 s over the limit, 10 s text and image, 6 s text and image); then each length timed twice per
  cell with only its own audio trace live (10 s, then 6 s); `H3_SOL_ATTN=0` at 6 s; then, as rows only, the
  two-trace state again: a dense clip, a Sol clip, and after an error a Sol clip once the traces are released.
  `l1` rows give the allocator's free L1 at each stage. Read `out/c/results.jsonl` (rows `error`, `speed`,
  `checks_end`, `probe`, `verdict`), `tt-project/t941/chain941j.results` and `state/runs/3391/chain941j.rc`.
  A pass means: both cells work with one audio trace per process. The `probe` row says whether the two-trace state
  still breaks Sol and whether releasing the audio traces cures it (the cheap fix: hold one audio trace while a
  Sol request is in force, or free L1 for the op).

## Landing

Both commits land alone, rebased onto the ltx-rt tip, once the preset stack (#933, Review #945) is there. Expect a
one-line conflict on `SOL_DEFAULT_ON` and in `_sol_preset` with #933's commits: keep both entries. After each landing:
`ttp note "landed: <sha> <cell>"`, the reply to sulphur's note f47e6425cc89b203, and `bin/fasth3-gap-row`.

## Reference cells (h3-fast-r2v), not started on the device

The adapter is another file (`minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16`, task ref2va, shifts 12.0 / 3.0, DiT
`transformer_ref`). Its converted leaf is not in t772's weight cache; sulphur's served cache has it (read-only):
`/home/sulphur/tt_dit_cache/minimax-h3/minimax-h3/transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0/TP4_0_SP8_1_mesh4x8_bf16`.
Link its files into an own leaf folder with an own `cache_dict.json` (as `tt-project/t933/prep933.sh` does for Mystic),
never point a writable cache at sulphur's folder. Driver pattern: `tt-project/t933/drive_t933.py` (references, audio
eager for the whole job, clips exported as mp4 + npy); sheet: `tt-project/t933/sheet933.py` (`default10`).
Plan per length (6 s, 10 s): one preemptable job, dense block (`H3_SOL_ATTN=0`) then Sol block (`H3_SOL_ATTN=1`), one
untimed clip then seeds 0 and 1 in each. A default-on needs its own stem constant, preset entry and ref2va condition
in `_sol_preset`, with its own test row.
