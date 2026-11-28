# t906 state (written 2026-11-27 23:40 PST by run 3363; device check done, change handed off for review and landing)

## Cause (cell refiner-cause; confirmed by the job's parts clip)
- `prepare_static_sources` pads the ref2va prompt to its cap (61,440 rows) and ran the token refiner with the
  windows tensor `[0, prompt_len, prompt_cap]`. The padding was one attention window, so both refiner layers
  computed (cap - len)^2 attention on rows nobody reads: 0.277 s + 0.285 s of chip time per request.
- The host "holds" for it only because the refiner's feed-forward calls the ring all-gather-matmul with
  `use_persistent_buffer=False`, which syncs the device (`models/tt_dit/layers/linear.py:434`). #865's
  "host 0.628 s" is chip compute, not host work.
- Left in the refiner after the fix (0.141 s): feed-forward on 61,440 rows 2 x 0.044 s, attention 0.031 + 0.039 s.

## Change (head 1cba06ffecc on ttp/t906-ref2va-refiner-setup, base origin/ltx-rt 006e48b30d3)
- `prompt_window_bounds(prompt_len, prompt_cap)` in `transformer_minimax_h3.py`: the padding is cut into 64
  tile-aligned windows. The windows tensor always has 66 entries for a cap of 16384 rows or more (a padding
  under 4096 rows is one window followed by empty ones), so one program serves every prompt length.
  A smaller cap (every task but ref2va: 5,120) keeps `[0, len, cap]`: unchanged.
- No switch: outputs are identical. Unit tests: `models/tt_dit/tests/unit/test_minimax_h3_prompt_windows.py` (9).

## Device check: blx04 broker job 003, 23:26-23:34 PST 2026-11-27 (one model load, plain timers)
Data: `/home/smarton/fasth3/data/t906/out/P_158.json`, `P_243.json`, `run.0.log`; table: `python3 -I tt-project/t906/read906.py`.
Per length: old block then new block; each a warm clip, 3 timed clips, 1 clip of another prompt, 1 clip with syncs.

| ref2va, 4 forwards | set-up old (median, range) | set-up new | refiner call old -> new | clip wall old -> new | sha256 video+audio |
|---|---|---|---|---|---|
| 6 s (158 frames) | 0.917 s (0.878-0.920) | 0.391 s (0.373-0.424) | 0.634 -> 0.141 s | 6.65 -> 6.13 s | identical, both prompts |
| 10 s (243 frames) | 0.885 s (0.876-0.945) | 0.366 s (0.357-0.387) | 0.633 -> 0.141 s | 10.19 -> 9.65 s | identical, both prompts |

- Programs: the new windows shape builds 1 program on its first clip (the server's warm-up clip), then 0 per
  request, also for the other prompt length. (On the old code at 10 s the other prompt built 17 programs and
  took 4.7 s of set-up: not this change's; the new block ran after it and found them built.)
- The job ran commit 79c14352fe7. The head returns the same windows for cap 61,440 at every prompt length that
  leaves 4096 rows of padding or more (checked for 1635, 1049, 1, 30001, 57344), so the numbers hold for it.
  Not run on a device: a ref2va prompt above 57,344 rows (one window plus empty ones; the kernel skips empty
  windows, as `fixed_length_cu_window` in `encoders/vision.py` relies on).
- Reconcile, 10 s new: set-up 0.37 + 4 forwards x 1.832 (7.33) + rest 1.95 (encode, VAE decode, export; not
  split by this driver) = 9.65 s. Old: 0.89 + 7.32 + 1.98 = 10.19 s.
- Parts clip (syncs after each part, 0.043-0.046 s of sync overhead on the refiner): attention both layers
  0.574 s old, 0.082 s new: 0.492 s saved, against 0.493 s in the unsynced old-against-new timing. #865 (job 898)
  had the refiner call at 0.628 s: same as the old arm here (0.634 s).

## Next
- Review lands it on ltx-rt. After the landing: `tt-project/harness/bin/fasth3-gap-row ref2va-setup 0.52 <commit on ltx-rt> 906`.
- Open cuts in the set-up (0.37 s left at 10 s): refiner feed-forward on pad rows about 0.09 s; refiner
  attention 0.07 s; condition video upload 0.09 s and video upload 0.07-0.09 s (#865).
