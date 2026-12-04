# Task #1306: LightX2V reference clip at 158 frames, forward 1 block by block (device against the authors' code on CPU)

no_push: notes, drivers and measurement only. Base H3 + LightX2V reference adapter v1.0 768p, strength 1, case ex4
(two reference pictures), seed 44, 1344x768, 158 frames, 4 forwards. No time figure is read or reported.

## State at the first hand-off (2026-12-04, about 10:30 PST)

- Step 0 (files only): (a) task #1296's final level row for the 158-frame CPU clip is not in yet (auto1296 was on
  forward 4 of 4); (b) forward 1 at 124 frames skipped: no 124-frame CPU reference and no 124-frame device save exist.
- Rule first: `/home/smarton/fasth3/private/lx-ref-dark/blocks/RULE-BLOCKS.txt`, written 09:21 PST before any block
  output was opened, read-only, sha256 starts `7628f6da2a62bc44` (89 lines). Never rewritten.
- Device step: **both blx04 jobs of the task's cap (650 and 651) ended at this driver's own error before forward 1**:
  `UnboundLocalError: local variable 'blocks' referenced before assignment` (drive_t1306_pin_job.py:818). In `render`
  the saver object was named `blocks`, and the nested `pack` wrapper taken over from task #1305's driver has a local
  list `blocks`; the CPU selftest covered `class Blocks` alone, not `render`. Nothing rendered, nothing saved
  (`blocks/dev/` holds only meta-job650.json and meta-job651.json), exit 6 each, the broker's health gate read the
  device healthy after both. Fixed by renaming the object to `saver` in drive_t1306.py (a symtable check for other
  clashes found none). Logs: `/var/log/tt-device-broker/2026-12-04_175645_650.log`, `..._175929_651.log`.
  **No third job is submitted without the coordinator's or the user's word.** `chain1306b.sh` is ready for exactly
  one more job (step A3, CAP 1, own state files): gates first, read-only (`fasth3-box-health blx04`,
  `ttp occupancy blx04 --step test`, `ttp machines change list blx04`), then
  `ttp detach chain1306b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1306/chain1306b.sh`.
  Its post step (post1306.sh) writes the bit-equal check against job 643's arm cpu-both and the device-only rows.
- CPU step: `cpu1306.sh`, detached as `cpu1306` in run folder 4751 (`cpu1306.log`, `cpu1306.rc`). It waits for
  auto1296's end (it could not start beside it: 374.7 GB free at 10:06 PST against 149 + 187 + 40 = 376 GB needed, and
  auto1296 holds CPUs 16-23), then runs `ref1306.py` (task #1296's ref1296.py plus the saves) the way task #1296 ran
  forward 1: fasth3-cpu, nice 19, CPUs 16-23, 8 threads, `python -I`, `--stop-after-forward 1`. Saves, fp32, under
  `/home/smarton/fasth3/data/t1306/cpu/blocks/`: `E.npy` (rows entering block 0), `B00.npy`..`B49.npy`, the block
  arguments `arg_0` (temb), `arg_1` (modulation indices), `arg_2_0`/`arg_2_1` (cos, sin), the forward's inputs `in_*`.
  About 57 GB. Then `read1306.py` reads by the rule and checks the state after forward 1 against task #1296's
  `forward00.pt`. With no device save on disk the table goes to `TABLE-CPU-ONLY.txt` (CPU norms only, verdict
  'not placed by the rule: a miss'), never to `TABLE-BLOCKS.txt`.
- Reader: `read1306.py --cpu DIR --dev DIR --out DIR [--table PATH] [--bit-equal yes|no|unknown] [--state-mine F
  --state-ref F]`; implements RULE-BLOCKS.txt (points E, T, P, B0..B49; classes video, picture, audio, text; verdicts
  1-4; the forced test's rows when `F{k}.npy` exist; device-only rows). Tested on stand-in data only.
- Not made: the true-bf16 host run of the forced test (h_k); the controls (blocks 0, 24, 49) stand in, as the rule allows.
  The forced test itself runs inside the CPU process only when the device's save is on disk at that time; all block
  arguments are saved, so it can be made later from files.

## Next step

1. When `cpu1306.rc` is there: read `cpu1306.log`'s last lines, the `READ1306` line and the state check; read task
   #1296's final level row (step 0a) from `/home/smarton/fasth3/data/t1296/ref/ex4-158-s44/` and its notes.
2. If one more blx04 job was allowed and its save is on disk: rerun `read1306.py` with `--dev
   /home/smarton/fasth3/data/t1306/blocks/dev --table /home/smarton/fasth3/private/lx-ref-dark/blocks/TABLE-BLOCKS.txt
   --bit-equal <post1306.json's check>` (through fasth3-cpu, `python -I`), name the first parting point and the fix.
3. Else report 'not placed by the rule: a miss' with the CPU-alone rows and the state check.

Machine change #7277 covers `/home/smarton/fasth3/data/t1306` (undo `rm -rf` of it, ends 2026-12-11).
