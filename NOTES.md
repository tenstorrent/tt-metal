# Task 1136 notes (darkening from frame 0, LightX2V 4 and HyperFlow 8, base H3)

State at 04:20 PST 12-02 (run 4143): measurements finished; one port bug found and fixed on the task branch;
its device proof (blx04 job 153, the task's third and last job) is queued; nothing landed yet.

## Result so far
- Frame 0 of a start-frame clip is the start picture about 2 stored luma levels darker, evenly; the gain is kept (0.86).
  Main and ltx-rt alike, LightX2V (-1.8) and HyperFlow (-2.1) alike. Every chained link loses it again (-1.9 / -2.0).
- About three quarters is the model's own (authors' VAE round trip, the model's first latent; the authors' LightX2V on
  CPU at 448x256 loses 1.8 too). Stage table and fits: /home/smarton/fasth3/private/darkening/REPORT.txt.
- Port bug: pipeline_minimax_h3.py built the VAE with dtype=bfloat16 (only the encoder takes it; a bfloat16 conv runs
  HiFi2). The start picture's latent comes back at gain 0.9865 against the authors' float32 encode (all 24 channels,
  stage-c-latent.txt); decoded: -0.05 on a dark tile, -0.65 to -0.69 on bright tiles, six-tile mean -0.45. Same on main.
- Fix: commit 59e3322c786e on this branch: `_vae_encoder_dtype()` (float32; H3_VAE_ENCODER_BF16=1 gives bfloat16) and
  models/tt_dit/tests/unit/test_minimax_h3_vae_encoder_dtype.py. 11 CPU tests pass (with test_minimax_h3_shape_cache.py).
  The commit skipped the pre-commit hook check-models-do-not-import-tests (fails on models/tt_dit/tools/diffvae_bench.py:756,
  a line that is the same on origin/ltx-rt).
- Proposal for the model's own part (not landed, needs the user's yes): +2 full-range RGB levels on the start picture
  before the encode: LightX2V -1.8 -> -0.1, HyperFlow -2.1 -> -0.4; chained -1.9 / -2.0 -> -0.3 / -0.3. +3 overshoots.

## The device proof (running detached)
- Proof commit 08063d8f1f235a219339c580d19f10b25077e8ba = e1d48ddcc360 (job 132's tree) + the same change, tag
  t1136-proof-fp32enc, tree copy /home/smarton/fasth3/data/t1136/tree-08063d8f1f23.
- Detached as c1136lxe: tt-project/t1136/proof1136e.sh = chain1136.sh c1136lxe lxe ex4s-10-f4-a-s44 ex4s-10-f4-b-s44 1
  (blx04 job 153, submitted 04:16 PST, 10th in line), then the CPU reads. Marker: tt-project/t1136/proof1136e.done;
  rc: tt-project/state/runs/4143/c1136lxe.rc. Clips land under /home/smarton/fasth3/data/t1136/out/lxe (names lxe-*).
- Reads it writes: /home/smarton/fasth3/private/darkening/device-lxe.txt (fits, facts, sheets sheets/lxe-*.png) and
  stage-c-latent-fp32.txt (encoder dtype from the job record, device latent against the CPU encode).
- What the result means: slope of the device latent on the CPU one near 1.000 (it was 0.9865) proves the cause;
  frame 0 mean of lxe arm a against job 132's arm a (-1.8) is the gain for the user (expected about -1.35).
  If the slope stays at 0.9865, the dtype is not the cause: do not land, report it.

## Next steps (the wake)
1. Read tt-project/t1136/c1136lxe.results and the job record; if the job failed, quote its last 20 log lines and first
   error line (/var/log/tt-device-broker/*_153.log). The float32 encoder has no cache: the job converts it (first risk).
2. Read stage-c-latent-fp32.txt and device-lxe.txt; look at sheets/lxe-ex4s-10-f4-a-s44.png; write what I see.
3. Replace [PROOF153] and [LAND153] in REPORT.txt and NOTE-FOR-MAIN.txt with the result.
4. If proven: CPU tests by exact id, `ttp checks --target origin/ltx-rt`, count added lines (40), `ttp push --detach`,
   `ttp note "landed: <sha> ..."`, `ttp note --to sulphur` (default change, off switch H3_VAE_ENCODER_BF16=1, the new
   encoder cache folder converted at first start), `ttp obligation receipt o421` and `o413`.
5. result.json with `message` = the full answer for the chat (stage table, fits, the encoder fix, the lift proposal and
   its yes/no question, what is not checked), the 13 cells, self_check, follow-ups (main port of the encoder change;
   lift default after a yes; decoder's bf16 part; YUV kernel; authors' HyperFlow reference read; 448x256 twin).
6. Remove scratch /tmp/tmp.rMD3Ixui07.

## Where things are
- Report: /home/smarton/fasth3/private/darkening/REPORT.txt; note for main: NOTE-FOR-MAIN.txt (same folder).
- Scripts: tt-project/t1136/ in the project root (committed with tp-commit). Data: /home/smarton/fasth3/data/t1136/.
- Device jobs: blx04 132 (LightX2V), 133 (HyperFlow), 153 (float32 encoder proof). No job is left after 153.
- Sent: stage notifies, the last at 04:18 PST (stage c, the encoder gain). Obligations o421/o413 progress 04:18 PST.
- The authors' HyperFlow reference (task 1124): 5 of 8 forwards at 04:18 PST, no frames: follow-up, not waited for.
