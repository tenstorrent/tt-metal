# t940: step cache on Mystic Full (user msg #1346)

## State at 05:15 PST 11-28: waiting for sulphur to stage the model on blx04; nothing measured
- Mystic Full = sulphur mode `h3-10eros-max-mystic-nt` (code r4; its `-r2v` twin shares the file), file
  `<model root>/models/v1/v1nm.safetensors` = the MysticXXX LoRA fused at 0.75 into the 10Eros-Max v1.0 Non-Turbo
  build; recipe as the Non-Turbo's: `h3.FULL_STEPS` (50), no guidance argument, 1344x768, task t2va, bucketed,
  untraced, dense ladder; cache root `minimax-h3-v1`. Read in sulphur's `ltx_server/model_codes.py`, `h3.py`,
  `config.py` and `docs/MODEL_BRINGUP.md` (lines 549-555). The mode is in `PICKER_UNLISTED` until its render check
  passes (sulphur task 7351).
- On blx04 the model root is `/home/sulphur`. `/home/sulphur/models/v1/` has v1n, v1t and v1tm only: no
  `v1nm.safetensors`, and no `comfy_pruned_v1nm_*` leaf under `/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/`.
  Bounded finds under ~/models, ~/fasth3/data, /mnt/MLPerf/huggingface and /home/sulphur/models found none.
  `/home/sulphur/models/mystic-h3/v1nm050.safetensors` is the LoRA at 0.50 on an older base (the folder's v1tm075
  is 40222934224 bytes, the served v1tm 40222982784): not the served build, not used. No fuse recipe is in
  sulphur's tree, so no file was built here.
- Asked sulphur: note 6b84e4c600f91e49 (about 05:05 PST, read by its daemon). The task waits on the file, not on a reply.
- No device job, no data folder, no blx04 change yet. The 0.08807 arm of t932 is dropped (the spec asks 0.06276 only).

## Drivers here (ported from t932, with the cache report read from the shared DBCache as t959 does)
`setup940.sh`, `run940.sh <frames>`, `drive_t940.py`, `chain940.sh` (6 s then 10 s, one 600 s preemptable job at a
time through `blx04-submit.sh`), `postwait940.sh` -> `post940.sh`, `fasth3-score --list`, `sum940.py`,
`audio940.py`. Build: worktrees/t889 (equal to origin/ltx-rt c33580b73016 in ttnn and tt_metal). Data:
/home/smarton/fasth3/data/t940. Sheets: /home/smarton/fasth3/private/t940-stepcache-mystic-full/f<frames>/.
Syntax-checked and killscanned only: the driver's first device job is its first real run.

## Next step once `/home/sulphur/models/v1/v1nm.safetensors` exists
1. `git -C /home/smarton/fasth3/tt-metal fetch origin ltx-rt`; if worktrees/t889 still equals origin/ltx-rt in
   ttnn and tt_metal, write its sha12 to `COMMIT.t940` (tp-commit), else keep c33580b73016.
2. `bash tt-project/t940/setup940.sh` (through `fasth3-cpu`); record the data folder:
   `ttp machines change add blx04 "t940 data folder /home/smarton/fasth3/data/t940 (tree snapshot, kernel cache
   copy, clips)" --undo "rm -rf /home/smarton/fasth3/data/t940" --until-probe "<task 940 done>"`.
   Exit 4 = sulphur has no converted leaf yet: either wait for a sulphur worker to load the mode, or put
   `T940_CONVERT=1` before `bash` in the spec's CMD in chain940.sh for the first job (it converts into our folder;
   time unknown, the chain stops a line whose job adds no clip).
3. `ttp detach chain940 --idle-ok "waits on the blx04 broker" -- bash tt-project/t940/chain940.sh` and
   `ttp detach post940 --idle-ok "waits on the t940 chain's clips" -- bash tt-project/t940/postwait940.sh`.
4. Speed table by `ttp note` from `python3 -I tt-project/t940/sum940.py 158 243`; verdict per cell (VBench not worse
   than off, the sheet, audio's own quality after the served export); a passing cell goes on by default in its own
   commit: stem `v1nm` and the cell's length in the step cache's default table (t932's `default-on-6s.patch` adds
   `STEP_CACHE_DEFAULT_ON` in policy.py for `v1n`; reuse the table if 932 or 927 landed it, else the same change),
   with a test that fails on the base, `ttp checks --target origin/ltx-rt`, the ponytail lane, the hand to review,
   then `ttp note --to sulphur` with the preset and the landed commit.
