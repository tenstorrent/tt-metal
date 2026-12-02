# Task #1129: HyperFlow leaves SOL_DEFAULT_ON and LOWRES_DEFAULTS (final state, 01:15 PST 2026-12-02)

- Landed: 81d383b479ef50d9f5c5dc3a8fcee095034a8af0 on origin/ltx-rt at 23:24 PST 12-01 (74 added lines).
  Checks log `tt-project/state/runs/4107/checks.log`, ponytail `tt-project/state/runs/4107/ponytail.json`.
- Told: landed note, sulphur (note 8885301aabb2a39c), user notify (normal, run 4107).
- Device run of the default path: blx04 broker job 109 (chain j1, 250 s preemptable, ran 204.7 s, 00:51-00:55 PST 12-02),
  HyperFlow 10 s text 1344x768 seed 42 case ex4, no request settings, on the landed commit.
  Record: 8 forwards, each Sol-Attn blocks 0 of 50, packed 73642 / bucket 76800, pattern dddddddd, 0 low-res forwards,
  decode geometry [72, 48, 84, 0], no warnings.
  Equal to task #1122's arm c seed 42 (job 092): noise video 3fde9827836fc7a0, audio 5db5528fac75b9a4, latent
  47ab1fdc3d3e6cc8, frames crc32 050af44b, audio 6b86b7a3fb7c5029.
- Seconds a 10 s clip, from existing logs (job 092): served default LLdddsss warm 14.90 s (denoise 12.99 s);
  all dense at full resolution warm 20.21 s (denoise 18.27 s). Job 109's clip was cold: 60.0 s, forwards 2-8 2.24 s each.
- Results: `/home/smarton/fasth3/private/hyperflow-default/` (README, record, clip, strip, run log; ledger #6936).
  Scratch `/home/smarton/fasth3/data/t1129` removed, ledger #6935 closed.
- An AI read 5 stills; nobody watched motion or listened.
