# t275 notes (R2c: profile det stages 2-4)

Base: t48 747bc0612f1 (S1_SPLIT + A2A default). Work branch ttp/t275-work = origin/t48.
blx01: overlay /var/tmp/fasth3/t275/src/747bc0612f1, drivers /var/tmp/fasth3/t275/drv (run275.sh, prof275.py,
decode261.py, cmp241.py), build t272/b @cae4b52657d (ENABLE_TRACY=ON).

## Job 027 (profile), submitted 2026-10-08 11:48:02 UTC, -t 600
- arm tree: decode261.py PROFILE=1 (deep timing tree) -> out_P/stage_tree_tree.txt
- arm dev: python -m tracy -r -p -o out_P/devprof prof275.py (det-only, DET_START/DET_END signposts)
- log: /var/tmp/fasth3/t275/out_P/run.log ; broker log /var/log/tt-device-broker/2026-10-08_114802_027.log
Next: read the trees/CSV, per-op breakdown of stages 2-4, rank levers.

## Drop log
- 2026-10-08 11:48:24 UTC, blx01, broker job 027 (smarton, t275 det profile): chips 16-23 (one tray) left the PCIe bus. The broker killed 027 after 22 s, so there is no data. Bridge resets 029/030 failed. Broker hold 028 and its own galaxy recovery (job 031) were still running at 11:50:54 UTC.

## Next step
When blx01 is ready (hold 028 ended, no broker/health/fabric job running), resubmit the same prof job to a fresh output dir:
  ttp lock blx01-device -- ssh blx01 "tt-device-mcp run-bg \"bash /var/tmp/fasth3/t275/drv/run275.sh 747bc0612f1 prof /var/tmp/fasth3/t275/out_P2\" -w /var/tmp/fasth3/t275 -e /var/tmp/fasth3/t275/drv/env.yaml -t 600"
Then hand off waiting on `! ssh blx01 tt-device-mcp status -j <ID> | grep -qiE 'running|queued'`.
