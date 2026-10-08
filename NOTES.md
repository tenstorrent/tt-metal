# t275 notes (R2c: profile det stages 2-4)

Base: t48 747bc0612f1 (S1_SPLIT + A2A default). Work branch ttp/t275-work = origin/t48.
blx01: overlay /var/tmp/fasth3/t275/src/747bc0612f1, drivers /var/tmp/fasth3/t275/drv (run275.sh, prof275.py,
decode261.py, cmp241.py), build t272/b @cae4b52657d (ENABLE_TRACY=ON).

## Job 027 (profile), submitted 2026-10-08 11:48:02 UTC, -t 600
- arm tree: decode261.py PROFILE=1 (deep timing tree) -> out_P/stage_tree_tree.txt
- arm dev: python -m tracy -r -p -o out_P/devprof prof275.py (det-only, DET_START/DET_END signposts)
- log: /var/tmp/fasth3/t275/out_P/run.log ; broker log /var/log/tt-device-broker/2026-10-08_114802_027.log
Next: read the trees/CSV, per-op breakdown of stages 2-4, rank levers.
