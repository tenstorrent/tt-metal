# Hours (eval harness setup)
Started 2026-12-18 02:26 UTC; scripts, dry runs and docs done by ~02:50 UTC (about 0.4 agent-hours of work, plus background docker pulls).
Docker Hub anonymous rate limit (429) stopped the SWE image pre-pull at 69 of 101 images; `evaldata/pull_missing.sh` keeps retrying (one at a time, 10 min back-off).
