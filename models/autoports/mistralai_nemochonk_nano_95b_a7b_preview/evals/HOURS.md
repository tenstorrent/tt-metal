# Hours (eval harness setup)
Started 2026-12-18 02:26 UTC; scripts, dry runs and docs done by ~02:50 UTC (about 0.4 agent-hours of work, plus background docker pulls).
Docker Hub anonymous rate limit (429) stopped the SWE image pre-pull at 69 of 101 images; `evaldata/pull_missing.sh` keeps retrying (one at a time, 10 min back-off).

## Agentic evals (Terminal-Bench 4.1, Terminal-Bench-Science; scoping of the other card benchmarks), 2026-12-19
Estimated 1.5 agent-hours: Harbor phases for TB 4.1 with Vibe, stub dry run, image pre-pull, survey of the other benchmarks.
Actual: about 1.0 agent-hours, 17:58-19:00 UTC. The work changed course after 10 min: the host firewall (tk-evals-block)
blocks container-to-host traffic, so Vibe cannot be used. That added a host-side mini-swe-agent Harbor agent
(about 0.3 h); it is also AA's Intelligence Index harness. Background work not counted: the TB 4.1 image pre-pull
(157 images, about 2 h under the Docker Hub limit) and the TB-Science PoC image builds (a few minutes).
