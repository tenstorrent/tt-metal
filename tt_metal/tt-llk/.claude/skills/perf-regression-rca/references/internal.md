# Internal material

Hardware internals stay behind their own access control. Read them when you can; when a source
is closed to you, say which check you could not run and continue with the public signatures.

| Source | Holds | Access |
|---|---|---|
| Confluence 3001352227, "Wormhole LLK perf instability: mechanisms, triggers and fixes" | WH and BH mechanisms by ID, waveforms, hardware references, repro branches, simulator notes | Tenstorrent Confluence |
| Confluence 3053289504 | Blackhole simulator root-cause write-up | Tenstorrent Confluence |
| Private overlay: `$LLK_PERF_RCA_PRIVATE` (default `~/llk-perf-rca`) | Case files, simulator setup and scripts, signal lists | Owner's machine |
| Hardware source trees | Named in the Confluence pages | Internal machines only |

## Public output

Everything written to a PR, an issue or this repository is public. The files of this skill
point to the internal sources above but hold none of their content. It may contain ISA
instruction names, LLK function and test names, cycle numbers and CI links. It contains no
hardware source names, signal names, internal paths, host names or simulator setup, and no
microarchitecture detail taken from the internal pages. Say "a cycle-exact Blackhole
simulation that matches the CI card" and describe the mechanism by the instructions and threads
involved. `scripts/public_lint.py` enforces the mechanical part of this rule.
