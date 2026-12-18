# Hours record (agent-hours; est = estimate before, act = actual)
| item | start UTC | end UTC | est h | act h | notes |
|---|---|---|---|---|---|
| setup, host check, read reference code | 04:46 | 05:05 | 0.3 | 0.3 | |
| decode design, HC-mix fused stage (first fused program) | 05:05 | 05:27 | 1.0 | 0.4 | 3 device runs to debug |
| subagents: serving stand-in / eval harness (parallel) | 04:49 | 05:24 | 1.0 / 1.0 | 0.6 / 0.5 | |
| fused GDN core stage | 05:28 | 06:40 | 1.5 | 1.2 | 2 device runs |
| 2-chip in-kernel all-reduce (tile + row-compact) | 06:40 | 07:58 | 1.0 | 1.3 | 4 hangs: sem race, slot size, arg offset |
| fused GDN layer attention half (correct + first speed passes) | 08:00 | 10:05 | 3.0 | 2.1 | 9 device runs; 2 hangs (go/ss deadlock, AR sem reset race) |
