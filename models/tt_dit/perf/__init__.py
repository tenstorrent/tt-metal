# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Model perf harness: run a perf spec, measure every metric, check its bounds.

The design is the "Perf specs: tt-dit perf and accuracy harness" doc. The pieces:

- `spec`: `ReferenceFreeModelPerfSpec`, `ReferenceBasedModelPerfSpec` and their JSON loading.
- `bounds`: checking metric values against a `perf_spec`, and proposing baselines.
- `metrics`: reference-free metrics on one output, comparison metrics on two.
- `cache`: the reference output cache.
- `machine`: detecting the machine and checking it against a `machine_spec`.
- `runner`: the `Runner` interface and the registry from (model, component) to a runner.
- `runners`: per-model runners, one module per model (`runners/wan2_2.py`).
- `harness`: `run()`, which ties them together. `models/tt_dit/tools/model_perf.py` is its command line.

Nothing here imports ttnn at module import time, so specs can be loaded and checked on any host.
"""
