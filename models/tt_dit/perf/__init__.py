# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Model perf harness: run a perf spec, measure every metric, check its bounds.

The design is the "Perf specs: tt-dit perf and accuracy harness" doc. The pieces:

- `spec`: `ReferenceFreeModelPerfSpec`, `ReferenceBasedModelPerfSpec` and their JSON loading.
- `bounds`: checking metric values against a `perf_spec`, and proposing baselines.
- `metrics`: reference-free metrics on one output, comparison metrics on two.
- `cache`: the reference output cache.
- `machine`: detecting the machine and checking it against a `machine_spec`.
- `runners`: per-model code that builds and runs a pipeline or component.
- `harness`: `run()`, which ties them together. `models/tt_dit/model_perf.py` is its command line.

Nothing here imports ttnn at module import time, so specs can be loaded and checked on any host.
"""
