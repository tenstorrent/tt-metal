# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf-tournament experiment benches (ttnn/ttnn/operations/g1_matmul/perf_experiments/<slug>/): durable artifacts, not
part of the op's unit suite. Collected only with G1_MATMUL_PERF_EXPERIMENTS=1."""

import os

if not os.environ.get("G1_MATMUL_PERF_EXPERIMENTS"):
    collect_ignore_glob = ["*"]
