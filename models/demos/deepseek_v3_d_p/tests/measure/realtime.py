# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Measure the critical-path chip of each completed device dispatch."""

import statistics

from loguru import logger

from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program


def dispatch_median_ns(mesh, run, kernel, *, batch_size=1, batches=1):
    # Profile warmup in the same callback as the first measured dispatch. A device
    # synchronize alone does not drain the asynchronous realtime record receiver.
    warmup_count = 1

    def run_batch():
        for _ in range(warmup_count + batch_size):
            run()

    samples = []
    for _ in range(batches):
        _, records = profile_realtime_program(mesh, run_batch, collect_all=True)
        per_dispatch = {}
        for record in records:
            if any(kernel in name for name in record["kernel_sources"]):
                chips = per_dispatch.setdefault(record["runtime_id"], {})
                assert record["chip_id"] not in chips
                chips[record["chip_id"]] = record["duration_ns"]
        assert len(per_dispatch) == warmup_count + batch_size, (kernel, list(per_dispatch))
        for runtime_id in sorted(per_dispatch)[warmup_count:]:
            chips = per_dispatch[runtime_id]
            assert len(chips) == mesh.get_num_devices(), (kernel, chips)
            samples.append(max(chips.values()))
        warmup_count = 0
    logger.info("{} max-chip dispatch times (ns): {}", kernel, samples)
    return statistics.median(samples)
