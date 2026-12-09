# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gate a VBench bundle on the device, and check every clip's device scores against the CPU's.

    python3 -m models.tt_dit.vbench_tt.cross_check --bundle DIR

Scores the bundle twice: with its manifest's scorer (VBench on the CPU) and with the device port. Fails
if any clip's device score is further from its CPU score than ``SCORE_TOLERANCE``, or if the device
scores miss the bundle's gate. This is for configurations where the device scores have not been
validated yet, such as 720p renders on a Galaxy. Once they have, score on the device alone:

    python3 -m models.tt_dit.utils.vbench_bundle evaluate --bundle DIR \\
        --scorer models.tt_dit.vbench_tt.scorer:score_clip --scorer-kwargs '{"backend": "tt"}'
"""

from __future__ import annotations

import argparse
import time

from models.tt_dit.utils.vbench_bundle import aggregate, score_bundle
from models.tt_dit.vbench_tt.scorer import SCORE_TOLERANCE, close_scorer

TT_SCORER = "models.tt_dit.vbench_tt.scorer:score_clip"


def cross_check(bundle):
    """Return the device scores' per-prompt means; raise if they miss the gate or disagree with the CPU."""
    start = time.perf_counter()
    _, reference = score_bundle(bundle)
    cpu_s = time.perf_counter() - start
    start = time.perf_counter()
    try:
        manifest, scores = score_bundle(bundle, scorer=TT_SCORER, scorer_kwargs={"backend": "tt"})
    finally:
        close_scorer("tt")
    tt_s = time.perf_counter() - start
    print(f"VBench cross-check: CPU {cpu_s:.0f} s, device {tt_s:.0f} s (including model load and compile)")

    disagreements = []
    for clip in sorted(reference):
        for metric, ref in reference[clip].items():
            score, tolerance = scores[clip][metric], SCORE_TOLERANCE[metric]
            diff = abs(score - ref)
            within = diff <= tolerance  # False for NaN too
            line = (
                f"prompt {clip[0]} seed {clip[1]} {metric:24} cpu {ref:9.5f} tt {score:9.5f} "
                f"|diff| {diff:.5f} (tolerance {tolerance})"
            )
            print(line if within else line + "  OUT OF TOLERANCE")
            if not within:
                disagreements.append(line)

    gate_failure = None
    try:
        means = aggregate(manifest, scores)
    except AssertionError as error:
        gate_failure = str(error)
    problems = []
    if disagreements:
        problems.append("Device scores outside tolerance of the CPU's:\n" + "\n".join(disagreements))
    if gate_failure:
        problems.append("Device scores miss the gate:\n" + gate_failure)
    if problems:
        raise AssertionError("\n\n".join(problems))
    return means


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True)
    cross_check(parser.parse_args().bundle)
