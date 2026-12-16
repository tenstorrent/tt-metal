# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from models.demos.deepseek_v3_d_p.tests.v4.dsv41_comparison import FROZEN, Observation, Probe, compare
from models.demos.deepseek_v3_d_p.tests.v4.dsv41_replay import compare_taps, load_taps


def test_timing_evidence(expect_error):
    probe = Probe(
        "weights", "prompt", "input", "native", "8x4 hot", 46080, 51200, "isolated", "chunk_wall_ms", "measured"
    )
    # Frozen probe 9. Synthetic previous and current timings distinguish both deltas and median conventions.
    frozen = Observation(
        FROZEN, "frozen-probes.json#9", probe, [63.9, 63.9, 63.5, 64.1, 63.6, 63.6, 64.1, 64, 63.8, 64.2]
    )
    previous = Observation("before", "before.log", probe, [61, 62] * 5)
    current = Observation("after", "after.log", probe, [63] * 10)
    row = compare(frozen=frozen, previous=previous, current=current)
    assert row["incremental"] == 1
    assert row["cumulative"] == pytest.approx(-0.9)
    assert row["runs"]["previous"]["samples"] == previous.samples
    assert row["runs"]["current"]["source"] == "after.log"

    partial = compare(frozen=frozen, previous=replace(previous, samples=None), current=current)
    assert partial["missing"] == ["previous"]
    assert partial["incremental"] is None and partial["cumulative"] == row["cumulative"]
    empty = compare(frozen=None, previous=previous, current=None)
    assert empty["missing"] == ["frozen", "current"]
    assert empty["incremental"] is empty["cumulative"] is None

    served = replace(probe, metric="serving_wall_ms", boundary="adapter with acks")
    assert replace(frozen, probe=served, samples=[65.3, 65, 64.4, 65, 64.5]).value() == 65
    estimate = replace(current, probe=replace(probe, kind="modeled"), samples=[42])
    assert compare(frozen=None, previous=None, current=estimate)["runs"]["current"]["probe"]["kind"] == "modeled"
    with expect_error(ValueError, "Frozen"):
        compare(frozen=previous, previous=previous, current=current)
    for change in (
        dict(prompt="other"),
        dict(input_id="different replay"),
        dict(start=46081),
        dict(boundary="device"),
        dict(metric="us"),
        dict(kind="modeled"),
    ):
        with expect_error(ValueError, next(iter(change))):
            compare(frozen=frozen, previous=previous, current=replace(current, probe=replace(probe, **change)))
    for change, error in [
        (dict(source=" "), "source"),
        (dict(samples=[1]), "10"),
        (dict(samples=[float("nan")] * 10), "finite"),
    ]:
        with expect_error(ValueError, error):
            compare(frozen=frozen, previous=replace(previous, **change), current=current)


def test_native_replay_drift():
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK for native layer taps")
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    manifest = json.loads((chunk.parent / "manifest.json").read_text())
    offset = int(chunk.name.removeprefix("chunk_")) * manifest["chunk"]
    taps = load_taps(chunk, 2, "experts_out", "shared_out", "mlp_out", start=32, stop=40)
    inputs = hashlib.sha256(taps["experts_out"].numpy().tobytes())
    inputs.update(taps["shared_out"].numpy().tobytes())
    probe = Probe(
        manifest["model"],
        manifest["prompt_sha256"],
        inputs.hexdigest(),
        manifest["content_hash"],
        "CPU native",
        offset + 32,
        offset + 40,
        "L2.mlp_out",
        "relative_linf",
        "measured",
    )
    replay = taps["experts_out"] + taps["shared_out"]

    def observe(revision: str, fault: float) -> Observation:
        # Inject a localized, known error on the same native input, without claiming a Theseus run.
        candidate = replay.clone()
        candidate[-1, 0] += fault * replay[-1].square().mean().sqrt()
        score = compare_taps({"mlp_out": taps["mlp_out"]}, {"mlp_out": candidate})["mlp_out"]
        return Observation(revision, f"{chunk}/layer_02.safetensors + {fault} RMS", probe, [score.linf])

    row = compare(frozen=observe(FROZEN, 0), previous=observe("fault-2", 2), current=observe("fault-1", 1))
    assert row["missing"] == []
    assert row["incremental"] == pytest.approx(-1)
    assert row["cumulative"] == pytest.approx(1)
