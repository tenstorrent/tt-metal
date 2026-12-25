# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Full-depth capacity evidence requires two matching ranks and live d-gen retirement."""

import json
from pathlib import Path

import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.depth_report import full_depth_results
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parents[1] / "fixtures")


def headers(width, users):
    return [
        f"[pp rank {i}/2] stage={i}/2 host_rank=0 mesh=(4, 4) layers=[{26*i}, {26*i+26}) "
        f"is_first={i==0} is_last={i==1} chunk_size=2560 forward_chunks={width} max_seq_len=1064960 "
        f"num_users={users} sp=4 tp=4 sp_axis=0 traced=1"
        for i in (0, 1)
    ]


def call(rank, number, *lanes):
    packed = " chunks=" + ",".join(f"{i}:[{a},{b})" for i, a, b in lanes) if len(lanes) > 1 else ""
    slot, lo, hi = lanes[0]
    return f"[pp rank {rank}] CHUNK_START c={number} compute_start={1.5 + number * 0.25} slot={slot} [{lo},{hi}) provided=0{packed}"


def run(width, users):
    yield from headers(width, users)
    count = 0
    for start in range(0, DEPTH, CHUNK):
        for first in range(0, users, width):
            lanes = [(i, start, min(DEPTH, start + CHUNK)) for i in range(first, first + width)]
            for rank in (0, 1):
                yield call(rank, count, *lanes)
            count += 1


def retirement(width, users, **replace):
    report = dict(
        live=True,
        slots=list(range(users)),
        tokens=users * DEPTH,
        chunks=410 * users,
        forwards=410 * users // width,
        padding=1024 * users,
    )
    return f"Flash F{width} BackendRuntime " + json.dumps(dict(report, **replace))


@pytest.mark.parametrize("width,users", [(1, 16), (4, 16)])
def test_reconnected_full_depth(cfg, width, users, expect_error):
    number = users * 410 // width
    padding = [(0, 0, 0)] * (width - 1)
    lines = list(run(width, users))
    summary = [retirement(width, users)]
    assert not full_depth_results(cfg, lines, [])["retired"]
    lines.append(call(0, number, (0, 0, CHUNK), *padding))
    result = full_depth_results(cfg, lines, summary)
    assert result["retired"] and not result["reconnect_started"]
    assert result["matched_forwards"] == number
    assert result["positions"] == [DEPTH] * users and result["padding"] == 1024 * users
    assert result["chunks"] == result["expected_chunks"] == 410 * users
    assert result["tokens"] == DEPTH * users
    with expect_error(ValueError, "Unexpected reconnect prefix"):
        full_depth_results(cfg, [*lines, call(1, number, (1, 0, CHUNK), *padding)], summary)
    lines.append(call(1, number, (0, 0, CHUNK), *padding))
    assert full_depth_results(cfg, lines, summary)["reconnect_started"]


def test_partial_forward(cfg, expect_error):
    prompt = (0, 0, CHUNK)
    lines = headers(1, 16) + [call(0, 0, prompt), call(0, 1, (1, 0, CHUNK))]
    result = full_depth_results(cfg, [*lines, call(1, 0, prompt)], [retirement(1, 16)])
    assert result["positions"] == [CHUNK] + [0] * 15
    assert not result["retired"] and result["rank_forwards"] == [2, 1]
    with expect_error(ValueError, "Stage disagreement"):
        full_depth_results(cfg, [*lines, call(1, 0, (1, 0, CHUNK))], [])
    with expect_error(ValueError, "Unexpected rank or forward"):
        full_depth_results(cfg, [*lines, lines[-1]], [])
    for slot in [prompt, (1, CHUNK * 2, CHUNK * 3)]:
        with expect_error(ValueError, "invalid prefix"):
            full_depth_results(cfg, [*lines, call(0, 2, slot)], [])


@pytest.mark.parametrize("change", [dict(live=False), dict(slots=[1, 0, 2, 3]), dict(tokens=0), dict(padding=0)])
def test_retirement_contract(cfg, change, expect_error):
    with expect_error(ValueError, "Inconsistent d-gen retirement"):
        full_depth_results(cfg, headers(4, 4), [retirement(4, 4, **change)])


def test_invalid_lanes_and_worker(cfg, expect_error):
    lines = headers(4, 16)
    lanes = [(i, 0, CHUNK) for i in range(4)]
    with expect_error(ValueError, "incorrect first lane"):
        full_depth_results(cfg, [*lines, call(1, 0, *lanes).replace("slot=0", "slot=1")], [])
    with expect_error(ValueError, "a forward holds 4 chunks"):
        full_depth_results(cfg, [*lines, call(1, 0, *lanes[:2])], [])
    with expect_error(ValueError, "Inconsistent d-gen retirement"):
        full_depth_results(cfg, lines, [retirement(4, 16)] * 2)
    for tail in [(0, 0, 0), (3, 0, CHUNK - 1)]:
        with expect_error(ValueError, "incorrect tail"):
            full_depth_results(cfg, [*lines, call(1, 0, *lanes[:3], tail)], [])
    with expect_error(ValueError, "Different full-depth configuration"):
        full_depth_results(cfg, [lines[0], headers(4, 8)[1]], [])
    with expect_error(ValueError, "Expected two Flash stage headers"):
        full_depth_results(cfg, lines[:1], [])


@pytest.mark.parametrize("width", [1, 4])
def test_full_depth_cadence_and_runtime(cfg, width, expect_error):
    users = 4
    lines = list(run(width, users))
    # The reconnect and partial tail do not enter the rate for full forwards.
    padding = [(0, 0, 0)] * (width - 1)
    for rank in (0, 1):
        lines.append(call(rank, 410 * users // width, (0, 0, CHUNK), *padding))
    timer = "Flash runtime full_depth_ns=8000000000"
    result = full_depth_results(cfg, lines, [timer, retirement(width, users)])
    assert result["retired"] and result["runtime_seconds"] == 8
    assert result["runtime_tokens_per_second"] == users * DEPTH / 8
    windows = result["cadence"]
    assert len(windows) == 11
    assert windows[0]["prior_min"] == 0 and windows[0]["prior_max"] == 39 * CHUNK
    assert windows[-1]["prior_min"] == 400 * CHUNK and windows[-1]["prior_max"] == 408 * CHUNK
    assert sum(row["forwards"] for row in windows) == 409 * users // width
    assert sum(row["tokens"] for row in windows) == 409 * CHUNK * users
    assert all(row["tokens_per_second"] == CHUNK * width * 4 for row in windows)
    assert full_depth_results(cfg, lines, [timer])["runtime_seconds"] is None
    for invalid in [[timer, timer], ["Flash runtime full_depth_ns=0"], [timer + "=bad"]]:
        with expect_error(ValueError, "Invalid d-gen full-depth timer"):
            full_depth_results(cfg, lines, invalid)


def test_depth_timing_requires_both_ranks_and_increasing_clock(cfg):
    lines = list(run(1, 4))[:6]
    assert not full_depth_results(cfg, lines[:-1], [])["cadence"]
    assert full_depth_results(cfg, lines, [])["cadence"][0]["tokens"] == CHUNK
    lines[-1] = lines[-1].replace("compute_start=1.75", "compute_start=1.1")
    result = full_depth_results(cfg, lines, [])
    assert not result["cadence"] and result["matched_forwards"] == 2
