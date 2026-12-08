# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the KV-sharing helpers (tt/mla/kv_sharing.py): which layers own KV, which stage boundaries
carry a KV record and which stages send or take it, for Mistral Large 4's schedule (layers 39, 43, ..., 71 attend to
layer 35) and for models without a schedule.

The expected stage roles are written out by hand for each split rather than recomputed with the helpers' rule.
"""

import types

import pytest

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla import kv_sharing

ML4 = mistral_large_4_hf_config()
CONSUMERS = [39, 43, 47, 51, 55, 59, 63, 67, 71]
SOURCE = 35


def _stages(counts):
    first, out = 0, []
    for count in counts:
        out.append((first, count))
        first += count
    assert first == 72
    return out


def _roles(config, counts):
    """Per stage: (takes a record, hands one on)."""
    return [
        (kv_sharing.receives_kv_record(config, first), kv_sharing.forwards_kv_record(config, first, count))
        for first, count in _stages(counts)
    ]


def test_ml4_owners_and_sources():
    assert [layer for layer in range(72) if not kv_sharing.owns_kv(ML4, layer)] == CONSUMERS
    assert all(kv_sharing.kv_source(ML4, layer) == SOURCE for layer in CONSUMERS)
    assert kv_sharing.kv_source(ML4, SOURCE) == SOURCE and kv_sharing.owns_kv(ML4, SOURCE)
    assert kv_sharing.kv_record_sources(ML4) == {SOURCE}


@pytest.mark.parametrize(
    "boundary, crossing",
    [(35, None), (36, SOURCE), (39, SOURCE), (40, SOURCE), (71, SOURCE), (72, None), (1, None)],
    ids=lambda v: str(v),
)
def test_ml4_boundary_kv_source(boundary, crossing):
    # The record crosses every cut between the source (35) and its last consumer (71), never one outside it.
    assert kv_sharing.boundary_kv_source(ML4, boundary) == crossing


@pytest.mark.parametrize(
    "counts, roles",
    [
        pytest.param(
            [9] * 8,
            # 0-8 9-17 18-26 27-35(source) 36-44(39,43) 45-53 54-62 63-71
            [(False, False)] * 3 + [(False, True), (True, True), (True, True), (True, True), (True, False)],
            id="default-8x9",
        ),
        pytest.param(
            [10, 10, 10, 6, 9, 9, 9, 9],
            # 0-9 10-19 20-29 30-35(source last) 36-44 45-53 54-62 63-71
            [(False, False)] * 3 + [(False, True), (True, True), (True, True), (True, True), (True, False)],
            id="uneven",
        ),
        pytest.param(
            [12, 12, 16, 32],
            # 0-11 12-23 24-39(source and consumer 39) 40-71
            [(False, False), (False, False), (False, True), (True, False)],
            id="same-stage-source-and-a-consumer",
        ),
        pytest.param(
            [37, 35],
            # 0-36(source, no consumer) 37-71(every consumer)
            [(False, True), (True, False)],
            id="source-not-last-of-its-stage",
        ),
        pytest.param(
            [36, 36],
            # One Galaxy's two tray halves: 0-35(source last) 36-71(every consumer)
            [(False, True), (True, False)],
            id="one-galaxy-2x36",
        ),
        pytest.param([72], [(False, False)], id="undivided"),
        pytest.param(
            [36, 4, 32],
            # 0-35(source last) 36-39(consumer 39) 40-71
            [(False, True), (True, True), (True, False)],
            id="consumer-stage-in-the-middle",
        ),
    ],
)
def test_ml4_stage_roles(counts, roles):
    assert _roles(ML4, counts) == roles


def test_a_stage_with_no_consumer_still_passes_the_record_on():
    # Stage 40-42 holds no consumer (39 and 43 are on its neighbours) and still takes and hands on the record.
    assert kv_sharing.receives_kv_record(ML4, 40) and kv_sharing.forwards_kv_record(ML4, 40, 3)
    assert not any(not kv_sharing.owns_kv(ML4, layer) for layer in range(40, 43))


def test_models_without_a_schedule_share_nothing():
    for config in (glm_5_3_hf_config(), types.SimpleNamespace()):
        assert kv_sharing.kv_record_sources(config) == frozenset()
        for first, count in ((0, 9), (27, 9), (63, 9)):
            assert kv_sharing.owns_kv(config, first) and kv_sharing.kv_source(config, first) == first
            assert not kv_sharing.receives_kv_record(config, first)
            assert not kv_sharing.forwards_kv_record(config, first, count)


def test_a_second_source_is_refused(expect_error):
    # Layers 2 and 3 attend to layers 0 and 1: the model tracks one live record, so two sources cannot run.
    config = types.SimpleNamespace(kv_source_layers=[0, 1, 0, 1], num_hidden_layers=4)
    assert kv_sharing.kv_record_sources(config) == {0, 1}
    with expect_error(ValueError, r"layers \[0, 1\] are each attended to; prefill relays one KV source"):
        kv_sharing.check_kv_schedule(config)
