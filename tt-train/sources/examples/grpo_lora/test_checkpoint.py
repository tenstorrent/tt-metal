# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host tests for reading a checkpoint's optimizer state. No device."""

import pytest
import torch

from grpo_lora.checkpoint import SETTINGS, factor_names, moments, param_groups

KEYS = [f"layers.0.qkv.lora.{p}.a" for p in ("q", "k", "v")] + ["layers.0.qkv.lora.q.b"]


def slot(step, fill):
    return dict(step=torch.tensor(float(step)), exp_avg=torch.full((2, 2), fill), exp_avg_sq=torch.full((2, 2), fill))


def state(keys=KEYS, step=7, ids=None, names=True, **group):
    ids = list(range(len(keys))) if ids is None else ids
    optimizer = dict(
        state={i: slot(step, float(KEYS.index(key))) for i, key in zip(ids, keys, strict=True)},
        param_groups=[dict(params=ids, **dict(SETTINGS, **group))],
    )
    if names:
        optimizer["param_names"] = dict(zip(ids, keys, strict=True))
    return dict(step=step, weights={k: torch.zeros(2, 2) for k in keys}, optimizer=optimizer)


def test_a_start_state_without_an_optimizer_gets_the_groups_it_would_have_had():
    groups = param_groups(dict(step=0, weights={}), KEYS)
    assert groups[0]["params"] == list(range(len(KEYS)))
    assert {k: groups[0][k] for k in SETTINGS} == SETTINGS


def test_a_restored_factor_keeps_its_own_moments_whatever_order_the_keys_come_in():
    """Same-shaped Q, K and V factors are exactly what a reordered checkpoint would swap."""
    straight = moments(state(), KEYS)
    shuffled = state(keys=[KEYS[i] for i in (2, 0, 3, 1)])
    assert moments(shuffled, KEYS).keys() == straight.keys()
    for key in KEYS:
        for moment in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(moments(shuffled, KEYS)[key][moment], straight[key][moment])


def test_without_a_name_map_the_checkpoint_is_read_in_its_own_order():
    keys = [KEYS[i] for i in (2, 0, 3, 1)]
    read = moments(state(keys=keys, names=False), keys)
    assert [float(read[k]["exp_avg"][0, 0]) for k in keys] == [float(KEYS.index(k)) for k in keys]


def test_a_name_map_that_does_not_cover_the_factors_is_refused():
    broken = state()
    broken["optimizer"]["param_names"][0] = "layers.9.ff.lora.gate.a"
    with pytest.raises(ValueError):
        factor_names(broken, KEYS, broken["optimizer"]["param_groups"])


@pytest.mark.parametrize(
    "broken",
    [
        dict(lr=3.0e-5),
        dict(betas=(0.9, 0.95)),
        dict(weight_decay=0.01),
        dict(eps=1.0e-6),
    ],
)
def test_a_checkpoint_trained_with_other_settings_is_refused(broken):
    with pytest.raises(ValueError):
        param_groups(state(**broken), KEYS)


def test_duplicate_or_missing_optimizer_ids_are_refused():
    with pytest.raises(ValueError):
        param_groups(state(ids=[0, 1, 2, 2]), KEYS)
    with pytest.raises(ValueError):
        param_groups(state(ids=[0, 1, 2]), KEYS)


def test_moments_written_at_another_step_are_refused():
    stale = state()
    stale["optimizer"]["state"][2]["step"] = torch.tensor(3.0)
    with pytest.raises(ValueError):
        moments(stale, KEYS)
