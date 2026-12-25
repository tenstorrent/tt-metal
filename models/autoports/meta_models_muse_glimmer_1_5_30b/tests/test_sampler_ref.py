# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The sampling rule (tt/sampling_ref.py) against exact arithmetic: same distribution, correct hash, good draws."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_s = importlib.util.spec_from_file_location("sampling_ref", Path(__file__).parents[1] / "tt/sampling_ref.py")
ref = importlib.util.module_from_spec(_s)
__import__("sys").modules["sampling_ref"] = ref
_s.loader.exec_module(ref)


def exact(values, temperature, top_k, top_p, softcap):
    v = np.asarray(values, np.float64)
    if softcap:
        v = softcap[1] * np.tanh(v * softcap[0] / softcap[1])
    v = v[:top_k] / temperature
    w = np.exp(v - v[0])
    p = w / w.sum()
    keep = np.concatenate([[True], np.cumsum(p)[:-1] < top_p])
    p = p * keep
    return p / p.sum()


def test_philox_known_answers():
    # Random123 kat_vectors, philox4x32 10
    assert ref.philox((0, 0, 0, 0), (0, 0)) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    f = 0xFFFFFFFF
    assert ref.philox((f, f, f, f), (f, f)) == (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)
    assert ref.philox((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0)) == (
        0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)  # fmt: skip


@pytest.mark.parametrize("softcap", [None, ref.SOFTCAP])
@pytest.mark.parametrize("temperature,top_k,top_p", [(1.0, 64, 0.95), (1.0, 64, 1.0), (0.1, 64, 0.95), (2.0, 7, 0.5),
                                                     (0.7, 40, 0.01), (0.02, 64, 1.0)])  # fmt: skip
def test_weights_match_softmax(temperature, top_k, top_p, softcap):
    rng = np.random.default_rng(0)
    for spread in (0.01, 1, 8, 40):
        top = rng.uniform(-60, 120)
        v = np.sort(top - rng.gamma(2, spread, 64))[::-1].astype(np.float32)
        w = np.array(ref.weights(v, ref.RowParams.make(temperature, top_k, top_p, 0, softcap), softcap), float)
        p = exact(v, temperature, top_k, top_p, softcap)
        q = np.zeros(top_k)
        q[: len(w)] = w / w.sum()
        # A candidate wrongly kept or cut shows as its whole probability.
        assert np.abs(p - q).max() < 2e-5


def test_draws_follow_the_weights():
    v = np.array([3, 2.5, 2, 1, 0], np.float32)
    par = ref.RowParams.make(1.0, 5, 1.0, 1234567890123, None)
    w = ref.weights(v, par, None)
    n = 20000
    got = np.bincount([ref.draw(w, ref.uniform(par.seed, i)) for i in range(n)], minlength=5)
    want = exact(v, 1.0, 5, 1.0, None) * n
    assert ((got - want) ** 2 / want).sum() < 18.5  # chi-square, 4 degrees of freedom, p = 0.001


def test_seeds_and_greedy():
    x = np.random.default_rng(1).normal(size=ref.VOCAB).astype(np.float32)
    x[[5, 9]] = 50
    assert ref.sample(x, ref.RowParams.make(0.0), 3) == 5
    big = [0, 1, -1, 2**24 + 1, 2**24 + 2, 2**63 - 1, -(2**63)]
    assert len({ref.uniform(s, 7) for s in big}) == len(big)
    assert len({ref.uniform(42, i) for i in range(1000)}) == 1000
    with pytest.raises(ValueError):
        ref.RowParams.make(1.0, 65)
