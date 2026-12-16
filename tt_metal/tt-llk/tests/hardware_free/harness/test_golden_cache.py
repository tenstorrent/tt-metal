# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free tests: the golden cache behind ``--stimuli-only`` and ``--use-stimuli``."""

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_cache import GeneratorProxy, ProxyMode, through_cache
from helpers.stimuli_config import StimuliConfig

TEST_ID = "quasar/test_matmul_quasar.py::test_matmul[some-variant] (call)"


@pytest.fixture
def cache(monkeypatch, tmp_path):
    """Cache state as ``setup_mode`` leaves it, for one test, restored afterwards."""
    monkeypatch.setenv("PYTEST_CURRENT_TEST", TEST_ID)
    monkeypatch.setattr(GeneratorProxy, "STIMULI_CACHE_ROOT", tmp_path, raising=False)
    monkeypatch.setattr(StimuliConfig, "STIMULI_CACHE_ROOT", tmp_path, raising=False)
    monkeypatch.setattr(GeneratorProxy, "TEMP_RESULT", None)
    monkeypatch.setattr(GeneratorProxy, "MODE", None)

    def set_mode(mode):
        monkeypatch.setattr(GeneratorProxy, "MODE", mode)

    return set_mode


def never_called():
    raise AssertionError("a loaded golden must not be computed")


def test_with_no_mode_the_golden_is_computed_and_not_kept(cache):
    assert through_cache(lambda: torch.ones(2)).tolist() == [1.0, 1.0]
    assert GeneratorProxy.TEMP_RESULT is None


def test_a_golden_saved_by_stimuli_only_is_loaded_by_use_stimuli(cache):
    """The real round trip: computed and kept, written by ``save_to_cache``, read back."""
    golden = torch.arange(6, dtype=torch.float32)
    cache(ProxyMode.CACHE_GOLDEN)
    assert torch.equal(through_cache(lambda: golden), golden)
    assert GeneratorProxy.TEMP_RESULT is golden

    # A heavyweight golden packs its stimuli to L1 bytes, so the cache holds bytes too.
    stimuli = StimuliConfig(
        b"\x01\x02",
        DataFormat.Int8,
        b"\x03\x04",
        DataFormat.Int8,
        DataFormat.Int32,
        tile_count_B=1,
    )
    stimuli.save_to_cache()

    cache(ProxyMode.LOAD_GOLDEN)
    assert torch.equal(through_cache(never_called), golden)
    stimuli.load_from_cache()
    assert (stimuli.buffer_A, stimuli.buffer_B) == (b"\x01\x02", b"\x03\x04")


def test_fused_tests_compute_their_golden_in_every_mode(cache, monkeypatch):
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_fused.py::test_fused[x] (call)")
    cache(ProxyMode.LOAD_GOLDEN)
    assert through_cache(lambda: torch.zeros(1)).tolist() == [0.0]


class _Golden:
    scale = 3

    def __call__(self, x):
        return x * self.scale

    def transpose(self, x):
        return x.T


def test_the_proxy_sends_calls_and_methods_through_the_cache(cache):
    proxy = GeneratorProxy(_Golden())
    x = torch.ones(2, 2)

    cache(ProxyMode.CACHE_GOLDEN)
    assert torch.equal(proxy(x), x * 3)
    assert torch.equal(GeneratorProxy.TEMP_RESULT, x * 3)
    assert torch.equal(proxy.transpose(x), x)
    assert proxy.scale == 3


def test_a_cache_folder_given_as_a_string_still_round_trips(cache, tmp_path):
    """``--stimuli-only DIR`` passes DIR as a str, which once broke every save."""
    cache(ProxyMode.CACHE_GOLDEN)
    StimuliConfig.initialize_cache(str(tmp_path / "given"))
    through_cache(lambda: torch.ones(1))
    StimuliConfig(
        b"\x01",
        DataFormat.Int8,
        b"\x02",
        DataFormat.Int8,
        DataFormat.Int32,
        tile_count_B=1,
    ).save_to_cache()

    cache(ProxyMode.LOAD_GOLDEN)
    assert through_cache(never_called).tolist() == [1.0]
