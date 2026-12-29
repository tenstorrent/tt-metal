# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free tests: what detection picks, and that a session whose architecture is not the
hardware's does not start."""

import pytest
from helpers import chip_architecture as arch_module
from helpers import llk_pytest_plugin as plugin
from helpers.chip_architecture import ChipArchitecture
from helpers.test_config import TestConfig


@pytest.fixture
def detecting(monkeypatch):
    """Detection on a host with the given card and simulator descriptor, with or without the flag."""

    def configure(*, card=None, descriptor=None, run_simulator=False):
        monkeypatch.setattr(arch_module, "pcie_architecture", lambda: card)
        monkeypatch.setattr(arch_module, "simulator_architecture", lambda: descriptor)
        monkeypatch.setattr(
            arch_module,
            "cli_flag_given",
            lambda flag: flag == "--run-simulator" and run_simulator,
        )

    return configure


def test_run_simulator_takes_the_descriptor(detecting):
    """The card is there, but the flag says the kernels run on the simulator."""
    detecting(
        card=ChipArchitecture.BLACKHOLE,
        descriptor=ChipArchitecture.QUASAR,
        run_simulator=True,
    )
    assert arch_module._detect_chip_architecture() == ChipArchitecture.QUASAR


def test_run_simulator_without_a_descriptor(detecting):
    """Falling back to the card here would compile for blackhole and run on the simulator."""
    detecting(card=ChipArchitecture.BLACKHOLE, run_simulator=True)
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        RuntimeError
    ) as error:
        arch_module._detect_chip_architecture()
    assert "--run-simulator" in str(error.value)
    assert "CHIP_ARCH" in str(error.value)


def test_the_card_wins_without_the_flag(detecting):
    """A simulator env var left over from an earlier run does not retarget a silicon session."""
    detecting(card=ChipArchitecture.BLACKHOLE, descriptor=ChipArchitecture.QUASAR)
    assert arch_module._detect_chip_architecture() == ChipArchitecture.BLACKHOLE


def test_the_descriptor_answers_on_a_cardless_host(detecting):
    """A compile-only step for a simulator, on a host with no card."""
    detecting(descriptor=ChipArchitecture.QUASAR)
    assert arch_module._detect_chip_architecture() == ChipArchitecture.QUASAR


def test_nothing_to_detect(detecting):
    detecting()
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        RuntimeError
    ) as error:
        arch_module._detect_chip_architecture()
    assert "Set CHIP_ARCH" in str(error.value)


@pytest.fixture
def targeting_blackhole(monkeypatch):
    """A session on Blackhole; the test says what the card and the descriptor are."""

    def configure(*, card=None, descriptor=None, run_simulator=False, detected=True):
        monkeypatch.setattr(
            TestConfig, "CHIP_ARCH", ChipArchitecture.BLACKHOLE, raising=False
        )
        monkeypatch.setattr(TestConfig.TEST_TARGET, "run_simulator", run_simulator)
        monkeypatch.setattr(plugin, "pcie_architecture", lambda: card)
        monkeypatch.setattr(plugin, "simulator_architecture", lambda: descriptor)
        monkeypatch.setattr(plugin, "chip_architecture_detected", lambda: detected)
        monkeypatch.setattr(plugin, "simulator_path", lambda: "/sim/libttsim.so")

    return configure


def test_card_agrees(targeting_blackhole):
    targeting_blackhole(card=ChipArchitecture.BLACKHOLE)
    plugin._verify_chip_architecture()


def test_no_hardware_to_disagree(targeting_blackhole):
    """CHIP_ARCH is the only answer on a cardless host: the hardware-free suites run this way."""
    targeting_blackhole(card=None)
    plugin._verify_chip_architecture()


def test_against_the_card(targeting_blackhole):
    targeting_blackhole(card=ChipArchitecture.WORMHOLE)
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        pytest.UsageError
    ) as error:
        plugin._verify_chip_architecture()
    assert "the card this harness runs on is wormhole" in str(error.value)
    assert "Set CHIP_ARCH=wormhole" in str(error.value)


def test_against_the_descriptor(targeting_blackhole):
    """--run-simulator reached pytest, but the arch was settled before it was visible."""
    targeting_blackhole(descriptor=ChipArchitecture.QUASAR, run_simulator=True)
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        pytest.UsageError
    ) as error:
        plugin._verify_chip_architecture()
    assert "soc_descriptor.yaml is quasar" in str(error.value)
    assert "Set CHIP_ARCH=quasar" in str(error.value)


def test_simulator_session_without_a_descriptor(targeting_blackhole):
    """--run-simulator came from the ini file, too late to be detected: the card answered instead."""
    targeting_blackhole(card=ChipArchitecture.BLACKHOLE, run_simulator=True)
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        pytest.UsageError
    ) as error:
        plugin._verify_chip_architecture()
    assert "--run-simulator" in str(error.value)


def test_chip_arch_names_a_descriptorless_simulator(targeting_blackhole):
    """A ttsim Blackhole image ships no descriptor; CHIP_ARCH is how UMD's answer gets here."""
    targeting_blackhole(run_simulator=True, detected=False)
    plugin._verify_chip_architecture()
