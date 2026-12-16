# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import functools
import os
import shlex
import sys
from enum import Enum
from pathlib import Path

from .target_config import simulator_path


class ChipArchitecture(Enum):
    BLACKHOLE = "blackhole"
    WORMHOLE = "wormhole"
    QUASAR = "quasar"

    def __str__(self):
        return self.value

    @classmethod
    def _get_string_to_enum_map(cls):
        if not hasattr(cls, "_cached_string_map"):
            cls._cached_string_map = {
                "blackhole": cls.BLACKHOLE,
                "quasar": cls.QUASAR,
                "wormhole": cls.WORMHOLE,
                "wormhole_b0": cls.WORMHOLE,
            }
        return cls._cached_string_map

    @classmethod
    def from_string(cls, arch_str):
        arch_lower = arch_str.lower()
        enum_value = cls._get_string_to_enum_map().get(arch_lower)
        if enum_value is None:
            raise ValueError(f"Unknown architecture: {arch_str}")
        return enum_value

    @classmethod
    def from_umd_arch(cls, umd_arch):
        """Map a tt_umd.ARCH from a PCIe device. Descriptor arch_name strings use from_string."""
        import tt_umd

        enum_value = {
            tt_umd.ARCH.WORMHOLE_B0: cls.WORMHOLE,
            tt_umd.ARCH.BLACKHOLE: cls.BLACKHOLE,
            tt_umd.ARCH.QUASAR: cls.QUASAR,
        }.get(umd_arch)
        if enum_value is None:
            raise ValueError(f"Unsupported UMD architecture: {umd_arch}")
        return enum_value


# Other spellings tt-metal accepts for TT_METAL_QUASAR_VARIANT. Empty means the base Quasar part.
QUASAR_VARIANT_ALIASES = {
    "quasar": "",
    "2.0.0": "",
    "2.0.1": "horizon",
    "2.0.2": "trinity",
}


def quasar_variant():
    raw = os.getenv("TT_METAL_QUASAR_VARIANT", "").strip().lower()
    variant = QUASAR_VARIANT_ALIASES.get(raw, raw)
    # The LLK tree is LLK_HOME; this checkout only when that is not set yet.
    llk_home = os.environ.get("LLK_HOME") or Path(__file__).resolve().parents[3]
    arch_root = Path(llk_home) / "tt_llk_quasar" / "arch"
    if variant and not (arch_root / variant).is_dir():
        known = (
            sorted(p.name for p in arch_root.iterdir() if p.is_dir())
            if arch_root.is_dir()
            else []
        )
        raise ValueError(
            f"TT_METAL_QUASAR_VARIANT={raw!r} has no directory under {arch_root}; known variants: {known}"
        )
    return variant


def is_4row_arch():
    return quasar_variant() == "trinity"


_cached_chip_architecture = None
# Whether detection chose the architecture rather than CHIP_ARCH naming it. The plugin needs the
# difference where there is nothing to detect: a simulator with no descriptor can only be named.
_chip_architecture_detected = False


def cli_flag_given(flag):
    """Whether a pytest flag is on the command line or in PYTEST_ADDOPTS.

    For code that runs at import, before pytest has parsed its options. Flags that only come from
    the ini file's addopts are not seen here; pytest_configure checks the parsed options.
    """
    return flag in sys.argv or flag in shlex.split(os.environ.get("PYTEST_ADDOPTS", ""))


@functools.cache
def simulator_architecture():
    """Read arch_name from the soc_descriptor.yaml UMD loads for the simulator, if one is configured.

    The RTL simulator path is a directory holding the descriptor; for ttsim it sits next to the .so.
    """
    sim_path = simulator_path()
    if not sim_path:
        return None
    sim_path = Path(sim_path).expanduser()
    soc_descriptor = (
        sim_path if sim_path.is_dir() else sim_path.parent
    ) / "soc_descriptor.yaml"
    if not soc_descriptor.is_file():
        return None

    import yaml

    with open(soc_descriptor) as f:
        loaded = yaml.safe_load(f)
    arch_name = loaded.get("arch_name") if isinstance(loaded, dict) else None
    if not isinstance(arch_name, str):
        raise RuntimeError(
            f"{soc_descriptor} has no arch_name string (got {arch_name!r})"
        )
    try:
        return ChipArchitecture.from_string(arch_name)
    except ValueError as exc:
        raise RuntimeError(
            f"{soc_descriptor} has unknown arch_name {arch_name!r}"
        ) from exc


def no_simulator_architecture_error():
    """Why ``--run-simulator`` has no architecture to read.

    An RTL simulator declares its architecture only in its descriptor. A ttsim .so of Wormhole or
    Blackhole may ship none, and UMD then reads the architecture out of the image itself; this
    cannot, so such an image needs ``CHIP_ARCH``. Either way the card is the wrong answer: it would
    compile for the card in this host and run those kernels on the simulator.
    """
    sim_path = simulator_path()
    missing = (
        f"no soc_descriptor.yaml for {sim_path}"
        if sim_path
        else "neither TT_METAL_SIMULATOR nor TT_UMD_SIMULATOR_PATH is set"
    )
    return (
        f"--run-simulator, but {missing}. The descriptor sits in the RTL simulator's directory or "
        "next to the ttsim .so; a ttsim image that ships none needs CHIP_ARCH "
        "(wormhole / blackhole / quasar)."
    )


@functools.cache
def pcie_architecture():
    """Arch of UMD logical device 0, the card the harness runs on, or None on a cardless host.

    ``enumerate_devices()`` is BDF order and honors ``TT_VISIBLE_DEVICES``, so index 0 is
    exalens device 0. That is not the lowest ``/dev/tenstorrent/N``. Reading the arch opens
    that device and issues GET_DEVICE_INFO; it does not initialize the chip or start tt-exalens.
    Cached because the plugin asks again, to check the session against the card it will run on.
    """
    import tt_umd

    device = None
    try:
        device_ids = tt_umd.PCIDevice.enumerate_devices()
        if not device_ids:
            return None
        device = f"/dev/tenstorrent/{device_ids[0]}"
        umd_arch = tt_umd.PCIDevice.read_device_info(device).get_arch()
    except Exception as exc:
        # A card in reset, or one this user cannot open, fails here rather than enumerating away.
        raise RuntimeError(
            f"Could not read the architecture of {device or 'the cards in this host'}: {exc}. "
            "Set CHIP_ARCH (wormhole / blackhole / quasar) to name it without the probe."
        ) from exc
    return ChipArchitecture.from_umd_arch(umd_arch)


def _detect_chip_architecture():
    """The architecture of what is in front of us."""
    # Unlike the plugin's simulator gate this keeps ``--compile-producer``, so a producer on a card
    # host compiles for the simulator. Workers inherit the CHIP_ARCH the controller writes back.
    if cli_flag_given("--run-simulator"):
        if arch := simulator_architecture():
            return arch
        raise RuntimeError(no_simulator_architecture_error())
    # Silicon first, so a stray simulator env var does not override the card in the machine.
    if arch := pcie_architecture():
        return arch
    if arch := simulator_architecture():
        return arch
    raise RuntimeError(
        "Could not detect the chip architecture: no Tenstorrent PCIe device and no simulator "
        "soc_descriptor.yaml. Set CHIP_ARCH (wormhole / blackhole / quasar)."
    )


def get_chip_architecture():
    """The architecture this session targets.

    ``CHIP_ARCH`` still wins, because the hardware-free suites and the cross-arch host tools pick
    an architecture with it on a machine whose card says nothing about what they are judging. It
    is not a way to retarget a run: where a card or a simulator is present to disagree with it,
    ``pytest_configure`` checks the two against each other and refuses the session.
    """
    global _cached_chip_architecture, _chip_architecture_detected

    if _cached_chip_architecture is not None:
        return _cached_chip_architecture

    chip_architecture = os.getenv("CHIP_ARCH")
    _chip_architecture_detected = not chip_architecture
    _cached_chip_architecture = (
        _detect_chip_architecture()
        if _chip_architecture_detected
        else ChipArchitecture.from_string(chip_architecture)
    )
    # Always write the LLK name back. Several CLIs take --arch $CHIP_ARCH and
    # only accept wormhole|blackhole|quasar; leaving wormhole_b0 in the
    # environment is what produces "invalid choice: 'wormhole_b0'".
    os.environ["CHIP_ARCH"] = _cached_chip_architecture.value
    return _cached_chip_architecture


def chip_architecture_detected():
    """Whether detection chose this session's architecture, rather than ``CHIP_ARCH`` naming it."""
    get_chip_architecture()
    return _chip_architecture_detected
