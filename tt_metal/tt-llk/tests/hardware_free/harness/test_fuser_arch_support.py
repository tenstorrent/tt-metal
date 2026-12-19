# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fuser import sweep
from fuser.config_parser import FUSER_CONFIG_DIR, ArchSupportSchema, FuserConfigSchema
from helpers.chip_architecture import ChipArchitecture
from helpers.logger import logger

EXCLUSION = {"reason": "isa", "detail": "no such unit"}


@pytest.mark.parametrize(
    "definition",
    [
        {},
        {"supported_archs": ["blackhole"]},
        {"supported_archs": ["blackhole"], "excluded_archs": {"quasar": EXCLUSION}},
    ],
    ids=["no_keys", "supported_only", "supported_and_excluded"],
)
def test_valid_metadata_is_accepted(definition):
    support = ArchSupportSchema.load("case", definition)
    assert support.supported_archs == definition.get("supported_archs")
    assert set(support.excluded_archs) == set(definition.get("excluded_archs", {}))


@pytest.mark.parametrize(
    "definition, message",
    [
        ({"supported_archs": ["grayskull"]}, "supported_archs"),
        (
            {"supported_archs": ["blackhole"], "excluded_archs": {"mars": EXCLUSION}},
            "excluded_archs",
        ),
        (
            {
                "supported_archs": ["blackhole"],
                "excluded_archs": {"quasar": {"reason": "lazy", "detail": "x"}},
            },
            "reason",
        ),
        (
            {
                "supported_archs": ["blackhole"],
                "excluded_archs": {"quasar": {"reason": "isa", "detail": ""}},
            },
            "detail",
        ),
        (
            {
                "supported_archs": ["blackhole"],
                "excluded_archs": {"quasar": {"reason": "isa"}},
            },
            "detail",
        ),
        (
            {
                "supported_archs": ["blackhole"],
                "excluded_archs": {"quasar": {**EXCLUSION, "extra": 1}},
            },
            "extra",
        ),
        ({"excluded_archs": {"quasar": EXCLUSION}}, "needs supported_archs"),
        (
            {"supported_archs": ["quasar"], "excluded_archs": {"quasar": EXCLUSION}},
            "names supported architectures",
        ),
    ],
    ids=[
        "unknown_supported_arch",
        "unknown_excluded_arch",
        "unknown_reason",
        "empty_detail",
        "missing_detail",
        "extra_field",
        "excluded_without_supported",
        "excluded_and_supported",
    ],
)
def test_invalid_metadata_is_rejected(definition, message):
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError, match="Validation failed for case"
    ) as error:
        ArchSupportSchema.load("case", definition)
    assert message in str(error.value)


@pytest.mark.parametrize(
    "name",
    sorted(
        str(p.relative_to(FUSER_CONFIG_DIR).with_suffix(""))
        for p in FUSER_CONFIG_DIR.rglob("*.yaml")
    ),
)
def test_every_fuser_yaml_has_valid_arch_metadata(name):
    ArchSupportSchema.load(name, FuserConfigSchema.load_definition(name))


@pytest.fixture
def debug_log():
    messages = []
    sink = logger.add(lambda m: messages.append(str(m)), level="DEBUG")
    yield messages
    logger.remove(sink)


@pytest.mark.parametrize(
    "excluded, expected",
    [
        ({"quasar": EXCLUSION}, "EXCLUDED case on quasar: isa: no such unit"),
        ({}, "EXCLUDED case on quasar: no excluded_archs reason recorded"),
    ],
    ids=["reason_recorded", "no_reason"],
)
def test_exclusion_is_logged(monkeypatch, debug_log, excluded, expected):
    monkeypatch.setattr(sweep, "get_chip_architecture", lambda: ChipArchitecture.QUASAR)
    definition = {"supported_archs": ["blackhole"], "excluded_archs": excluded}
    assert list(sweep.validated_fuser_configs("case", definition)) == []
    assert any(expected in m for m in debug_log)
