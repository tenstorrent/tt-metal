# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from argparse import ArgumentParser
from types import SimpleNamespace

import pytest

from models.demos.llama3_70b_galaxy.demo.conftest import pytest_addoption


@pytest.mark.parametrize(
    "args, expected",
    [
        ([], None),
        (["--prefill_profile", "False"], "false"),
        (["--prefill_profile", "0"], "0"),
        (["--prefill_profile", "True"], "true"),
        (["--prefill_profile", "1"], "1"),
    ],
)
def test_prefill_profile_cli_option(args, expected):
    parser = ArgumentParser()
    pytest_addoption(SimpleNamespace(addoption=parser.add_argument))
    assert parser.parse_args(args).prefill_profile == expected
