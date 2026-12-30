# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Scratch: point FLUX.2-dev at a local snapshot directory, so diffusers never asks the Hub."""

import os

import pytest


@pytest.fixture
def model_location_generator(model_location_generator):
    snapshot = os.environ.get("FLUX2_DEV_SNAPSHOT")

    def generate(model_version, *args, **kwargs):
        if snapshot and model_version == "black-forest-labs/FLUX.2-dev":
            return snapshot
        return model_location_generator(model_version, *args, **kwargs)

    return generate
