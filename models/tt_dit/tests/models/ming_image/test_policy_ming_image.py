# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

from ....pipelines.ming_image import pipeline_ming_image, policy

LIMIT = policy.MING_IMAGE_MAX_TEXT_TOKENS


def test_every_preset_serves_a_size():
    for mesh_shape in pipeline_ming_image._PRESETS:
        assert policy.served_resolutions(mesh_shape) == policy.MING_IMAGE_SERVING_SIZES, mesh_shape
    assert policy.served_resolutions((1, 4)) == ()


def test_accepts_a_served_size_and_a_prompt_at_the_limit():
    policy.validate_size(mesh_shape=(4, 8), width=2048, height=2048)
    policy.validate_prompt("p", lambda _: LIMIT)


@pytest.mark.parametrize("mesh_shape, size", [((4, 8), 1024), ((1, 4), 2048)])
def test_rejects_an_unserved_size(mesh_shape, size, expect_error):
    with expect_error(ValueError, f"unsupported size {size}x{size}"):
        policy.validate_size(mesh_shape=mesh_shape, width=size, height=size)


@pytest.mark.parametrize("prompt, message", [("", "prompt is empty"), ("p", f"over the {LIMIT}-token limit")])
def test_rejects_an_empty_or_over_long_prompt(prompt, message, expect_error):
    with expect_error(ValueError, message):
        policy.validate_prompt(prompt, lambda _: LIMIT + 1)
