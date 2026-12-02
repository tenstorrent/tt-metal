# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fixtures for the pplx-embed-v2-context tests.

The device is opened once per test module; the checkpoint, config and HF fp32 reference are session
scoped. HF references are memoized on disk (reference/hf_reference.py, `PPLX_REF_CACHE_DIR`).
"""

import pytest

import ttnn
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig
from models.demos.pplx_embed_v2_context.tt.weights import load_text_config, load_text_state_dict, resolve_snapshot

DEVICE_PARAMS = {"l1_small_size": 0, "trace_region_size": 0, "num_command_queues": 1}


@pytest.fixture(scope="session")
def pplx_snapshot():
    return resolve_snapshot()


@pytest.fixture(scope="session")
def text_cfg(pplx_snapshot):
    return load_text_config(pplx_snapshot)


@pytest.fixture(scope="session")
def text_state(pplx_snapshot):
    return load_text_state_dict(pplx_snapshot)


@pytest.fixture(scope="session")
def precision():
    return PrecisionConfig()


@pytest.fixture(scope="session")
def hf_model_fn():
    holder = {}

    def get():
        if "m" not in holder:
            from models.demos.pplx_embed_v2_context.reference.hf_reference import load_reference_model

            holder["m"] = load_reference_model()
        return holder["m"]

    return get


@pytest.fixture(scope="session")
def reference_for(hf_model_fn):
    """reference_for(lengths) -> ReferenceOutputs for make_text_batch(lengths), all layers captured."""
    from models.demos.pplx_embed_v2_context.reference.hf_reference import cached_reference

    cache = {}

    def get(lengths):
        key = tuple(lengths)
        if key not in cache:
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[key] = cached_reference(hf_model_fn, list(lengths))
        return cache[key]

    return get


@pytest.fixture(scope="session")
def vision_cfg(pplx_snapshot):
    from models.demos.pplx_embed_v2_context.tt.vision.config import load_vision_config

    return load_vision_config(pplx_snapshot)


@pytest.fixture(scope="session")
def vision_state(pplx_snapshot):
    from models.demos.pplx_embed_v2_context.tt.vision.config import load_vision_state_dict

    return load_vision_state_dict(pplx_snapshot)


@pytest.fixture(scope="session")
def vision_reference_for(hf_model_fn):
    """vision_reference_for(names) -> VisionReference (HF fp32 vision tower on those test images,
    block 0 / 11 sub-layer outputs captured), memoized on disk (reference/hf_vision_reference.py)."""
    from models.demos.pplx_embed_v2_context.reference.hf_vision_reference import cached_vision_reference

    cache = {}

    def get(names):
        key = tuple(names)
        if key not in cache:
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[key] = cached_vision_reference(hf_model_fn, list(names), capture_sublayers=(0, 11))
        return cache[key]

    return get


@pytest.fixture(scope="module")
def pplx_device():
    device = ttnn.open_device(device_id=0, **DEVICE_PARAMS)
    yield device
    ttnn.close_device(device)
