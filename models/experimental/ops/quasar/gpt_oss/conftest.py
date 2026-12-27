# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import json
import os

import pytest
import torch

import ttnn
from models.common.utility_functions import is_quasar
from models.experimental.ops.quasar.gpt_oss.utils.merge_heads import merge_heads_on_device
from models.experimental.ops.quasar.gpt_oss.utils.quasar_dtype import (
    is_mx_dtype,
    quasar_cache_suffix,
    resolve_quasar_activation_dtype,
    resolve_quasar_dtype,
)


@pytest.fixture(autouse=True)
def quasar_host_cast_fp32_to_bf16(monkeypatch):
    """On Quasar, align host torch tensor dtypes before ttnn.from_torch uploads them.

    - For ``bfloat16`` targets: cast ``float32`` to ``bfloat16`` on host so ``from_torch`` does not
      run a device float32 tilize (faults on Quasar with UNPACKER_0 ILLEGAL_FORMAT_CONVERSION, #57780).
    - For native MX targets (``mxfp4``, ``mxfp8_e4m3``, etc.): cast non-float32 host tensors (such as
      ``bfloat16`` checkpoint weights) to ``float32`` on host so the MX host encoder packs them cleanly.
    """
    if not is_quasar():
        return

    orig_from_torch = ttnn.from_torch

    def _from_torch(tensor, *args, **kwargs):
        dtype = kwargs.get("dtype", args[0] if args else None)
        if isinstance(tensor, torch.Tensor):
            if tensor.dtype == torch.float32 and dtype == ttnn.bfloat16 and kwargs.get("device") is not None:
                tensor = tensor.to(torch.bfloat16)
            elif is_mx_dtype(dtype) and tensor.dtype != torch.float32:
                tensor = tensor.to(torch.float32)
        return orig_from_torch(tensor, *args, **kwargs)

    monkeypatch.setattr(ttnn, "from_torch", _from_torch)


@pytest.fixture(autouse=True)
def quasar_block_float_to_bf16(monkeypatch, quasar_host_cast_fp32_to_bf16, quasar_ops):
    """On Quasar, map block-float requests (bfloat8_b, bfloat4_b) to bfloat16 or opt-in native MX formats.

    Quasar does not support Bfp8_b and Bfp4_b. By default both map to bfloat16; setting
    ``QSR_NATIVE_MXFP4=1`` / ``QSR_BFP4_DTYPE`` or ``BF8_AS_MXFP8P=1`` / ``BF8_AS_MXFP8R=1`` /
    ``QSR_BFP8_DTYPE`` enables native Quasar MX formats while keeping weight caches isolated by suffix.
    """
    if not is_quasar():
        return

    from models.experimental.ops.quasar.gpt_oss.tt.model_config import ModelArgs

    def _wrap(op, dtype_arg_index, resolver):
        # dtype_arg_index is the position of dtype among the positional arguments of op, or None when
        # op takes dtype only as a keyword argument.
        def _op(*args, **kwargs):
            if "dtype" in kwargs:
                kwargs["dtype"] = resolver(kwargs["dtype"])
            elif dtype_arg_index is not None and len(args) > dtype_arg_index:
                args = list(args)
                args[dtype_arg_index] = resolver(args[dtype_arg_index])
            return op(*args, **kwargs)

        return _op

    # Weight uploads (as_tensor, from_torch) honor opt-in MX switches; activation-producing ops
    # keep block-float requests in bfloat16 so SwiGLU scalar ops and SDPA never receive MXFP8.
    for name, dtype_arg_index, resolver in (
        ("from_torch", 1, resolve_quasar_dtype),
        ("as_tensor", 1, resolve_quasar_dtype),
        ("typecast", 1, resolve_quasar_activation_dtype),
        ("embedding", None, resolve_quasar_activation_dtype),
        ("matmul", None, resolve_quasar_activation_dtype),
        ("linear", None, resolve_quasar_activation_dtype),
        ("sparse_matmul", None, resolve_quasar_activation_dtype),
    ):
        monkeypatch.setattr(ttnn, name, _wrap(getattr(ttnn, name), dtype_arg_index, resolver))

    orig_weight_cache_path = ModelArgs.weight_cache_path

    def _weight_cache_path(self, dtype):
        path = orig_weight_cache_path(self, dtype)
        quasar_path = path.with_name(f"{path.name}{quasar_cache_suffix()}")
        quasar_path.mkdir(parents=True, exist_ok=True)
        return quasar_path

    monkeypatch.setattr(ModelArgs, "weight_cache_path", _weight_cache_path)


@pytest.fixture(autouse=True)
def quasar_ops(monkeypatch):
    """On Quasar, replace the mainline ops below, which fail on Quasar.

    Most of them are routed to their ttnn.experimental.quasar versions. Experimental ops maintain the same API as
    the mainline ops, so the model code needs no change. ttnn.experimental.nlp_concat_heads_decode places one head
    on each core, so on a device with fewer cores than heads it is replaced by merge_heads_on_device.
    """
    if not is_quasar():
        return

    quasar = ttnn.experimental.quasar
    routes = (
        # (module the model calls, op name there, Quasar module, Quasar op name)
        (ttnn, "add", quasar, "add"),
        (ttnn, "mul", quasar, "multiply"),
        (ttnn, "multiply", quasar, "multiply"),
        (ttnn, "subtract", quasar, "subtract"),
        (ttnn, "sub", quasar, "subtract"),
        # The mainline linear adds some biases with a C++ call to the mainline binary add. The "add" route above
        # does not reach that call, so linear is routed to experimental version as a whole.
        (ttnn, "linear", quasar, "linear"),
        (ttnn.transformer, "scaled_dot_product_attention", quasar.transformer, "scaled_dot_product_attention"),
        (
            ttnn.transformer,
            "chunked_scaled_dot_product_attention",
            quasar.transformer,
            "chunked_scaled_dot_product_attention",
        ),
        (
            ttnn.transformer,
            "scaled_dot_product_attention_decode",
            quasar.transformer,
            "scaled_dot_product_attention_decode",
        ),
        (
            ttnn.transformer,
            "paged_scaled_dot_product_attention_decode",
            quasar.transformer,
            "paged_scaled_dot_product_attention_decode",
        ),
    )
    for module, name, quasar_module, quasar_name in routes:
        monkeypatch.setattr(module, name, getattr(quasar_module, quasar_name))

    concat_heads_decode = ttnn.experimental.nlp_concat_heads_decode

    def _concat_heads_decode(input_tensor, *, num_heads, **kwargs):
        device_grid = input_tensor.device().compute_with_storage_grid_size()
        if device_grid.x * device_grid.y >= num_heads:
            return concat_heads_decode(input_tensor, num_heads=num_heads, **kwargs)
        return merge_heads_on_device(input_tensor, num_heads=num_heads, **kwargs)

    monkeypatch.setattr(ttnn.experimental, "nlp_concat_heads_decode", _concat_heads_decode)


def pytest_addoption(parser):
    parser.addoption("--skip-model-load", action="store_true", default=False, help="Skip loading the model state dict")


@pytest.fixture(scope="session")
def state_dict(request):
    load_model = not request.config.getoption("--skip-model-load")
    model_path = os.getenv("HF_MODEL", None)
    if model_path is None or not load_model:
        # Explicit skip: build weights purely from the ttnn cache.
        return {}
    # Defer the (expensive) HF weight load to create_tt_model, which knows the mesh shape +
    # dtype and can skip it when a warm ttnn cache is already on disk (see
    # ModelArgs.weight_cache_is_complete). Returning None signals "load if needed".
    return None


@pytest.fixture
def test_thresholds(request):
    with open("models/experimental/ops/quasar/gpt_oss/unit_test_thresholds.json", "r") as f:
        thresholds = json.load(f)
    return thresholds
