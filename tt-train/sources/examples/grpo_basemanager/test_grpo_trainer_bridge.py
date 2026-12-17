# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python (hardware-free) unit tests for `GRPOTrainer` extensions and `BaseManagerRolloutBatchSource`.

Installs lightweight mock `ttml`/`ttnn` modules only for the duration of each test class
(restoring `sys.modules` cleanly in `tearDownClass`) so this test module coexists cleanly
with `test_grpo_basemanager.py` under `unittest discover`.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import queue
import sys
import tempfile
import threading
import types
import unittest
from dataclasses import dataclass
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_TTML_ROOT = _THIS_DIR.parents[1] / "ttml" / "ttml"
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bridge_client


# ---------------------------------------------------------------------------
# Minimal reverse-mode NumPy autograd tensor & ttml/ttnn stub harness
# ---------------------------------------------------------------------------


class _FakeValue:
    def __init__(self, data: np.ndarray, layout: str = "TILE", dtype: str = "FLOAT32") -> None:
        self.data = np.asarray(data, dtype=np.float32)
        self.layout = layout
        self.dtype = dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape


class _FakeTensor:
    """Tiny NumPy reverse-mode autograd tensor implementing the subset of `ttml.autograd.Tensor` used by GRPO."""

    def __init__(
        self,
        data: np.ndarray | float,
        *,
        requires_grad: bool = False,
        layout: str = "TILE",
        dtype: str = "FLOAT32",
        parents: tuple[Any, ...] = (),
        backward_fn: Any = None,
    ) -> None:
        arr = np.asarray(data, dtype=np.float32)
        self._val = _FakeValue(arr, layout=layout, dtype=dtype)
        self._requires_grad = bool(requires_grad)
        self.grad: np.ndarray | None = None
        self._parents = parents
        self._backward_fn = backward_fn
        self.deallocated = False

    def get_value(self) -> _FakeValue:
        return self._val

    def shape(self) -> list[int]:
        return list(self._val.data.shape)

    def get_requires_grad(self) -> bool:
        return self._requires_grad

    def set_requires_grad(self, flag: bool) -> None:
        self._requires_grad = bool(flag)

    def to_numpy(self, dtype: Any = None, composer: Any = None) -> np.ndarray:
        return self._val.data.astype(np.float32).copy()

    def _accumulate_grad(self, g: np.ndarray) -> None:
        if not self._requires_grad:
            return
        g_arr = np.asarray(g, dtype=np.float32)
        # Sum out broadcast dims if needed.
        while g_arr.ndim > self._val.data.ndim:
            g_arr = g_arr.sum(axis=0)
        for ax, (gs, ts) in enumerate(zip(g_arr.shape, self._val.data.shape)):
            if ts == 1 and gs > 1:
                g_arr = g_arr.sum(axis=ax, keepdims=True)
        if self.grad is None:
            self.grad = g_arr.copy()
        else:
            self.grad = self.grad + g_arr

    def backward(self, retain_graph: bool = False) -> None:
        topo: list[_FakeTensor] = []
        visited: set[int] = set()

        def _visit(node: _FakeTensor) -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for p in node._parents:
                if isinstance(p, _FakeTensor):
                    _visit(p)
            topo.append(node)

        _visit(self)
        self.grad = np.ones_like(self._val.data, dtype=np.float32)
        for node in reversed(topo):
            if node._backward_fn is not None and node.grad is not None:
                node._backward_fn(node.grad)

    def __add__(self, other: Any) -> _FakeTensor:
        if isinstance(other, _FakeTensor):
            out = _FakeTensor(
                self._val.data + other._val.data,
                requires_grad=self._requires_grad or other._requires_grad,
                parents=(self, other),
            )

            def _bwd(g: np.ndarray) -> None:
                self._accumulate_grad(g)
                other._accumulate_grad(g)

            out._backward_fn = _bwd
            return out
        val = float(other)
        out = _FakeTensor(self._val.data + val, requires_grad=self._requires_grad, parents=(self,))
        out._backward_fn = lambda g: self._accumulate_grad(g)
        return out

    def __sub__(self, other: Any) -> _FakeTensor:
        if isinstance(other, _FakeTensor):
            out = _FakeTensor(
                self._val.data - other._val.data,
                requires_grad=self._requires_grad or other._requires_grad,
                parents=(self, other),
            )

            def _bwd(g: np.ndarray) -> None:
                self._accumulate_grad(g)
                other._accumulate_grad(-g)

            out._backward_fn = _bwd
            return out
        val = float(other)
        out = _FakeTensor(self._val.data - val, requires_grad=self._requires_grad, parents=(self,))
        out._backward_fn = lambda g: self._accumulate_grad(g)
        return out

    def __mul__(self, other: Any) -> _FakeTensor:
        if isinstance(other, _FakeTensor):
            out = _FakeTensor(
                self._val.data * other._val.data,
                requires_grad=self._requires_grad or other._requires_grad,
                parents=(self, other),
            )

            def _bwd(g: np.ndarray) -> None:
                self._accumulate_grad(g * other._val.data)
                other._accumulate_grad(g * self._val.data)

            out._backward_fn = _bwd
            return out
        val = float(other)
        out = _FakeTensor(self._val.data * val, requires_grad=self._requires_grad, parents=(self,))
        out._backward_fn = lambda g: self._accumulate_grad(g * val)
        return out

    __rmul__ = __mul__

    @classmethod
    def from_numpy(cls, arr: np.ndarray, layout: Any = "TILE", dtype: Any = "FLOAT32", mapper: Any = None) -> _FakeTensor:
        return cls(np.asarray(arr, dtype=np.float32), requires_grad=False, layout=str(layout), dtype=str(dtype))


def _op_exp(x: _FakeTensor) -> _FakeTensor:
    y_data = np.exp(x._val.data)
    out = _FakeTensor(y_data, requires_grad=x._requires_grad, parents=(x,))
    out._backward_fn = lambda g: x._accumulate_grad(g * y_data)
    return out


def _op_clip(x: _FakeTensor, lo: float, hi: float) -> _FakeTensor:
    y_data = np.clip(x._val.data, lo, hi)
    in_range = ((x._val.data >= lo) & (x._val.data <= hi)).astype(np.float32)
    out = _FakeTensor(y_data, requires_grad=x._requires_grad, parents=(x,))
    out._backward_fn = lambda g: x._accumulate_grad(g * in_range)
    return out


def _op_mean(x: _FakeTensor) -> _FakeTensor:
    n = float(x._val.data.size)
    out = _FakeTensor(np.array([float(x._val.data.mean())], dtype=np.float32), requires_grad=x._requires_grad, parents=(x,))
    out._backward_fn = lambda g: x._accumulate_grad(np.full_like(x._val.data, float(np.asarray(g).reshape(-1)[0]) / n))
    return out


def _op_min(a: _FakeTensor, b: _FakeTensor) -> _FakeTensor:
    a_le_b = a._val.data <= b._val.data
    out = _FakeTensor(
        np.minimum(a._val.data, b._val.data),
        requires_grad=a._requires_grad or b._requires_grad,
        parents=(a, b),
    )

    def _bwd(g: np.ndarray) -> None:
        a._accumulate_grad(g * a_le_b.astype(np.float32))
        b._accumulate_grad(g * (~a_le_b).astype(np.float32))

    out._backward_fn = _bwd
    return out


def _op_max(a: _FakeTensor, b: _FakeTensor) -> _FakeTensor:
    a_ge_b = a._val.data >= b._val.data
    out = _FakeTensor(
        np.maximum(a._val.data, b._val.data),
        requires_grad=a._requires_grad or b._requires_grad,
        parents=(a, b),
    )

    def _bwd(g: np.ndarray) -> None:
        a._accumulate_grad(g * a_ge_b.astype(np.float32))
        b._accumulate_grad(g * (~a_ge_b).astype(np.float32))

    out._backward_fn = _bwd
    return out


def _op_reshape(x: _FakeTensor, shape: list[int]) -> _FakeTensor:
    orig_shape = x._val.data.shape
    out = _FakeTensor(x._val.data.reshape(shape), requires_grad=x._requires_grad, parents=(x,))
    out._backward_fn = lambda g: x._accumulate_grad(g.reshape(orig_shape))
    return out


def _install_mock_ttml_environment() -> tuple[dict[str, Any], Any, Any, Any, Any]:
    """Install lightweight mock `ttml`/`ttnn` packages and load the real `grpo_trainer` modules.

    Returns ``(saved_sys_modules, state, grpo_trainer_mod, rollout_source_mod, basemanager_source_mod)``.
    """
    saved_modules = dict(sys.modules)

    state: dict[str, Any] = {
        "grad_enabled": True,
        "reset_graph_calls": 0,
        "applied_precisions": [],
        "created_optimizers": [],
        "setup_ttml_model_calls": 0,
        "clip_grad_norm_calls": [],
    }

    # --- ttnn stub ---
    ttnn_mod = types.ModuleType("ttnn")
    ttnn_mod.Layout = types.SimpleNamespace(ROW_MAJOR="ROW_MAJOR", TILE="TILE")
    ttnn_mod.DataType = types.SimpleNamespace(UINT32="UINT32", BFLOAT16="BFLOAT16", FLOAT32="FLOAT32")
    ttnn_mod.to_layout = lambda val, layout: _FakeValue(val.data, layout=str(layout), dtype=val.dtype)
    ttnn_mod.reshape = lambda val, shape: _FakeValue(val.data.reshape(shape), layout=val.layout, dtype=val.dtype)
    ttnn_mod.sum = lambda val, dim=1, keepdim=True: _FakeValue(
        val.data.sum(axis=dim, keepdims=keepdim), layout=val.layout, dtype=val.dtype
    )
    ttnn_mod.maximum = lambda val, floor: _FakeValue(
        np.maximum(val.data, float(floor)), layout=val.layout, dtype=val.dtype
    )
    ttnn_mod.div = lambda a, b: _FakeValue(a.data / b.data, layout=a.layout, dtype=a.dtype)
    ttnn_mod.distributed_context_is_initialized = lambda: False
    ttnn_mod.distributed_context_get_size = lambda: 1
    ttnn_mod.distributed_context_get_rank = lambda: 0

    # --- torch stub (avoid pulling full torch if not needed, or keep existing if already loaded) ---
    if "torch" not in sys.modules:
        torch_mod = types.ModuleType("torch")
        torch_mod.random = types.SimpleNamespace(get_rng_state=lambda: b"")
        sys.modules["torch"] = torch_mod

    # --- ttml package tree ---
    ttml_mod = types.ModuleType("ttml")
    ttml_mod.__path__ = []  # type: ignore[attr-defined]

    class _FakeAutoContext:
        _inst = None

        @classmethod
        def get_instance(cls):
            if cls._inst is None:
                cls._inst = cls()
            return cls._inst

        def reset_graph(self) -> None:
            state["reset_graph_calls"] += 1

        def get_device(self):
            return types.SimpleNamespace(get_num_devices=lambda: 1)

        def is_parallelism_context_initialized(self) -> bool:
            return False

    autograd_mod = types.ModuleType("ttml.autograd")
    autograd_mod.Tensor = _FakeTensor
    autograd_mod.AutoContext = _FakeAutoContext
    autograd_mod.create_tensor = lambda val, requires_grad=False: _FakeTensor(
        val.data if isinstance(val, _FakeValue) else val, requires_grad=requires_grad
    )

    ops_mod = types.ModuleType("ttml.ops")
    ops_mod.unary = types.SimpleNamespace(exp=_op_exp, clip=_op_clip, mean=_op_mean)
    ops_mod.binary = types.SimpleNamespace(min=_op_min, max=_op_max)
    ops_mod.reshape = types.SimpleNamespace(reshape=_op_reshape)
    ops_mod.loss = types.SimpleNamespace(cross_entropy_loss=lambda logits, tgt, red: logits)
    ops_mod.ReduceType = types.SimpleNamespace(NONE="NONE")

    def _fake_clip_grad_norm(params, max_norm):
        state["clip_grad_norm_calls"].append((dict(params), float(max_norm)))
        sq_sum = 0.0
        for p in params.values():
            if getattr(p, "grad", None) is not None:
                sq_sum += float((p.grad**2).sum())
        return _FakeTensor(np.array([np.sqrt(sq_sum)], dtype=np.float32))

    core_mod = types.ModuleType("ttml.core")
    core_mod.clip_grad_norm = _fake_clip_grad_norm
    core_mod.distributed = types.SimpleNamespace(
        synchronize_gradients=lambda params: None,
        shard_tensor_to_mesh_mapper=lambda dev, dim: None,
        concat_mesh_to_tensor_composer=lambda dev, dim: None,
    )

    ckpt_mod = types.ModuleType("ttml.checkpointing")
    ckpt_mod.save_checkpoint = lambda *args, **kwargs: None

    class _RunMode:
        TRAIN = "TRAIN"
        EVAL = "EVAL"

    modules_mod = types.ModuleType("ttml.modules")
    modules_mod.RunMode = _RunMode

    schedulers_mod = types.ModuleType("ttml.common.schedulers")
    schedulers_mod.CosineAnnealingScheduler = object
    schedulers_mod.LambdaScheduler = object
    schedulers_mod.LinearScheduler = object
    schedulers_mod.SequentialScheduler = object

    class _FakeOptimizer:
        supports_lr_scheduling = True

        def __init__(self, params: dict[str, Any], cfg: dict[str, Any]) -> None:
            self.params = dict(params)
            self.cfg = dict(cfg)
            self.lr = float(cfg.get("lr", 1e-4))
            self.step_calls = 0
            self.zero_grad_calls = 0

        def get_lr(self) -> float:
            return self.lr

        def step(self) -> None:
            self.step_calls += 1
            for p in self.params.values():
                if getattr(p, "get_requires_grad", lambda: True)() and getattr(p, "grad", None) is not None:
                    p._val.data = p._val.data - self.lr * p.grad

        def zero_grad(self) -> None:
            self.zero_grad_calls += 1
            for p in self.params.values():
                if hasattr(p, "grad"):
                    p.grad = None

    def _fake_create_optimizer(model_or_view: Any, opt_dict: dict[str, Any]) -> _FakeOptimizer:
        params = model_or_view.parameters()
        opt = _FakeOptimizer(params, opt_dict)
        state["created_optimizers"].append(opt)
        return opt

    def _fake_apply_precision(model: Any, precision: dict | None) -> None:
        state["applied_precisions"].append(precision)

    @contextlib.contextmanager
    def _fake_no_grad():
        prev = state["grad_enabled"]
        state["grad_enabled"] = False
        try:
            yield
        finally:
            state["grad_enabled"] = prev

    def _fake_deallocate(tensors: list[Any]) -> None:
        for t in tensors:
            if hasattr(t, "deallocated"):
                t.deallocated = True

    utils_mod = types.ModuleType("ttml.common.utils")
    utils_mod.apply_precision = _fake_apply_precision
    utils_mod.build_causal_mask = lambda T, device=False: None
    utils_mod.create_optimizer = _fake_create_optimizer
    utils_mod.deallocate_tensors = _fake_deallocate
    utils_mod.no_grad = _fake_no_grad
    utils_mod.resolve_pad_token_id = lambda tok: int(getattr(tok, "pad_token_id", 0) or 0)
    utils_mod.round_up_to_tile = lambda v, tile=32: ((int(v) + int(tile) - 1) // int(tile)) * int(tile)
    utils_mod.validate_precision = lambda p: None
    utils_mod.repeat_interleave = lambda items, n: [x for x in items for _ in range(n)]

    common_mod = types.ModuleType("ttml.common")
    common_mod.__path__ = []  # type: ignore[attr-defined]
    common_mod.schedulers = schedulers_mod
    common_mod.utils = utils_mod

    trainers_mod = types.ModuleType("ttml.trainers")
    trainers_mod.__path__ = []  # type: ignore[attr-defined]

    callback_mod = types.ModuleType("ttml.trainers.callback")

    class _TrainerCallback:
        def on_train_begin(self, trainer):
            pass

        def on_before_optimizer_step(self, trainer):
            pass

        def on_step_end(self, trainer, step, *args, **kwargs):
            pass

        def on_save(self, trainer, step, ckpt_dir):
            pass

        def on_train_end(self, trainer):
            pass

    callback_mod.TrainerCallback = _TrainerCallback

    grpo_pkg = types.ModuleType("ttml.trainers.grpo_trainer")
    grpo_pkg.__path__ = [str(_TTML_ROOT / "trainers" / "grpo_trainer")]  # type: ignore[attr-defined]

    distributed_mod = types.ModuleType("ttml.trainers.grpo_trainer.distributed")

    @dataclass(frozen=True)
    class _BatchLayout:
        num_shards: int = 1
        mapper: Any = None
        composer: Any = None
        seed_axes: Any = None
        ddp_context_enabled: bool = False
        ddp_enabled: bool = False
        fsdp_enabled: bool = False
        fsdp_sync_axes: tuple[str, ...] = ()
        grad_sync_world_size: int = 1

    distributed_mod.BatchLayout = _BatchLayout
    distributed_mod.resolve_batch_layout = lambda: _BatchLayout()
    distributed_mod.init_distributed_training = lambda config, device_config: None
    distributed_mod.is_rollout_rank = lambda config: False
    distributed_mod.exit_on_error = contextlib.nullcontext

    grpo_model_mod = types.ModuleType("ttml.trainers.grpo_trainer.grpo_ttml_model")
    grpo_model_mod.CHECKPOINT_FILE = "checkpoint.pkl"

    def _fake_setup_ttml_model(*args, **kwargs):
        state["setup_ttml_model_calls"] += 1
        raise AssertionError("setup_ttml_model should not be called when a pre-built model is passed")

    grpo_model_mod.setup_ttml_model = _fake_setup_ttml_model

    ttml_mod.autograd = autograd_mod
    ttml_mod.ops = ops_mod
    ttml_mod.core = core_mod
    ttml_mod.checkpointing = ckpt_mod
    ttml_mod.modules = modules_mod
    ttml_mod.common = common_mod
    ttml_mod.trainers = trainers_mod
    ttml_mod.sync_gradients = lambda params: None
    ttml_mod.maybe_mesh = lambda: None

    sys.modules["ttnn"] = ttnn_mod
    sys.modules["ttml"] = ttml_mod
    sys.modules["ttml.autograd"] = autograd_mod
    sys.modules["ttml.ops"] = ops_mod
    sys.modules["ttml.core"] = core_mod
    sys.modules["ttml.checkpointing"] = ckpt_mod
    sys.modules["ttml.modules"] = modules_mod
    sys.modules["ttml.common"] = common_mod
    sys.modules["ttml.common.schedulers"] = schedulers_mod
    sys.modules["ttml.common.utils"] = utils_mod
    sys.modules["ttml.trainers"] = trainers_mod
    sys.modules["ttml.trainers.callback"] = callback_mod
    sys.modules["ttml.trainers.grpo_trainer"] = grpo_pkg
    sys.modules["ttml.trainers.grpo_trainer.distributed"] = distributed_mod
    sys.modules["ttml.trainers.grpo_trainer.grpo_ttml_model"] = grpo_model_mod

    # Load real grpo_trainer.py and rollout_batch_source.py from the worktree.
    def _load_real(mod_name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    grpo_trainer_mod = _load_real(
        "ttml.trainers.grpo_trainer.grpo_trainer",
        _TTML_ROOT / "trainers" / "grpo_trainer" / "grpo_trainer.py",
    )
    rollout_source_mod = _load_real(
        "ttml.trainers.grpo_trainer.rollout_batch_source",
        _TTML_ROOT / "trainers" / "grpo_trainer" / "rollout_batch_source.py",
    )
    basemanager_source_mod = _load_real(
        "basemanager_source",
        _THIS_DIR / "basemanager_source.py",
    )
    external_trainer_mod = _load_real(
        "external_lora_grpo_trainer",
        _THIS_DIR / "external_lora_grpo_trainer.py",
    )
    return saved_modules, state, grpo_trainer_mod, rollout_source_mod, basemanager_source_mod, external_trainer_mod


def _restore_sys_modules(saved: dict[str, Any]) -> None:
    for key in list(sys.modules.keys()):
        if key not in saved:
            del sys.modules[key]
    sys.modules.update(saved)


# ---------------------------------------------------------------------------
# Fake LoraModel & BaseManager server helpers for tests
# ---------------------------------------------------------------------------


class _FakeLoraModel:
    """Mock `LoraModel` with frozen base param + trainable LoRA param + `disable_adapter()`."""

    def __init__(self, run_mode: str = "TRAIN", *, trainable_lora: bool = True) -> None:
        self.base_w = _FakeTensor(np.array([[1.2]], dtype=np.float32), requires_grad=False)
        self.lora_a = _FakeTensor(np.array([[0.3]], dtype=np.float32), requires_grad=trainable_lora)
        self.lora_b = _FakeTensor(np.array([[0.2]], dtype=np.float32), requires_grad=trainable_lora)
        self._run_mode = run_mode
        self._adapter_disabled = False
        self.config = types.SimpleNamespace(use_composite_sdpa=False)
        self.train_called = 0
        self.forward_events: list[tuple[bool, bool]] = []

    def parameters(self) -> dict[str, _FakeTensor]:
        return {
            "base/weight": self.base_w,
            "blocks/0/q_proj/lora_A": self.lora_a,
            "blocks/0/q_proj/lora_B": self.lora_b,
        }

    def train(self) -> None:
        self.train_called += 1
        self._run_mode = "TRAIN"

    def get_run_mode(self) -> str:
        return self._run_mode

    @contextlib.contextmanager
    def disable_adapter(self):
        prev = self._adapter_disabled
        self._adapter_disabled = True
        try:
            yield
        finally:
            self._adapter_disabled = prev


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self) -> None:
        self.saved_dirs: list[str] = []

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(str(i) for i in ids)

    def save_pretrained(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        self.saved_dirs.append(path)


class _FakeControlWithBytes:
    def __init__(self) -> None:
        self._version = 0
        self._allowance = 0
        self._heartbeat = 1000.0
        self._stopped = False
        self._failed = False
        self.published_paths: list[tuple[int, str]] = []
        self.published_bytes: list[tuple[int, dict[str, bytes]]] = []

    def get_model_version(self) -> int:
        return self._version

    def set_model_version(self, v: int) -> None:
        self._version = int(v)

    def get_token_allowance(self) -> int:
        return self._allowance

    def set_token_allowance(self, a: int) -> None:
        self._allowance = int(a)

    def add_token_allowance(self, delta: int) -> int:
        self._allowance += int(delta)
        return self._allowance

    def get_heartbeat(self) -> float:
        return self._heartbeat

    def is_stopped(self) -> bool:
        return self._stopped

    def request_stop(self) -> None:
        self._stopped = True

    def is_failed(self) -> bool:
        return self._failed

    def active_model_versions(self) -> dict[int, int]:
        return {self._version: 1}

    def publish_lora(self, version: int, adapter_dir: str) -> dict[str, Any]:
        self.published_paths.append((int(version), str(adapter_dir)))
        self._version = int(version)
        return {"version": int(version), "loaded": f"lora-v{version}", "mode": "path"}

    def publish_lora_bytes(self, version: int, files: dict[str, bytes]) -> dict[str, Any]:
        self.published_bytes.append((int(version), dict(files)))
        self._version = int(version)
        return {"version": int(version), "loaded": f"lora-v{version}", "mode": "bytes", "num_files": len(files)}


def _make_multiturn_sample(
    *,
    seq_len: int = 12,
    model_version: int = 0,
    advantage: float = 0.6,
    reward: float = 1.0,
    mask_positions: list[int] | None = None,
) -> bridge_client.WireSample:
    ids = np.arange(10, 10 + seq_len, dtype=np.int64)
    comp = np.zeros(seq_len, dtype=bool)
    if mask_positions is None:
        # Multi-turn pattern: prompt [0..2], turn-1 assistant [3..5], tool [6..7], turn-2 assistant [8..seq_len-1]
        comp[3:6] = True
        comp[8:] = True
    else:
        for idx in mask_positions:
            comp[idx] = True
    old_lp = np.linspace(-1.8, -0.4, seq_len, dtype=np.float32)
    return bridge_client.WireSample(
        input_ids=ids,
        completion_mask=comp,
        old_log_probs=old_lp,
        sampling_mask=np.ones(seq_len, dtype=bool),
        sampling_mask_counts=np.ones(seq_len, dtype=np.int32),
        sampler_ids=ids.copy(),
        sampler_log_probs=old_lp.copy(),
        advantage=advantage,
        model_version=model_version,
        group_id=1,
        metrics={"reward_trained": reward, "ttt/win": 1.0, "ttt/win_or_draw": 1.0, "ttt/had_illegal_move": 0.0},
        enqueued_at=1000.0,
    )


def _base_grpo_cfg_kwargs(**overrides: Any) -> dict[str, Any]:
    cfg = dict(
        epsilon=0.2,
        per_device_train_batch_size=1,
        num_iterations=1,
        gradient_accumulation_steps=2,
        logging_steps=1,
        output_dir="",
        checkpointing=False,
        checkpoint_interval=1,
        prompts_to_train=2,
        temperature=1.0,
        max_completion_length=64,
        num_generations=1,
        warmup_steps=0,
        rollout_backend="ttml_in_process_sync",
        lr_scheduler_type="constant",
        disable_default_monitor=True,
    )
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestGRPOTrainerExtensionsAndBridge(unittest.TestCase):
    saved_modules: dict[str, Any]
    state: dict[str, Any]
    gt: Any
    rbs: Any
    bms: Any
    ext: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.saved_modules, cls.state, cls.gt, cls.rbs, cls.bms, cls.ext = _install_mock_ttml_environment()

    @classmethod
    def tearDownClass(cls) -> None:
        _restore_sys_modules(cls.saved_modules)

    def setUp(self) -> None:
        self.state["grad_enabled"] = True
        self.state["reset_graph_calls"] = 0
        self.state["applied_precisions"].clear()
        self.state["created_optimizers"].clear()
        self.state["setup_ttml_model_calls"] = 0
        self.state["clip_grad_norm_calls"].clear()

    def test_backwards_compat_config_and_layout_validation(self) -> None:
        GRPOConfig = self.gt.GRPOConfig
        layout_microbatch = self.gt.layout_microbatch

        # Base GRPOConfig remains untouched: unknown backends (including "external") are rejected.
        self.assertNotIn("external", self.gt.ROLLOUT_BACKENDS)
        with self.assertRaisesRegex(ValueError, "'rollout_backend' must be one of"):
            GRPOConfig(**_base_grpo_cfg_kwargs(rollout_backend="external"))

        # weight_sync_every != 1 still rejected for ttml_in_process_sync.
        with self.assertRaisesRegex(ValueError, "'weight_sync_every' does not apply to rollout_backend='ttml_in_process_sync'"):
            GRPOConfig(**_base_grpo_cfg_kwargs(rollout_backend="ttml_in_process_sync", weight_sync_every=2))

        cfg = GRPOConfig(**_base_grpo_cfg_kwargs())
        model = _FakeLoraModel()
        tokenizer = _FakeTokenizer()

        class _DummySource(self.rbs.RolloutBatchSource):
            def __iter__(self):
                return iter([])

            def update_weights(self, m, step):
                return 0.0

        # Invalid MIS / KL params rejected on ExternalLoRAGRPOTrainer.
        with self.assertRaisesRegex(ValueError, "'kl_beta' must be >= 0"):
            self.ext.ExternalLoRAGRPOTrainer(
                model=model,
                tokenizer=tokenizer,
                rollout_batch_source=_DummySource(),
                config=cfg,
                optimizer_dict={"type": "AdamW"},
                kl_beta=-0.01,
            )
        with self.assertRaisesRegex(ValueError, "'is_clip_max'"):
            self.ext.ExternalLoRAGRPOTrainer(
                model=model,
                tokenizer=tokenizer,
                rollout_batch_source=_DummySource(),
                config=cfg,
                optimizer_dict={"type": "AdamW"},
                is_clip_min=0.5,
                is_clip_max=0.2,
            )

        # layout_microbatch without loss_mask preserves "Prompt is too short" for len(p) < 2.
        with self.assertRaisesRegex(ValueError, "Prompt is too short"):
            layout_microbatch([[1]], [[2, 3]], pad_token=0)

        # layout_microbatch with loss_mask rejects too-short loss_mask row.
        with self.assertRaisesRegex(ValueError, "loss_mask row 0 length"):
            layout_microbatch([[1]], [[2, 3, 4]], pad_token=0, loss_mask=np.ones((1, 2), dtype=np.float32))

        # Standard GRPOTrainer constructor remains intact and still requires dataset_func.
        with self.assertRaisesRegex(TypeError, "'dataset_func'"):
            self.gt.GRPOTrainer(
                transformer_config=None,
                device_config=None,
                model_source="Qwen/Qwen3-4B",
                dataset_func=None,
                config=cfg,
                optimizer_dict={"type": "AdamW"},
            )

    def test_multiturn_loss_mask_and_shift_alignment(self) -> None:
        sample = _make_multiturn_sample(seq_len=14, mask_positions=[0, 2, 3, 7, 8, 13])
        scored = self.bms.pack_wire_samples_to_scored_batch([sample])
        rollout = scored.rollout

        inputs, targets, mask_np, Tp = self.gt.layout_microbatch(
            rollout.prompts, rollout.completions, pad_token=99, loss_mask=rollout.loss_mask
        )
        old_np = self.gt.place_old_nlog_probs(rollout.prompts, rollout.completions, rollout.logprobs, Tp)

        self.assertEqual(Tp, 32)
        np.testing.assert_array_equal(inputs[0, :13], sample.input_ids[:-1].astype(np.uint32))
        np.testing.assert_array_equal(inputs[0, 13:], np.full(19, 99, dtype=np.uint32))
        np.testing.assert_array_equal(targets[0, :13], sample.input_ids[1:].astype(np.uint32))
        np.testing.assert_array_equal(targets[0, 13:], np.full(19, 99, dtype=np.uint32))

        expected_mask = np.zeros((1, 32), dtype=np.float32)
        expected_mask[0, :13] = sample.completion_mask[1:].astype(np.float32)
        np.testing.assert_array_equal(mask_np, expected_mask)

        expected_old = np.zeros((1, 32), dtype=np.float32)
        expected_old[0, :13] = (-sample.old_log_probs[1:]).astype(np.float32)
        np.testing.assert_allclose(old_np, expected_old)
        # Position 0 of sample was True, so shifted mask must have excluded it (5 tokens remain).
        self.assertEqual(int(mask_np.sum()), 5)

    def test_prebuilt_lora_model_skips_setup_and_optimizes_only_trainable_params(self) -> None:
        model = _FakeLoraModel(run_mode="EVAL")
        tokenizer = _FakeTokenizer()

        class _EmptySource(self.rbs.RolloutBatchSource):
            def __len__(self):
                return 1

            def __iter__(self):
                return iter([])

            def update_weights(self, model, step):
                return 0.0

        cfg = self.gt.GRPOConfig(
            **_base_grpo_cfg_kwargs(
                precision={"master_dtype": "float32"},
            )
        )
        trainer = self.ext.ExternalLoRAGRPOTrainer(
            model=model,
            tokenizer=tokenizer,
            rollout_batch_source=_EmptySource(),
            config=cfg,
            optimizer_dict={"type": "AdamW", "lr": 2e-5, "weight_decay": 0.0},
        )

        self.assertIsInstance(trainer, self.gt.GRPOTrainer)
        self.assertEqual(self.state["setup_ttml_model_calls"], 0)
        self.assertEqual(model.train_called, 1)
        self.assertEqual(self.state["applied_precisions"], [{"master_dtype": "float32"}])
        self.assertEqual(len(self.state["created_optimizers"]), 1)
        opt_param_names = set(self.state["created_optimizers"][0].params.keys())
        self.assertEqual(opt_param_names, {"blocks/0/q_proj/lora_A", "blocks/0/q_proj/lora_B"})
        self.assertNotIn("base/weight", opt_param_names)
        self.assertIs(trainer.model, model)

        # Reject a pre-built model where all parameters are frozen.
        frozen_model = _FakeLoraModel(trainable_lora=False)
        with self.assertRaisesRegex(ValueError, "no trainable parameters"):
            self.ext.ExternalLoRAGRPOTrainer(
                model=frozen_model,
                tokenizer=tokenizer,
                rollout_batch_source=_EmptySource(),
                config=cfg,
                optimizer_dict={"type": "AdamW", "lr": 2e-5},
            )

    def test_mis_and_schulman_k3_kl_numerical_parity_and_forward_order(self) -> None:
        """Verify exact loss values, gradients, and DRAM-safe forward ordering (ref under no_grad+disable_adapter FIRST)."""
        model = _FakeLoraModel()
        tokenizer = _FakeTokenizer()

        sample = _make_multiturn_sample(seq_len=10, advantage=0.75, mask_positions=[2, 3, 4, 5, 6, 7])
        scored = self.bms.pack_wire_samples_to_scored_batch([sample])

        class _OneBatchSource(self.rbs.RolloutBatchSource):
            def __len__(self):
                return 1

            def __iter__(self):
                yield scored

            def update_weights(self, m, step):
                return 0.0

        kl_beta = 0.05
        clip_eps = 0.2
        is_clip_max = 2.0
        cfg = self.gt.GRPOConfig(
            **_base_grpo_cfg_kwargs(
                epsilon=clip_eps,
                gradient_accumulation_steps=1,
                prompts_to_train=1,
                use_clip_grad_norm=True,
                clip_grad_norm_max_norm=1.0,
            )
        )
        trainer = self.ext.ExternalLoRAGRPOTrainer(
            model=model,
            tokenizer=tokenizer,
            rollout_batch_source=_OneBatchSource(),
            config=cfg,
            optimizer_dict={"type": "AdamW", "lr": 0.1},
            is_clip_min=0.5,
            is_clip_max=is_clip_max,
            kl_beta=kl_beta,
        )

        # Build deterministic ref/new negative log-probs coupled to model.lora_a so backprop updates lora_a!
        inputs, targets, mask_np, Tp = self.gt.layout_microbatch(
            scored.rollout.prompts, scored.rollout.completions, pad_token=0, loss_mask=scored.rollout.loss_mask
        )
        old_np = self.gt.place_old_nlog_probs(scored.rollout.prompts, scored.rollout.completions, scored.rollout.logprobs, Tp)

        # Pick per-token deltas covering in-bounds, clipped, low-OOB (<0.5), and high-OOB (>2.0).
        offsets = np.zeros((1, Tp), dtype=np.float32)
        offsets[0, 1:7] = np.array([0.0, np.log(0.4), np.log(1.1), np.log(1.5), np.log(3.0), np.log(0.8)], dtype=np.float32)
        # new_nlog = old_nlog - offsets (so old_nlog - new_nlog == offsets == log(ratio))
        base_new_nlog = old_np - offsets
        ref_nlog_const = base_new_nlog - 0.15  # new_nlog - ref_nlog = +0.15

        captured_tensors: dict[str, _FakeTensor] = {}

        def _fake_policy_nlog_probs(_inputs: np.ndarray, _targets: np.ndarray) -> _FakeTensor:
            model.forward_events.append((model._adapter_disabled, self.state["grad_enabled"]))
            if model._adapter_disabled:
                t = _FakeTensor(ref_nlog_const, requires_grad=False)
                captured_tensors["ref"] = t
                return t
            # Couple to trainable lora_a linearly (slope 1) so grad flows into model.lora_a!
            delta_from_lora = model.lora_a * 0.0  # value 0, keeps exact base_new_nlog while attaching grad
            # Use a leaf proxy scaled by 1 + (lora_a - lora_a_init) so d(nlog_new)/d(lora_a) = 1.0 everywhere.
            shift = model.lora_a - float(model.lora_a._val.data[0, 0])
            t = _FakeTensor(base_new_nlog, requires_grad=False) + shift
            captured_tensors["new"] = t
            return t

        trainer._compute_policy_nlog_probs = _fake_policy_nlog_probs  # type: ignore[method-assign]

        base_before = model.base_w._val.data.copy()
        lora_a_before = model.lora_a._val.data.copy()
        trainer.train()

        # 1. Forward ordering: ref (adapter_disabled=True, grad_enabled=False) MUST precede policy (False, True).
        self.assertEqual(model.forward_events, [(True, False), (False, True)])
        self.assertIsNone(captured_tensors["ref"].grad)

        # 2. Exact numerical parity against independent NumPy reference.
        comp_bool = mask_np > 0
        raw_lr = old_np - base_new_nlog
        ratio = np.exp(np.clip(raw_lr, -10.0, 10.0))
        in_bounds = comp_bool & (ratio >= 0.5) & (ratio <= is_clip_max)
        adv = float(sample.advantage)
        pg_tok = np.maximum(-adv * ratio, -adv * np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps))
        expected_pg = float(pg_tok[in_bounds].mean())

        kl_diff = np.clip(base_new_nlog - ref_nlog_const, -10.0, 10.0)
        kl_tok = np.exp(kl_diff) - kl_diff - 1.0
        expected_kl = float(kl_tok[comp_bool].mean())
        expected_total = expected_pg + kl_beta * expected_kl

        self.assertAlmostEqual(trainer.metrics["pg_loss"], expected_pg, places=5)
        self.assertAlmostEqual(trainer.metrics["kl_to_base"], expected_kl, places=5)
        self.assertAlmostEqual(trainer.metrics["loss"], expected_total, places=5)
        self.assertAlmostEqual(trainer.metrics["is_oob_frac"], 2.0 / 6.0, places=5)
        self.assertAlmostEqual(trainer.metrics["logp_gap_abs"], float(np.abs(raw_lr[comp_bool]).mean()), places=5)

        # 3. Frozen base weight unchanged; trainable LoRA weight updated by gradient step!
        np.testing.assert_array_equal(model.base_w._val.data, base_before)
        self.assertFalse(np.allclose(model.lora_a._val.data, lora_a_before))
        self.assertGreater(trainer.metrics["grad_norm"], 0.0)

    def test_mis_all_oob_and_missing_disable_adapter_error(self) -> None:
        """All-OOB MIS tokens produce zero pg_loss without NaN; kl_beta > 0 without disable_adapter raises."""
        model = _FakeLoraModel()
        tokenizer = _FakeTokenizer()
        sample = _make_multiturn_sample(seq_len=8, advantage=1.0, mask_positions=[2, 3, 4])
        scored = self.bms.pack_wire_samples_to_scored_batch([sample])

        class _OneBatchSource(self.rbs.RolloutBatchSource):
            def __len__(self):
                return 1

            def __iter__(self):
                yield scored

            def update_weights(self, m, step):
                return 0.0

        # Case 1: MIS with all tokens OOB (ratio = exp(5) >> 2.0) and kl_beta = 0.0 -> pg_loss == 0.0, finite.
        cfg = self.gt.GRPOConfig(
            **_base_grpo_cfg_kwargs(
                gradient_accumulation_steps=1,
                prompts_to_train=1,
            )
        )
        trainer = self.ext.ExternalLoRAGRPOTrainer(
            model=model,
            tokenizer=tokenizer,
            rollout_batch_source=_OneBatchSource(),
            config=cfg,
            optimizer_dict={"type": "AdamW", "lr": 1e-4},
            is_clip_max=2.0,
            kl_beta=0.0,
        )
        # old_nlog is around +1.0, setting new_nlog = -4.0 gives log_ratio = +5.0 -> ratio = exp(5) >> 2.0
        trainer._compute_policy_nlog_probs = lambda inp, tgt: _FakeTensor(np.full(inp.shape, -4.0, np.float32), requires_grad=True)  # type: ignore[method-assign]
        trainer.train()

        self.assertEqual(trainer.metrics["pg_loss"], 0.0)
        self.assertEqual(trainer.metrics["loss"], 0.0)
        self.assertEqual(trainer.metrics["kl_to_base"], 0.0)
        self.assertEqual(trainer.metrics["is_oob_frac"], 1.0)

        # Case 2: kl_beta > 0 on a model lacking disable_adapter() fails fast with RuntimeError.
        plain_model = types.SimpleNamespace(
            parameters=lambda: {"w": _FakeTensor(np.ones((1, 1), np.float32), requires_grad=True)},
            train=lambda: None,
            get_run_mode=lambda: "TRAIN",
        )
        kl_trainer = self.ext.ExternalLoRAGRPOTrainer(
            model=plain_model,
            tokenizer=tokenizer,
            rollout_batch_source=_OneBatchSource(),
            config=cfg,
            optimizer_dict={"type": "AdamW", "lr": 1e-4},
            is_clip_max=2.0,
            kl_beta=0.02,
        )
        with self.assertRaisesRegex(RuntimeError, "disable_adapter"):
            kl_trainer.train()

    def test_base_grpo_trainer_preserves_5arg_loss_hook_and_skips_last_batch_weight_sync(self) -> None:
        """Base GRPOTrainer monkeypatch contracts in `test_grpo_trainer.py` remain completely untouched."""
        model = _FakeLoraModel()
        tokenizer = _FakeTokenizer()
        sync_steps: list[int] = []
        loss_calls: list[tuple[Any, ...]] = []

        class _BuiltInFakeSource(self.rbs.RolloutBatchSource):
            def __len__(self):
                return 2

            def __iter__(self):
                for _ in range(2):
                    rollout = self.gt_mod.RolloutBatch(
                        weight_version=0,
                        prompts=[[1, 2], [3, 4]],
                        completions=[[7], [8]],
                        logprobs=np.full((2, 4), -0.5, dtype=np.float32),
                    )
                    yield self.rbs_mod.ScoredRolloutBatch(
                        rollout=rollout,
                        rewards=np.array([0.0, 1.0], dtype=np.float32),
                        reward_components={},
                        generation_time_s=0.1,
                        reward_time_s=0.0,
                    )

            def update_weights(self, m, step):
                sync_steps.append(step)
                return 0.0

        src = _BuiltInFakeSource()
        src.gt_mod = self.gt
        src.rbs_mod = self.rbs

        cfg = self.gt.GRPOConfig(
            **_base_grpo_cfg_kwargs(
                rollout_backend="ttml_in_process_sync",
                per_device_train_batch_size=2,
                num_iterations=2,
                gradient_accumulation_steps=1,
                num_generations=2,
            )
        )
        trainer = object.__new__(self.gt.GRPOTrainer)
        trainer.config = cfg
        trainer.optimizer_dict = {"type": "AdamW", "lr": 1e-4}
        trainer.callbacks = []
        trainer.model_source = "Qwen/Qwen3-4B"
        trainer.reward_funcs = [lambda completions, **_: [0.0] * len(completions)]
        trainer.reward_func = trainer.reward_funcs[0]
        trainer._reward_func_names = ["reward"]
        trainer.model = model
        trainer.tokenizer = tokenizer
        trainer.rollout_sampler = None
        trainer.metrics = {}
        trainer.global_step = 0
        trainer._step_start_time = 0.0
        trainer._weight_sync_time_s = 0.0
        trainer._train_called = False
        trainer._pad_token = 0
        trainer._optimizer = sys.modules["ttml.common.utils"].create_optimizer(model, trainer.optimizer_dict)
        trainer._lr_scheduler = None
        trainer._monitor_cb = None
        trainer._batch_layout = sys.modules["ttml.trainers.grpo_trainer.distributed"].resolve_batch_layout()
        trainer._completions_per_microbatch = 2
        trainer._num_generation_batches = 2
        trainer.rollout_batch_source = src
        trainer._compute_policy_nlog_probs = lambda inp, tgt: _FakeTensor(np.zeros(inp.shape, np.float32))  # type: ignore[method-assign]
        # Exact 5-argument lambda matching test_grpo_trainer.py!
        trainer._compute_loss_and_backward = lambda nlog_new, m, old, adv, n: loss_calls.append((nlog_new, m, old, adv, n))  # type: ignore[method-assign]

        trainer.train()

        self.assertEqual(len(loss_calls), 4)  # 2 batches * 2 iterations
        self.assertEqual(sync_steps, [2])  # synced after batch 0 (step 2), NOT after last batch (step 4)

    def test_end_to_end_basemanager_ipc_grpo_trainer_and_peft_upload_over_bridge(self) -> None:
        """Full end-to-end test: live BaseManager server -> BaseManagerRolloutBatchSource -> GRPOTrainer -> PEFT upload."""
        import ttt_grpo_trainer_run

        rollout_q: queue.Queue[Any] = queue.Queue()
        metrics_q: queue.Queue[Any] = queue.Queue()
        exc_q: queue.Queue[Any] = queue.Queue()
        control = _FakeControlWithBytes()
        control.set_model_version(2)

        class _TestBridgeServer(BaseManager):
            pass

        _TestBridgeServer.register("get_rollout_buffer", callable=lambda: rollout_q)
        _TestBridgeServer.register("get_metrics_queue", callable=lambda: metrics_q)
        _TestBridgeServer.register("get_exception_queue", callable=lambda: exc_q)
        _TestBridgeServer.register("get_control", callable=lambda: control)

        with tempfile.TemporaryDirectory() as tmp:
            sock = os.path.join(tmp, "bridge.sock")
            out_dir = Path(tmp) / "run_out"
            adapters_dir = out_dir / "adapters"
            metrics_path = out_dir / "train_metrics.jsonl"

            mgr = _TestBridgeServer(address=sock, authkey=bridge_client.DEFAULT_AUTHKEY)
            server = mgr.get_server()
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                # Queue:
                #   1. Stale sample (ver=0, cur=2, max_staleness=1 -> filtered by RLBridgeClient)
                #   2. Dropped-group sentinel int (42)
                #   3. Oversized sample (len=100 > max_seq_len=32)
                #   4. Degenerate sample (only pos 0 masked -> 0 shifted completion tokens)
                #   5-8. Four valid multi-turn samples (2 steps x 2 samples/step)
                rollout_q.put(bridge_client.encode_rollout_sample(_make_multiturn_sample(model_version=0)))
                rollout_q.put(42)
                rollout_q.put(bridge_client.encode_rollout_sample(_make_multiturn_sample(seq_len=100, model_version=2)))
                rollout_q.put(
                    bridge_client.encode_rollout_sample(
                        _make_multiturn_sample(seq_len=8, model_version=2, mask_positions=[0])
                    )
                )
                valid_samples = [
                    _make_multiturn_sample(seq_len=12, model_version=2, advantage=0.8, reward=1.0),
                    _make_multiturn_sample(seq_len=10, model_version=2, advantage=-0.8, reward=-1.0),
                    _make_multiturn_sample(seq_len=14, model_version=2, advantage=0.5, reward=0.5),
                    _make_multiturn_sample(seq_len=11, model_version=2, advantage=-0.5, reward=-0.5),
                ]
                for s in valid_samples:
                    rollout_q.put(bridge_client.encode_rollout_sample(s))

                client = bridge_client.RLBridgeClient(sock)
                client.connect(timeout_s=5.0)

                def _fake_export_peft(model, hf_spec, adapter_dir, *, base_model_name_or_path):
                    p = Path(adapter_dir)
                    p.mkdir(parents=True, exist_ok=True)
                    (p / "adapter_config.json").write_text(
                        json.dumps({"base_model_name_or_path": base_model_name_or_path}), encoding="utf-8"
                    )
                    (p / "adapter_model.safetensors").write_bytes(b"FAKE_PEFT_BYTES")

                source = self.bms.BaseManagerRolloutBatchSource(
                    client=client,
                    num_steps=2,
                    samples_per_step=2,
                    max_staleness=1,
                    max_seq_len=32,
                    poll_timeout_s=1.0,
                    sync_interval=1,
                    stop_server_on_close=True,
                )
                weight_sync_hook = self.bms.make_peft_weight_sync_hook(
                    client=client,
                    hf_spec={"spec": "qwen3"},
                    adapters_dir=adapters_dir,
                    base_model_name="Qwen/Qwen3-4B-Instruct-2507",
                    sync_interval=1,
                    upload_lora_over_bridge=True,
                    export_peft_fn=_fake_export_peft,
                )

                model = _FakeLoraModel()
                tokenizer = _FakeTokenizer()
                cfg = self.gt.GRPOConfig(
                    **_base_grpo_cfg_kwargs(
                        output_dir=str(out_dir),
                        gradient_accumulation_steps=2,
                        prompts_to_train=2,
                        use_clip_grad_norm=True,
                        clip_grad_norm_max_norm=1.0,
                        disable_default_monitor=False,
                    )
                )
                cb = ttt_grpo_trainer_run.JsonlMetricsCallback(
                    metrics_path=metrics_path,
                    client=client,
                    total_steps=2,
                )
                trainer = self.ext.ExternalLoRAGRPOTrainer(
                    model=model,
                    tokenizer=tokenizer,
                    rollout_batch_source=source,
                    config=cfg,
                    optimizer_dict={"type": "AdamW", "lr": 2e-5, "weight_decay": 0.0},
                    weight_sync_hook=weight_sync_hook,
                    is_clip_min=0.5,
                    is_clip_max=2.0,
                    kl_beta=0.02,
                    callbacks=[cb],
                    model_source="Qwen/Qwen3-4B-Instruct-2507",
                )

                def _fake_policy_nlog_probs(inp: np.ndarray, tgt: np.ndarray) -> _FakeTensor:
                    base_val = np.full(inp.shape, 1.0, dtype=np.float32)
                    if model._adapter_disabled:
                        return _FakeTensor(base_val - 0.1, requires_grad=False)
                    return _FakeTensor(base_val, requires_grad=False) + (model.lora_a - float(model.lora_a._val.data[0, 0]))

                trainer._compute_policy_nlog_probs = _fake_policy_nlog_probs  # type: ignore[method-assign]
                trainer.train()

                # Verify both steps synced PEFT bytes over the bridge (including final step 2).
                self.assertEqual([v for v, _ in control.published_bytes], [1, 2])
                for _, files in control.published_bytes:
                    self.assertEqual(set(files.keys()), {"adapter_config.json", "adapter_model.safetensors"})
                    self.assertEqual(files["adapter_model.safetensors"], b"FAKE_PEFT_BYTES")

                # Verify token allowance returned equals exact consumed completion tokens
                # (1 from degenerate sample's pos-0 + sum of valid samples).
                expected_tokens = 1 + sum(int(s.completion_mask.sum()) for s in valid_samples)
                self.assertEqual(control.get_token_allowance(), expected_tokens)
                self.assertTrue(control.is_stopped())

                # Verify train_metrics.jsonl written with full parity schema.
                lines = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(lines), 2)
                self.assertEqual([r["step"] for r in lines], [1, 2])
                for rec in lines:
                    for key in (
                        "step",
                        "valid_samples",
                        "grad_norm",
                        "step_time_s",
                        "model_version",
                        "published",
                        "loss",
                        "pg_loss",
                        "kl_to_base",
                        "logp_gap_abs",
                        "is_oob_frac",
                        "ess_norm",
                        "n_comp_tokens",
                        "reward",
                        "win_or_draw",
                        "win",
                        "illegal",
                    ):
                        self.assertIn(key, rec)
                    self.assertEqual(rec["valid_samples"], 2)
                    self.assertEqual(rec["published"]["mode"], "bytes")

                # Verify default GRPOMonitor also wrote grpo_metrics.csv cleanly alongside train_metrics.jsonl.
                csv_path = out_dir / "grpo_metrics.csv"
                self.assertTrue(csv_path.is_file())
                csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(csv_lines), 3)  # header + 2 steps
                self.assertIn("kl_to_base", csv_lines[0])
                self.assertIn("ess_norm", csv_lines[0])
                self.assertNotIn("weight_sync_info", csv_lines[0])

                # Also test shared-FS publish_lora + sync_interval=2 via make_peft_weight_sync_hook.
                fs_hook = self.bms.make_peft_weight_sync_hook(
                    client=client,
                    hf_spec={"spec": "qwen3"},
                    adapters_dir=adapters_dir / "shared_fs",
                    base_model_name="Qwen/Qwen3-4B-Instruct-2507",
                    sync_interval=2,
                    upload_lora_over_bridge=False,
                    tokenizer=tokenizer,
                    export_peft_fn=_fake_export_peft,
                )
                self.assertEqual(fs_hook(model, 1), {})
                pub2 = fs_hook(model, 2)
                self.assertEqual(pub2["mode"], "path")
                self.assertEqual(len(control.published_paths), 1)
                self.assertEqual(len(tokenizer.saved_dirs), 1)
            finally:
                server.stop_event.set()
                server.listener.close()
                t.join(timeout=2.0)

    def test_runner_cli_parser(self) -> None:
        import ttt_grpo_trainer_run

        args = ttt_grpo_trainer_run.parse_args(
            [
                "--bridge-address",
                "127.0.0.1:5555",
                "--steps",
                "10",
                "--samples-per-step",
                "4",
                "--kl-beta",
                "0.0",
                "--upload-lora-over-bridge",
                "--report-to",
                "wandb",
                "--run-name",
                "ttt-bh-test",
            ]
        )
        self.assertEqual(args.bridge_address, "127.0.0.1:5555")
        self.assertEqual(args.steps, 10)
        self.assertEqual(args.samples_per_step, 4)
        self.assertEqual(args.kl_beta, 0.0)
        self.assertTrue(args.upload_lora_over_bridge)
        self.assertEqual(args.report_to, "wandb")
        self.assertEqual(args.run_name, "ttt-bh-test")


if __name__ == "__main__":
    unittest.main()
