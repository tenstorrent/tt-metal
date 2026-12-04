# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""[DO NOT MERGE] Data-free mock warm, experimental (A/B CI run only; a reviewed version goes to the feature branch).
Loaded in the warm's child pytest by the driver. Only on a mock (TT_METAL_MOCK_CLUSTER_DESC_PATH set).

MW_DATAFREE = comma list of steps, default "b,c":
  b   random inputs -> zeros: torch.randn/rand/randn_like/rand_like/normal/bernoulli and Tensor.normal_/uniform_
      (randint, randperm, arange, multinomial, Tensor.random_ untouched: indices, page tables, positions)
  c   ttnn.from_torch with a device -> ttnn.empty of the same per-device spec, plus the mapper's tensor topology (no host
      conversion, no write); falls back to the real call for anything unusual. ttnn.to_torch of a DEVICE tensor ->
      torch.zeros of the logical (composed) shape; host tensors go the real way.
  a, d  (measurement only, not used in CI) comparison helpers pass; big goldens return zeros.
"""

import collections
import json
import os
import re
import sys
import time

import pytest

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
STEPS = {s.strip() for s in os.environ.get("MW_DATAFREE", "b,c").split(",") if s.strip()}
_OUT = os.environ.get("MW_DF_OUT")
_file = open(_OUT, "w") if (_OUT and MOCK) else None
COUNT = collections.Counter()  # patch hits and fallbacks (by reason)
TIME = collections.Counter()  # seconds in the real from_torch/to_torch (fallbacks) and in the fakes


# ---------------------------------------------------------------- (b) random inputs -> zeros
def _patch_random():
    import torch

    zeros, zeros_like = torch.zeros, torch.zeros_like

    def _drop(kw):
        kw.pop("generator", None)
        return kw

    def randn(*args, **kw):
        COUNT["b.randn"] += 1
        return zeros(*args, **_drop(kw))

    def rand(*args, **kw):
        COUNT["b.rand"] += 1
        return zeros(*args, **_drop(kw))

    def randn_like(x, *args, **kw):
        COUNT["b.randn_like"] += 1
        return zeros_like(x, *args, **_drop(kw))

    def rand_like(x, *args, **kw):
        COUNT["b.rand_like"] += 1
        return zeros_like(x, *args, **_drop(kw))

    orig_normal = torch.normal

    def normal(*args, **kw):
        kw = _drop(kw)
        size = kw.pop("size", None)
        if size is None and len(args) >= 3:
            size = args[2]
        if size is not None:
            COUNT["b.normal"] += 1
            out = kw.pop("out", None)
            return zeros(size, dtype=kw.get("dtype"), device=kw.get("device"), out=out) if out is not None else zeros(
                size, dtype=kw.get("dtype"), device=kw.get("device")
            )
        mean = args[0] if args else kw.get("mean", 0.0)
        std = args[1] if len(args) > 1 else kw.get("std", 1.0)
        tensors = [t for t in (mean, std) if isinstance(t, torch.Tensor)]
        if not tensors or "out" in kw:
            COUNT["b.normal_fallback"] += 1
            return orig_normal(*args, **kw)
        COUNT["b.normal"] += 1
        shape = torch.broadcast_shapes(*[t.shape for t in tensors])
        return zeros(shape, dtype=tensors[0].dtype if tensors[0].is_floating_point() else torch.float32)

    def bernoulli(x, *args, **kw):
        COUNT["b.bernoulli"] += 1
        kw = _drop(kw)
        out = kw.get("out")
        if out is not None:
            return out.zero_()
        return zeros_like(x)

    def normal_(self, *args, **kw):
        COUNT["b.normal_"] += 1
        return self.zero_()

    def uniform_(self, *args, **kw):
        COUNT["b.uniform_"] += 1
        return self.zero_()

    torch.randn, torch.rand, torch.randn_like, torch.rand_like = randn, rand, randn_like, rand_like
    torch.normal, torch.bernoulli = normal, bernoulli
    torch.Tensor.normal_, torch.Tensor.uniform_ = normal_, uniform_


# ---------------------------------------------------------------- (c) from_torch / to_torch without data
_composers = {}  # id(composer) -> (composer, ("concat", dim) | ("2d", dims, mesh_shape or None))
_torch_dtype_of = {}  # ttnn DataType -> torch dtype of to_torch's result


class _Mimic(Exception):
    """An error the real call raises too (re-raised as RuntimeError)."""


def _patch_conversion():
    import torch
    import ttnn

    real_from_torch = ttnn.from_torch
    real_to_torch = ttnn.to_torch
    real_concat = ttnn.concat_mesh_to_tensor_composer
    real_create_composer = ttnn.create_mesh_composer

    def concat_mesh_to_tensor_composer(mesh_device, dim, *args, **kw):
        composer = real_concat(mesh_device, dim, *args, **kw)
        _composers[id(composer)] = (composer, ("concat", dim))
        return composer

    def create_mesh_composer(mesh_device, config, *args, **kw):
        composer = real_create_composer(mesh_device, config, *args, **kw)
        try:
            # MeshComposerConfig exposes nothing to Python but its repr:
            #   MeshComposerConfig(dims: [0, 2]) / MeshComposerConfig(dims: [0, 2], mesh_shape_override=MeshShape([2, 2]))
            text = repr(config)
            dims = [int(v) for v in re.search(r"dims: \[([^\]]*)\]", text).group(1).split(",") if v.strip()]
            m = re.search(r"mesh_shape_override=MeshShape\(\[([^\]]*)\]\)", text)
            shape = [int(v) for v in m.group(1).split(",")] if m else list(mesh_device.shape)
            _composers[id(composer)] = (composer, ("2d", dims, shape))
        except Exception:
            COUNT["c.composer_unparsed"] += 1
        return composer

    ttnn.concat_mesh_to_tensor_composer = concat_mesh_to_tensor_composer
    ttnn.create_mesh_composer = create_mesh_composer

    def _unwrap(mapper):
        return mapper.unwrap() if isinstance(mapper, ttnn.ReplicateTensorToMeshWrapper) else mapper

    def _probe(tensor, mapper, dtype, layout, tile, mesh):
        """Real from_torch, onto the same device, of a small tensor of the same rank and torch dtype with the same
        mapper (none = replicated): per-dim shard divisors, the resulting topology, dtype and layout.
        Not cached: a cache would keep mappers (and through them the mesh device) alive across tests."""
        rank = tensor.dim()
        side = max(1, mesh.get_num_devices())
        if side**rank > 1 << 22:
            raise ValueError("probe too big")
        probe_shape = [side] * rank
        kw = dict(dtype=dtype, layout=layout, tile=tile, device=mesh)
        if mapper is not None:
            kw["mesh_mapper"] = mapper
        probe = real_from_torch(torch.zeros(probe_shape, dtype=tensor.dtype), **kw)
        shard = list(probe.shape)
        if len(shard) != rank or any(s <= 0 or side % s for s in shard):
            raise ValueError(f"probe shard {shard} of {probe_shape}")
        divisors = [side // s for s in shard]
        result = (divisors, probe.tensor_topology(), probe.dtype, probe.layout)
        ttnn.deallocate(probe)
        COUNT["c.from_torch.probe"] += 1
        return result

    def from_torch(tensor, dtype=None, *, spec=None, tile=None, pad_value=None, layout=None, device=None,
                   memory_config=None, mesh_mapper=None, cq_id=None, preserve_nan_values=False, col_tilize=False,
                   enable_bfloat_opt=False):
        kw = dict(spec=spec, tile=tile, pad_value=pad_value, layout=layout, device=device, memory_config=memory_config,
                  mesh_mapper=mesh_mapper, cq_id=cq_id, preserve_nan_values=preserve_nan_values,
                  col_tilize=col_tilize, enable_bfloat_opt=enable_bfloat_opt)
        t0 = time.perf_counter()
        reason = None
        if device is None:
            reason = "no_device"
        elif not isinstance(tensor, torch.Tensor) or type(tensor) is not torch.Tensor:
            reason = "not_torch_tensor"
        elif tensor.dim() == 0 or tensor.numel() == 0:
            reason = "scalar_or_empty"
        elif tensor.numel() < 4096:
            reason = "small"  # cheap anyway; keep the real path for small (often index / control) tensors
        if reason is None:
            try:
                d, lay, mc, tl = dtype, layout, memory_config, tile
                if spec is not None:
                    d, lay, mc, tl = spec.dtype, spec.layout, spec.memory_config, spec.tile
                mapper = _unwrap(mesh_mapper)
                divisors, topology, pdtype, playout = _probe(tensor, mapper, d, lay, tl, device)
                shape = list(tensor.shape)
                if any(s % k for s, k in zip(shape, divisors)):
                    raise ValueError("uneven shard")
                shape = [s // k for s, k in zip(shape, divisors)]
                if tl is not None and (tl.tile_shape[0], tl.tile_shape[1]) != (32, 32):
                    spec2 = ttnn.TensorSpec(ttnn.Shape(shape), pdtype, playout,
                                            mc if mc is not None else ttnn.DRAM_MEMORY_CONFIG, tl)
                    out = ttnn.allocate_tensor_on_device(spec2, device)
                else:
                    out = ttnn.empty(shape, pdtype, playout, device, mc if mc is not None else ttnn.DRAM_MEMORY_CONFIG)
                out.update_tensor_topology(topology)
                COUNT["c.from_torch.fake"] += 1
                TIME["c.from_torch.fake"] += time.perf_counter() - t0
                return out
            except Exception as error:
                reason = "error:" + type(error).__name__ + ":" + str(error).splitlines()[0][:80] if str(error) else type(error).__name__
        COUNT["c.from_torch.real:" + reason] += 1
        t0 = time.perf_counter()
        try:
            return real_from_torch(tensor, dtype, **kw)
        finally:
            TIME["c.from_torch.real"] += time.perf_counter() - t0

    def _torch_dtype(ttnn_dtype):
        hit = _torch_dtype_of.get(ttnn_dtype)
        if hit is None:
            layout = ttnn.TILE_LAYOUT if ttnn_dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) else ttnn.ROW_MAJOR_LAYOUT
            hit = ttnn.zeros([32, 32], dtype=ttnn_dtype, layout=layout).to_torch().dtype
            _torch_dtype_of[ttnn_dtype] = hit
        return hit

    def to_torch(tensor, dtype=None, *, torch_rank=None, mesh_composer=None, device=None, cq_id=None):
        t0 = time.perf_counter()
        reason = None
        try:
            on_device = ttnn.is_tensor_storage_on_device(tensor)
        except Exception:
            on_device = False
        if not on_device:
            reason = "host"
        if reason is None:
            try:
                shape = list(tensor.shape)
                dist = list(tensor.tensor_topology().distribution_shape())
                shards = 1
                for v in dist:
                    shards *= v
                if mesh_composer is None:
                    if shards > 1:
                        COUNT["c.to_torch.no_composer_raise"] += 1
                        raise _Mimic(f"datafree: (as TT_FATAL) Can't convert a tensor distributed on {dist} mesh to "
                                     "row-major logical tensor. Supply a mesh composer")
                else:
                    rec = _composers.get(id(mesh_composer))
                    if rec is None or rec[0] is not mesh_composer:
                        raise ValueError("unknown composer")
                    if rec[1][0] == "concat":
                        shape[rec[1][1]] *= shards
                    else:
                        dims, mshape = rec[1][1], rec[1][2]
                        if len(mshape) != len(dims):
                            raise ValueError("composer rank")
                        for dim, m in zip(dims, mshape):
                            shape[dim] *= m
                out = torch.zeros(shape, dtype=dtype or _torch_dtype(tensor.dtype))
                if torch_rank is not None:
                    while out.dim() > torch_rank:
                        if out.shape[0] != 1:
                            raise RuntimeError("ttnn: Unable to squeeze to desired rank!")
                        out = out.squeeze(0)
                COUNT["c.to_torch.fake"] += 1
                TIME["c.to_torch.fake"] += time.perf_counter() - t0
                return out
            except _Mimic as error:
                raise RuntimeError(str(error)) from None
            except Exception as error:
                reason = "error:" + type(error).__name__ + ":" + str(error).splitlines()[0][:80] if str(error) else type(error).__name__
        COUNT["c.to_torch.real:" + reason] += 1
        t0 = time.perf_counter()
        try:
            return real_to_torch(tensor, dtype, torch_rank=torch_rank, mesh_composer=mesh_composer, device=device,
                                 cq_id=cq_id)
        finally:
            TIME["c.to_torch.real"] += time.perf_counter() - t0

    ttnn.from_torch = from_torch
    ttnn.to_torch = to_torch


# ---------------------------------------------------------------- (a) comparisons pass
_stubs = {}  # id(original) -> (original, stub)


def _collect_comparisons():
    import importlib

    def pcc_float(name):
        def stub(*args, **kw):
            COUNT["a." + name] += 1
            return True, 1.0

        return stub

    def msg(name, text="data-free: not compared"):
        def stub(*args, **kw):
            COUNT["a." + name] += 1
            return True, text

        return stub

    table = {
        "ttnn.comparison": {"comp_pcc": pcc_float, "comp_ulp": msg},
        "tt_py_test_utils_common.utility_functions": {
            "comp_pcc": pcc_float, "comp_allclose": msg, "comp_allclose_and_pcc": msg, "comp_equal": msg,
            "comp_ulp": msg,
        },
        "tt_py_test_utils_common.utils_for_testing": {
            "assert_with_pcc": pcc_float, "assert_allclose": msg, "assert_with_ulp": msg, "assert_equal": msg,
            "check_with_pcc": msg, "check_with_pcc_without_tensor_printout": msg, "comp_pcc": pcc_float,
            "comp_allclose": msg, "comp_equal": msg, "comp_ulp": msg,
        },
    }
    for modname, names in table.items():
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        for name, make in names.items():
            orig = getattr(mod, name, None)
            if orig is None:
                continue
            if id(orig) not in _stubs:
                _stubs[id(orig)] = (orig, make(name))
            setattr(mod, name, _stubs[id(orig)][1])


_TEST_LOCAL = {"comp_pcc_lowmem": lambda *a, **k: (COUNT.update(["a.comp_pcc_lowmem"]), (True, "PCC: 1.0"))[1]}
_scanned = {}


def _rebind_comparisons():
    """Every loaded module that holds an original helper (by identity) gets the stub; plus known test-local helpers."""
    if not _stubs:
        return
    for modname, mod in list(sys.modules.items()):
        if mod is None or _scanned.get(modname) is mod:
            continue
        d = getattr(mod, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for key, val in list(d.items()):
            hit = _stubs.get(id(val))
            if hit is not None and hit[0] is val:
                d[key] = hit[1]
            elif key in _TEST_LOCAL and callable(val) and getattr(val, "__module__", None) == modname:
                d[key] = _TEST_LOCAL[key]
        # Test modules are imported before the first test; helper modules imported later are scanned again
        _scanned[modname] = mod


# ---------------------------------------------------------------- (d) big goldens
def _patch_goldens():
    import torch

    F = torch.nn.functional
    real = F.scaled_dot_product_attention

    def sdpa(query, key, value, *args, **kw):
        COUNT["d.sdpa"] += 1
        try:
            shape = list(query.shape[:-1]) + [value.shape[-1]]
            return torch.zeros(shape, dtype=query.dtype)
        except Exception:
            return real(query, key, value, *args, **kw)

    F.scaled_dot_product_attention = sdpa


# ---------------------------------------------------------------- hooks
def pytest_configure(config):
    if not MOCK:
        return
    if "b" in STEPS:
        _patch_random()
    if "c" in STEPS:
        _patch_conversion()
    if "d" in STEPS:
        _patch_goldens()
    print(f"\nDATAFREE: steps {sorted(STEPS)}", flush=True)


def pytest_sessionstart(session):
    if MOCK and "a" in STEPS:
        _collect_comparisons()


_listed = None


def _list():
    global _listed
    if _listed is None:
        import ttnn

        _listed = ttnn._ttnn.device.QueuedBuildsReport
    return int(_listed()["listed"])


@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_pyfunc_call(pyfuncitem):
    """Innermost wrapper: sees the body's own outcome before tests.plugins.mock_warm swallows it."""
    if not MOCK:
        yield
        return
    if "a" in STEPS:
        _rebind_comparisons()
    l0 = _list()
    t0 = time.time()
    outcome = yield
    t1 = time.time()
    rec = {"nodeid": pyfuncitem.nodeid, "body_s": round(t1 - t0, 4), "new_kernels": _list() - l0}
    exc = outcome.excinfo
    if exc is not None:
        rec["type"] = exc[0].__name__
        text = str(exc[1]).strip()
        rec["msg"] = text.splitlines()[0][:300] if text else ""
    else:
        rec["type"] = None
    if _file is not None:
        _file.write(json.dumps(rec) + "\n")
        _file.flush()


def pytest_runtest_teardown(item, nextitem):
    # Composers are recorded with a strong ref (id reuse guard); drop them after each test so that no mesh device
    # stays referenced past its fixture. A composer kept across tests is then "unknown": real to_torch.
    _composers.clear()


def pytest_sessionfinish(session, exitstatus):
    if _file is not None:
        _file.write(json.dumps({"session": {"steps": sorted(STEPS), "count": dict(COUNT),
                                             "time_s": {k: round(v, 2) for k, v in TIME.items()}}}) + "\n")
        _file.flush()
