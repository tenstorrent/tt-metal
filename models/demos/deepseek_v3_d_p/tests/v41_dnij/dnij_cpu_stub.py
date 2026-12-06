# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only bootstrap for the dnij port's T0 tests (DS41F-0183): NO device, NO real ttnn.

``install()`` must run before anything under test is imported. It
  * puts this tree first on sys.path and drops every OTHER tt-metal checkout (a CPU venv's .pth files add one, and the
    ``models`` namespace packages would otherwise merge modules from both trees),
  * blocks real device modules (``ttnn.*`` submodules, ``tt_lib``, ``blaze``, ``ttml``, ``tracy``, ``triage``): an import
    raises ImportError instead of reaching UMD / /dev/tenstorrent,
  * installs ``ttnn`` = a torch-backed stub of exactly the ops kv_export / rm_writer / the shim call, with the preconditions
    of the real ops asserted (tile-aligned TILE writes, same-dtype fills, update_padded_kv_cache's ``kv_actual_global =
    r x sp`` landing rule from TtCSA._write_rm's docstring), and a use-after-deallocate check,
  * installs a stub ``models.demos.deepseek_v3_d_p.utils.kv_cache_utils`` (``init_kvpe_cache``, ``DRAMZeroFill``): the real
    module imports device ops at load.

The stub does not model numerics: ``typecast`` keeps the values (bfp8 rounding is a device question, T1 / T3). Tensors are
bf16 on the host, one copy standing for every chip (the export is replicated)."""

from __future__ import annotations

import builtins
import importlib.abc
import itertools
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[5]  # .../tests/v41_dnij -> tests -> deepseek_v3_d_p -> demos -> models -> tree
DENY = ("tt_lib", "blaze", "ttml", "tracy", "triage", "tt_llk_perf", "_ttnn")


class _DenyDeviceModules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top in DENY or fullname.startswith("ttnn."):
            raise ImportError(f"{fullname}: device module blocked in the CPU-only dnij T0 tests")
        return None


def _foreign(p: str) -> bool:
    """A sys.path entry inside another tt-metal checkout (not site-packages / the interpreter)."""
    q = str(Path(p).resolve()) if p else p
    if not q or q.startswith(str(ROOT)) or "site-packages" in q or "/lib/python" in q:
        return False
    return "tt-metal" in q or "tt-blaze" in q


# ---- the ttnn stub ------------------------------------------------------------------------------------------------------
bfloat16, bfloat8_b, float32, uint32, uint8 = "bfloat16", "bfloat8_b", "float32", "uint32", "uint8"
TILE_LAYOUT, ROW_MAJOR_LAYOUT = "TILE", "ROW_MAJOR"
TILE_SIZE = 32
DRAM_MEMORY_CONFIG = "DRAM"
_addr = itertools.count(1 << 20, 1 << 16)
STATS = {"sync": 0, "dealloc": 0, "fill": [], "upkc": []}


class Mesh:
    def __init__(self, shape=(8, 4)):
        self.shape = tuple(shape)

    def dram_grid_size(self):
        return types.SimpleNamespace(x=8, y=1)


MESH = Mesh()


class FakeTensor:
    def __init__(self, t: torch.Tensor, dtype=bfloat16, layout=ROW_MAJOR_LAYOUT, device=None):
        self._t = t
        self.dtype, self.layout, self._dev = dtype, layout, device or MESH
        self._addr = next(_addr)

    @property
    def t(self) -> torch.Tensor:
        if self._t is None:
            raise RuntimeError("stub ttnn: use of a deallocated tensor")
        return self._t

    @property
    def shape(self):
        return tuple(self.t.shape)

    def buffer_address(self):
        return self._addr

    def buffer_num_pages(self):
        """Native pages, as the device buffer counts them: TILE 32x32 tiles, ROW_MAJOR one row each."""
        *lead, rows, width = self.shape
        n = 1
        for d in lead:
            n *= int(d)
        return n * ((rows // 32) * (width // 32) if self.layout == TILE_LAYOUT else rows)

    def device(self):
        return self._dev

    def is_allocated(self):
        return self._t is not None


def _like(x: FakeTensor, t: torch.Tensor, dtype=None, layout=None) -> FakeTensor:
    return FakeTensor(t, x.dtype if dtype is None else dtype, x.layout if layout is None else layout, x._dev)


def reshape(x, shape, **_):
    return _like(x, x.t.reshape(list(shape)).clone())


def permute(x, dims, **_):
    return _like(x, x.t.permute(list(dims)).contiguous())


def slice(x, starts, ends, **_):  # noqa: A001 (ttnn's name)
    t = x.t
    assert len(starts) == len(ends) == t.dim(), (starts, ends, t.shape)
    for d, (a, b) in enumerate(zip(starts, ends)):
        assert 0 <= a < b <= t.shape[d], f"slice dim {d}: [{a}, {b}) of {t.shape[d]}"
    if x.layout == TILE_LAYOUT:
        assert starts[-2] % TILE_SIZE == 0 and ends[-2] % TILE_SIZE == 0, f"TILE slice rows [{starts[-2]}, {ends[-2]})"
    idx = tuple(builtins.slice(a, b) for a, b in zip(starts, ends))
    return _like(x, t[idx].clone())


def typecast(x, dtype, **_):
    return _like(x, x.t.clone(), dtype=dtype)


def to_layout(x, layout, **_):
    return _like(x, x.t.clone(), layout=layout)


def deallocate(x, *_, **__):
    if isinstance(x, FakeTensor):
        x._t = None
        STATS["dealloc"] += 1


def synchronize_device(*_, **__):
    STATS["sync"] += 1


def from_torch(x, dtype=None, layout=None, device=None, **_):
    return FakeTensor(x.to(torch.bfloat16).clone(), dtype or bfloat16, layout or ROW_MAJOR_LAYOUT, device)


def to_torch(x, **_):
    return x.t.clone()


def get_device_tensors(x):
    return [x]


def ReplicateTensorToMesh(dev):  # noqa: N802 (ttnn's name)
    return None


def _fill_cache_for_user_(cache, x, batch, update_idx=0):
    assert cache.layout == TILE_LAYOUT and x.layout == TILE_LAYOUT, (cache.layout, x.layout)
    assert x.dtype == cache.dtype, f"fill_cache_for_user_: input {x.dtype} into a {cache.dtype} cache"
    rows = x.shape[-2]
    assert x.shape[:2] == (1, 1) and x.shape[-1] == cache.shape[-1], (x.shape, cache.shape)
    assert update_idx % TILE_SIZE == 0 and rows % TILE_SIZE == 0, (update_idx, rows)
    assert 0 <= batch < cache.shape[0] and update_idx + rows <= cache.shape[2], (batch, update_idx, rows, cache.shape)
    cache.t[batch, 0, update_idx : update_idx + rows] = x.t[0, 0]
    STATS["fill"].append((cache._addr, int(batch), int(update_idx), int(rows)))


def _update_padded_kv_cache(cache, x, *, slot_idx, layer_idx, num_layers, kv_actual_global, cluster_axis, **_):
    """The RM export write: with kv_actual_global = r x sp and r % rows == 0 every chip lands on local row r (TtCSA._write_rm,
    tt-metal-1017-serve csa.py:915-922) -- asserted, not assumed."""
    assert cache.layout == ROW_MAJOR_LAYOUT and x.layout == ROW_MAJOR_LAYOUT, (cache.layout, x.layout)
    assert x.dtype == cache.dtype, (x.dtype, cache.dtype)
    sp = int(cache.device().shape[cluster_axis])
    assert kv_actual_global % sp == 0, (kv_actual_global, sp)
    r, rows = kv_actual_global // sp, x.shape[-2]
    assert (
        r % rows == 0
    ), f"update_padded_kv_cache lands on local row {r} only when it is a multiple of the {rows}-row piece"
    b = slot_idx * num_layers + layer_idx
    assert 0 <= b < cache.shape[0] and r + rows <= cache.shape[2], (b, r, rows, cache.shape)
    cache.t[b, 0, r : r + rows] = x.t[0, 0]
    STATS["upkc"].append((cache._addr, int(b), int(r), int(rows)))


def _ttnn_module() -> types.ModuleType:
    m = types.ModuleType("ttnn")
    m.__file__ = __file__  # (a stub: the module-origin guard tells it from the real one)
    m.__dict__["__dnij_stub__"] = True
    for name in (
        "bfloat16",
        "bfloat8_b",
        "float32",
        "uint32",
        "uint8",
        "TILE_LAYOUT",
        "ROW_MAJOR_LAYOUT",
        "TILE_SIZE",
        "DRAM_MEMORY_CONFIG",
        "reshape",
        "permute",
        "slice",
        "typecast",
        "to_layout",
        "deallocate",
        "synchronize_device",
        "from_torch",
        "to_torch",
        "get_device_tensors",
        "ReplicateTensorToMesh",
    ):
        setattr(m, name, globals()[name])
    m.kv_cache = types.SimpleNamespace(fill_cache_for_user_=_fill_cache_for_user_)
    m.experimental = types.SimpleNamespace(
        deepseek_prefill=types.SimpleNamespace(update_padded_kv_cache=_update_padded_kv_cache)
    )
    return m


def _kv_cache_utils_module() -> types.ModuleType:
    m = types.ModuleType("models.demos.deepseek_v3_d_p.utils.kv_cache_utils")
    m.__dict__["__dnij_stub__"] = True

    def init_kvpe_cache(
        kvpe_cache_head_dim,
        mesh_device,
        seq_len,
        mesh_shape,
        sp_axis,
        num_kvpe_cache_layers,
        num_users=1,
        dtype=None,
        layout=TILE_LAYOUT,
        **_,
    ):
        rows = int(seq_len) // int(mesh_shape[sp_axis])
        t = torch.zeros(
            int(num_users) * int(num_kvpe_cache_layers), 1, rows, int(kvpe_cache_head_dim), dtype=torch.bfloat16
        )
        return FakeTensor(t, dtype or bfloat8_b, layout, mesh_device)

    class DRAMZeroFill:
        @staticmethod
        def op(t):
            t.t.zero_()

        @staticmethod
        def op_range(t, first_page, num_pages):
            """Logical pages [first_page, first_page + num_pages). The stub models whole dim-0 batches only (all the
            export asks for); a TILE page run inside a batch is not row-contiguous in torch order."""
            per = t.buffer_num_pages() // int(t.shape[0])
            assert first_page % per == 0 and num_pages % per == 0, (first_page, num_pages, per)
            assert 0 <= first_page and first_page + num_pages <= t.buffer_num_pages(), (first_page, num_pages)
            t.t[first_page // per : (first_page + num_pages) // per].zero_()

    m.init_kvpe_cache, m.DRAMZeroFill = init_kvpe_cache, DRAMZeroFill
    return m


def install() -> types.ModuleType:
    """Idempotent. Returns the stub ttnn."""
    cur = sys.modules.get("ttnn")
    if cur is not None and not getattr(cur, "__dnij_stub__", False):
        raise RuntimeError(
            "the real ttnn is already imported: the dnij T0 tests run on CPU only (see dnij_cpu_stub.py)"
        )
    sys.path[:] = [str(ROOT)] + [p for p in sys.path if p != str(ROOT) and not _foreign(p)]
    if not any(isinstance(f, _DenyDeviceModules) for f in sys.meta_path):
        sys.meta_path.insert(0, _DenyDeviceModules())
    if cur is None:
        sys.modules["ttnn"] = _ttnn_module()
    sys.modules.setdefault("models.demos.deepseek_v3_d_p.utils.kv_cache_utils", _kv_cache_utils_module())
    return sys.modules["ttnn"]


def assert_from_this_tree(*modules) -> None:
    """Every module under test was loaded from this checkout (not another tt-metal on sys.path)."""
    for mod in modules:
        f = str(Path(mod.__file__).resolve())
        assert f.startswith(str(ROOT)), f"{mod.__name__} loaded from {f}, not {ROOT}"
