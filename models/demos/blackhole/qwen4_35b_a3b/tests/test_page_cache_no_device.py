# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QWEN4_DROP_WEIGHT_CACHE (``ttnn/page_cache.py``): drop-behind of the converter weight files, host only (no device, mock cluster descriptor).

Run (never without --noconftest): env -u TT_VISIBLE_DEVICES python -m pytest --noconftest -p no:cacheprovider tests/test_page_cache_no_device.py
"""
import ctypes
import json
import mmap
import os
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import pytest

from models.demos.blackhole.qwen4_35b_a3b.config import LINEAR
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn import page_cache
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(page_cache.ENV, raising=False)
    page_cache._noted.clear()
    yield
    page_cache._noted.clear()


@pytest.fixture
def advised(monkeypatch):
    """Record every posix_fadvise as (path, offset, length, advice) instead of calling it."""
    calls = []

    def fake(fd, off, n, advice):
        calls.append((os.readlink(f"/proc/self/fd/{fd}"), off, n, advice))

    monkeypatch.setattr(page_cache.os, "posix_fadvise", fake)
    return calls


def _file(tmp_path, name, size=4096):
    p = tmp_path / name
    p.write_bytes(b"x" * size)
    return p


def test_flag_default_off_and_only_one_turns_it_on(monkeypatch):
    assert not page_cache.enabled()
    for v, want in (("0", False), ("", False), ("true", False), ("1", True)):
        monkeypatch.setenv(page_cache.ENV, v)
        assert page_cache.enabled() is want


def test_off_notes_nothing_and_never_advises(tmp_path, advised):
    page_cache.note(_file(tmp_path, "a"))
    assert not page_cache._noted
    assert page_cache.drop_noted() == {"files": 0, "bytes": 0, "errors": 0} and advised == []


def test_on_drops_each_noted_file_once(tmp_path, monkeypatch, advised):
    monkeypatch.setenv(page_cache.ENV, "1")
    a, b = _file(tmp_path, "a", 4096), _file(tmp_path, "b", 8192)
    for p in (a, b, a):  # a read twice (two tensors of one file, or a re-read) is dropped once
        page_cache.note(p)
    assert advised == []  # noting never drops: the host tensor still maps the file
    out = page_cache.drop_noted()
    assert advised == [(str(a), 0, 0, os.POSIX_FADV_DONTNEED), (str(b), 0, 0, os.POSIX_FADV_DONTNEED)]
    assert out == {"files": 2, "bytes": 4096 + 8192, "errors": 0}
    advised.clear()
    assert page_cache.drop_noted()["files"] == 0 and advised == []


def test_errors_are_counted_not_raised(tmp_path, monkeypatch):
    monkeypatch.setenv(page_cache.ENV, "1")
    page_cache.note(tmp_path / "gone")  # deleted / never existed
    ok = _file(tmp_path, "ok")
    page_cache.note(ok)

    def boom(fd, off, n, advice):
        raise OSError(22, "EINVAL")

    monkeypatch.setattr(page_cache.os, "posix_fadvise", boom)
    out = page_cache.drop_noted()
    assert out["errors"] == 2 and out["files"] == 0  # the missing file and the failing advise; nothing propagates
    assert not page_cache._noted


# ---- the real page cache: why the drop comes AFTER the host tensor is freed --------------------------------------------------------
_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]


def _resident(path) -> float:
    fd = os.open(path, os.O_RDONLY)
    n = os.fstat(fd).st_size
    a = _libc.mmap(None, n, 1, 1, fd, 0)
    pages = (n + 4095) // 4096
    vec = (ctypes.c_ubyte * pages)()
    assert _libc.mincore(a, n, vec) == 0
    _libc.munmap(a, n)
    os.close(fd)
    return sum(v & 1 for v in vec) / pages


def test_real_cache_dropped_only_after_unmap(tmp_path, monkeypatch):
    monkeypatch.setenv(page_cache.ENV, "1")
    p = _file(tmp_path, "w.tensorbin", 8 << 20)
    fd = os.open(p, os.O_RDWR)
    os.fsync(fd)
    os.close(fd)
    fd = os.open(p, os.O_RDONLY)
    mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ)  # what ttnn.load_tensor does: a lazy mapping read at to_device
    sum(mm[::4096])  # touch every page
    if _resident(p) < 0.99:
        pytest.skip("page cache residency not measurable here")
    page_cache.note(p)
    page_cache.drop_noted()
    assert _resident(p) > 0.99  # still mapped: DONTNEED is a no-op (a drop right after load_tensor would do nothing)
    mm.close()
    os.close(fd)
    page_cache.note(p)
    page_cache.drop_noted()
    if _resident(p) > 0.99:
        pytest.skip("filesystem ignores DONTNEED (tmpfs?)")
    assert _resident(p) < 0.01


# ---- the two readers note, the model build drops ----------------------------------------------------------------------------------
def _converter_unit(tmp_path):
    d = tmp_path / "layer00" / "gdn_in"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"files": {"0": {"file": "chip0.tensorbin"}}, "shape": [2, 2]}))
    (d / "chip0.tensorbin").write_bytes(b"x" * 4096)
    return d / "chip0.tensorbin"


@pytest.mark.parametrize("module", ["layer", "weights"])
@pytest.mark.parametrize("flag", ["1", "0"])
def test_unit_host_notes_after_the_load_and_never_drops_there(tmp_path, monkeypatch, advised, module, flag):
    import importlib

    import ttnn

    mod = importlib.import_module(f"models.demos.blackhole.qwen4_35b_a3b.ttnn.{module}")
    f = _converter_unit(tmp_path)
    monkeypatch.setenv(page_cache.ENV, flag)
    seen = []

    def fake_load(path):
        seen.append((path, set(page_cache._noted)))  # nothing noted yet: the note follows the load
        return "host-tensor"

    monkeypatch.setattr(ttnn, "load_tensor", fake_load)
    assert mod.Unit("layer00", tmp_path).host("gdn_in", 0) == "host-tensor"
    assert seen == [(str(f), set())]
    assert list(page_cache._noted) == ([str(f)] if flag == "1" else [])
    assert advised == []  # the reader only notes; the mapping is alive until the consumer is done


def test_model_build_drops_after_every_layer(tmp_path, monkeypatch, advised):
    from models.demos.blackhole.qwen4_35b_a3b.tests import test_model_no_device as T

    monkeypatch.setenv(page_cache.ENV, "1")
    ids, log, drops = (0, 1, 2), [], []
    real = page_cache.drop_noted

    def spy():
        drops.append([os.path.basename(p) for p in page_cache._noted])
        return real()

    monkeypatch.setattr(page_cache, "drop_noted", spy)

    def layer_factory(spec):
        page_cache.note(_file(tmp_path, f"layer{spec.index}"))  # the layer reads one weight file
        return T.FakeLayer(spec.index, "gdn" if spec.kind == LINEAR else "qsa", log)

    M.Qwen4Model(
        None, CFG, None, layer_ids=ids, layer_factory=layer_factory, parts_factory=lambda b: T.FakeParts(log, True),
        hooks=T.RecordingHooks(log), options=M.ModelOptions(split_trace=True, use_trace=False), driver=T.FakeDriver(log),
    )  # fmt: skip
    assert drops == [
        ["layer0"],
        ["layer1"],
        ["layer2"],
    ]  # one drop per layer, each right after ITS layer (not at the end only)
    assert [os.path.basename(c[0]) for c in advised] == ["layer0", "layer1", "layer2"]
