# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of DSV41_FZ_SDPA_KC (tt/fz_sdpa_kc.py), no device, against the recording mock of ttnn of test_kfa_qks_cpu.py:
the flag gate and layer roles; sparse_sdpa_v2 without kc builds exactly the program of the committed base (kernels, args, defines,
CBs, semaphores, io, hash key); with kc the reader / writer / compute carry the right defines, the cache accessor sits where the
defines say, the token CB exists only for the writer role, every CB id is unique per core and the cache buffer is in the io list;
the same inside the fused QKS program; and the cases the cache does not cover fall back to the stock program.
With the RISC-V toolchain present: the preprocessed s2_* kernels without S2_KC are identical to the base commit's.
Run: pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_fzs_kc_cpu.py
"""

import importlib.util
import os
import subprocess
import sys
import types

import pytest

if "ttnn" not in sys.modules and importlib.util.find_spec("ttnn") is None:
    sys.modules["ttnn"] = types.ModuleType("ttnn")

from models.demos.blackhole.deepseek_v41_flash.tests.test_kfa_qks_cpu import (  # noqa: E402
    _O,
    CAT,
    _cores_of,
    _mock_ttnn,
)

PKG = "models.demos.blackhole.deepseek_v41_flash.tt"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
BASE = os.environ.get("FZS_BASE", "511436d1f25")


def _fresh(monkeypatch, gx=12, gy=10):
    m = _mock_ttnn(gx, gy)
    m.uint8 = "uint8"
    for k in list(sys.modules):
        if k.startswith(PKG) or k == "ttnn":
            monkeypatch.delitem(sys.modules, k)
    monkeypatch.setitem(sys.modules, "ttnn", m)
    for k, v in CAT.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("DSV41_QKH_KVFUSE", "1")
    return m


def _git_show(path):
    """``path`` of the base commit; the test is skipped where there is no git checkout holding it (the CPU-test image mounts models/ without .git)"""
    try:
        return subprocess.run(
            ["git", "-C", REPO, "show", f"{BASE}:{path}"], capture_output=True, text=True, check=True
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"needs a git checkout with commit {BASE} (FZS_BASE)")


def _base_sdpa2(m):
    """the base commit's tt/sdpa2.py as a module bound to the mock"""
    src = _git_show("models/demos/blackhole/deepseek_v41_flash/tt/sdpa2.py")
    mod = types.ModuleType("sdpa2_base")
    mod.__file__ = os.path.join(HERE, "tt", "sdpa2.py")
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def _inputs(m, T, dtype="fp8_e4m3"):
    dev = m.Device()
    Tn = m.Tensor
    return dict(
        q=Tn([1, T, 32, 512], "bfloat16", "TILE_LAYOUT", dev),
        kv=Tn([1, 1, 4000, 512], dtype, "ROW_MAJOR_LAYOUT", dev),
        idx=Tn([1, 1, T, 640], "uint32", "ROW_MAJOR_LAYOUT", dev),
        sink=Tn([1, 1, 1, 32], "bfloat16", "ROW_MAJOR_LAYOUT", dev),
        c=Tn([1, T, 1, 512], "bfloat16", "TILE_LAYOUT", dev),
        s=Tn([1, T, 1, 512], "bfloat16", "TILE_LAYOUT", dev),
        buf=Tn([1, 1, 128, 70144], "uint8", "ROW_MAJOR_LAYOUT", dev),
        dev=dev,
    )


def _ckc():
    return _O(math_fidelity="HiFi4", math_approx_mode=False, fp32_dest_acc_en=True)


def _desc(prog, io=None):
    """comparable view of a program descriptor (the output tensor's address, new per call, as 'OUT')"""
    out = io[-1].buffer_address() if io else None
    ks = []
    for k in prog.kernels:
        rt = {(x, y): list(v) for x, col in dict(k.runtime_args).items() for y, v in col.items()}
        ks.append(
            (
                os.path.basename(k.kernel_source),
                list(k.compile_time_args),
                sorted(_cores_of(k.core_ranges)),
                sorted(rt.items()),
                ["OUT" if v == out else v for v in k.common_runtime_args],
                sorted(k.defines or []),
                getattr(k.config, "__dict__", k.config) if not isinstance(k.config, str) else k.config,
            )
        )
    cbs = [
        (
            sorted(_cores_of(c.core_ranges)),
            c.total_size,
            [(f.buffer_index, f.data_format, f.page_size) for f in c.format_descriptors],
        )
        for c in prog.cbs
    ]
    sems = [(s.id, sorted(_cores_of(s.core_ranges)), s.initial_value) for s in prog.semaphores]
    return ks, cbs, sems


def _call(S2, a, T, post, kc=None, k_chunk=128):
    p = dict(c=a["c"], s=a["s"], nh=9, compact=True) if post else None
    return S2.sparse_sdpa_v2(
        a["q"],
        a["kv"],
        a["idx"],
        512,
        0.044,
        k_chunk,
        5,
        _ckc(),
        a["sink"],
        W=4,
        post=p,
        **({} if kc is None else {"kc": kc}),
    )


def test_flag_and_roles(monkeypatch):
    monkeypatch.delenv("DSV41_FZ_SDPA_KC", raising=False)
    monkeypatch.delenv("DSV41_FZ_SDPA_KCH", raising=False)
    from models.demos.blackhole.deepseek_v41_flash.tt import fz_sdpa_kc as F

    assert not F.enabled()
    lay = types.SimpleNamespace(ratio=2, indexer=None, mesh_device=object())
    assert F.kc_arg(lay) is None  # flag off
    assert F.role(types.SimpleNamespace(ratio=0, indexer=object())) is None  # window layer
    assert F.role(types.SimpleNamespace(ratio=2, indexer=object())) == "w"
    assert F.role(types.SimpleNamespace(ratio=1, indexer=None)) == "r"
    monkeypatch.setenv("DSV41_FZ_SDPA_KC", "1")
    assert F.enabled()
    assert F.kc_arg(lay) is None  # no buffer for this device
    F._BUF[id(lay.mesh_device)] = "buf"
    try:
        assert F.kc_arg(lay) == dict(role="r", buf="buf", helpers=False)
    finally:
        F._BUF.pop(id(lay.mesh_device))
    assert F.PAGE == 64 * 1088 + 512 and F.PAGE % 64 == 0  # (DRAM page alignment)
    assert max(t * 4 + 4 - 1 for t in range(24)) < F.MAX_PAGES


@pytest.mark.parametrize("T", [4, 6, 8, 12, 16, 24])
@pytest.mark.parametrize("post", [False, True])
def test_off_is_base(T, post, monkeypatch):
    if post and T in (12, 24):
        pytest.skip("post only at T <= 8 or T % 8 == 0 (and T 12 / 24 run without it)")
    m = _fresh(monkeypatch)
    from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2

    base = _base_sdpa2(m)
    a = _inputs(m, T)
    _call(S2, a, T, post)
    io1, p1 = m.programs[-1]
    _call(base, a, T, post)
    io0, p0 = m.programs[-1]
    assert _desc(p1, io1) == _desc(p0, io0)
    assert p1.custom_program_hash == p0.custom_program_hash
    assert [id(t) for t in io1[:-1]] == [id(t) for t in io0[:-1]]


@pytest.mark.parametrize("T", [4, 6, 8, 12, 16, 24])
@pytest.mark.parametrize("role", ["w", "r"])
def test_kc_descriptor(T, role, monkeypatch):
    m = _fresh(monkeypatch)
    from models.demos.blackhole.deepseek_v41_flash.tt import fz_sdpa_kc as F
    from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2

    a = _inputs(m, T)
    post = T in (4, 6, 8, 16)
    _call(S2, a, T, post)
    h_off = m.programs[-1][1].custom_program_hash
    _call(S2, a, T, post, kc=dict(role=role, buf=a["buf"]))
    io, prog = m.programs[-1]
    assert prog.custom_program_hash != h_off
    assert any(t is a["buf"] for t in io) and io[-1] is not a["buf"]
    by = {os.path.basename(k.kernel_source): k for k in prog.kernels}
    rd, wr, cp = (dict(by[n].defines) for n in ("s2_reader.cpp", "s2_writer.cpp", "s2_compute.cpp"))
    want = "1" if role == "w" else "2"
    assert rd["S2_KC"] == wr["S2_KC"] == cp["S2_KC"] == want
    assert set(wr) - {"S2_NORTA_W", "S2_POST"} == {"S2_KC"}
    assert int(rd["KC_PAGE"]) == F.PAGE and int(rd["KC_TILE_BYTES"]) == F.TILE_BYTES and rd["KC_NCH"] == "4"
    assert rd["KC_CB_KIN"] == "3" and rd["KC_CB_TOK"] == cp["KC_CB_TOK"] == "36"
    r = by["s2_reader.cpp"]
    cta, addr = int(rd["KC_CTA"]), int(rd["KC_ADDR"])
    assert (
        r.compile_time_args[cta : cta + 2] == [2, 2048] and len(r.compile_time_args) == cta + 2
    )  # (mock accessor args)
    assert r.common_runtime_args[addr] == a["buf"].buffer_address() and int(rd["KC_CRTA"]) == addr + 1
    seen = {}
    for cb in prog.cbs:
        for c in _cores_of(cb.core_ranges):
            for f in cb.format_descriptors:
                assert (c, f.buffer_index) not in seen
                seen[(c, f.buffer_index)] = cb.total_size
    has_tok = any(f.buffer_index == 36 for cb in prog.cbs for f in cb.format_descriptors)
    assert has_tok == (role == "w")


def test_kc_not_covered(monkeypatch):
    m = _fresh(monkeypatch)
    from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2

    a = _inputs(m, 8)
    _call(S2, a, 8, False, k_chunk=64)
    ref = _desc(m.programs[-1][1], m.programs[-1][0])
    _call(S2, a, 8, False, kc=dict(role="r", buf=a["buf"]), k_chunk=64)  # 10 chunks > G: one core holds two
    assert _desc(m.programs[-1][1], m.programs[-1][0]) == ref
    a16 = _inputs(m, 8, dtype="bfloat16")
    _call(S2, a16, 8, False)
    ref = _desc(m.programs[-1][1], m.programs[-1][0])
    _call(S2, a16, 8, False, kc=dict(role="w", buf=a16["buf"]))  # bf16 pool: other tile size
    assert _desc(m.programs[-1][1], m.programs[-1][0]) == ref


@pytest.mark.parametrize("T", [4, 6, 8, 12, 16])
@pytest.mark.parametrize("role", ["w", "r"])
def test_kc_in_qks(T, role, monkeypatch):
    m = _fresh(monkeypatch)
    from models.demos.blackhole.deepseek_v41_flash.tt import kf_attn_qks as KQ
    from models.demos.blackhole.deepseek_v41_flash.tt import qkh_kvstep as QKF

    a = _inputs(m, T)
    dev, Tn = a["dev"], m.Tensor
    kvn = Tn([1, 1, T, 512], "bfloat16", "TILE_LAYOUT", dev)
    q = Tn([1, 1, T, 4096], "bfloat16", "TILE_LAYOUT", dev)
    pos = Tn([T], "int32", "ROW_MAJOR_LAYOUT", dev)
    pt = Tn([2, 8194], "int32", "ROW_MAJOR_LAYOUT", dev)
    ids = Tn([T, 1, 1, 512], "uint32", "ROW_MAJOR_LAYOUT", dev)
    lat = Tn([1, 1, T, 512], "bfloat16", "TILE_LAYOUT", dev) if role == "w" else None
    kvs = dict(
        ring_base=2560, layer_key=5, ratio=2, src_off=128, topk_out=640, ring_rows=160, nq=4 if T % 4 == 0 else 6
    )
    post = dict(c=a["c"], s=a["s"], nh=9, compact=True) if T in (4, 6, 8, 16) else None
    d = QKF.Deferred(kvn, q, a["c"], a["s"], T)
    r = KQ.attend(
        d,
        a["kv"],
        lat,
        pos,
        pt,
        ids,
        kvs,
        scale=0.04,
        split=5,
        ckc=_ckc(),
        sink=a["sink"],
        post=post,
        kc=dict(role=role, buf=a["buf"]),
    )
    assert r is not None
    io, prog = m.programs[-1]
    assert any(t is a["buf"] for t in io) and r[2] is io[-1]
    rd = [dict(k.defines) for k in prog.kernels if k.kernel_source.endswith("s2_reader.cpp")][0]
    assert rd["S2_KC"] == ("1" if role == "w" else "2") and "S2_QKS" in rd
    assert int(rd["KC_CTA"]) > int(rd["QKS_POS_CTA"]) and int(rd["KC_ADDR"]) > int(rd["QKS_POS_ADDR"])
    seen = set()
    for cb in prog.cbs:
        for c in _cores_of(cb.core_ranges):
            for f in cb.format_descriptors:
                assert (c, f.buffer_index) not in seen
                seen.add((c, f.buffer_index))


GXX = "/mnt/tt-data/ssinghal/tests/tt-metal/runtime/sfpi/compiler/bin/riscv-tt-elf-g++"


@pytest.mark.skipif(not os.path.exists(GXX), reason="no RISC-V toolchain")
@pytest.mark.parametrize("name", ["s2_reader.cpp", "s2_writer.cpp", "s2_compute.cpp"])
@pytest.mark.parametrize("defs", [[], ["S2_POST"], ["S2_QKS", "S2_POST"], ["S2_NORTA_W=10", "S2_POST"]])
def test_stock_preprocessed_identical(name, defs, tmp_path):
    """without S2_KC the kernel's preprocessed text equals the base commit's (comments and line markers aside)"""
    cur = os.path.join(HERE, "tt", "sdpa2_kernels", name)
    old = tmp_path / name
    old.write_text(_git_show(f"models/demos/blackhole/deepseek_v41_flash/tt/sdpa2_kernels/{name}"))

    def pp(path):
        src = tmp_path / ("noinc_" + os.path.basename(str(path)) + str(abs(hash(str(path)))))
        src.write_text("".join(ln for ln in open(path).readlines() if not ln.lstrip().startswith("#include")))
        cmd = [GXX, "-E", "-P", "-nostdinc", "-undef"] + [f"-D{d}" for d in defs] + [str(src)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[:500]
        out = r.stdout
        return [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.strip().startswith("//")]

    assert pp(cur) == pp(old)


@pytest.mark.parametrize("T", [4, 6, 8, 12, 16, 24])
@pytest.mark.parametrize("role", ["r", "n"])
def test_kch_descriptor(T, role, monkeypatch):
    """chunk-0 helpers: S2_KCH on reader + writer, semaphores KCH_SEM0..+3 (after the merge / qks ids) on every SDPA core; role n has no
    cache (no S2_KC, no buffer); the index-layer role never gets helpers"""
    m = _fresh(monkeypatch)
    from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2

    a = _inputs(m, T)
    post = T in (4, 6, 8, 16)
    _call(S2, a, T, post, kc=dict(role=role, buf=a["buf"] if role == "r" else None, helpers=True))
    io, prog = m.programs[-1]
    by = {os.path.basename(k.kernel_source): dict(k.defines) for k in prog.kernels}
    rd, wr, cp = by["s2_reader.cpp"], by["s2_writer.cpp"], by["s2_compute.cpp"]
    G = 5
    assert rd["S2_KCH"] == wr["S2_KCH"] == "1" and int(rd["KCH_SEM0"]) == G + 4 and "S2_KCH" not in cp
    assert ("S2_KC" in rd) == (role == "r") and any(t is a["buf"] for t in io) == (role == "r")
    s2 = set().union(*[_cores_of(k.core_ranges) for k in prog.kernels])
    ids = {}
    for s in prog.semaphores:
        for c in _cores_of(s.core_ranges):
            assert (c, s.id) not in ids
            ids[(c, s.id)] = s.initial_value
    assert all(ids.get((c, G + 4 + j)) == 0 for c in s2 for j in range(4))
    assert max(i for _, i in ids) < 16
    _call(S2, a, T, post, kc=dict(role="w", buf=a["buf"], helpers=True))
    rdw = [dict(k.defines) for k in m.programs[-1][1].kernels if k.kernel_source.endswith("s2_reader.cpp")][0]
    assert "S2_KCH" not in rdw and rdw["S2_KC"] == "1"


def test_kch_needs_norta(monkeypatch):
    m = _fresh(monkeypatch)
    monkeypatch.setenv("DSV41_SDPA2_NORTA", "0")
    from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2

    a = _inputs(m, 8)
    _call(S2, a, 8, False)
    ref = _desc(m.programs[-1][1], m.programs[-1][0])
    _call(S2, a, 8, False, kc=dict(role="n", buf=None, helpers=True))  # helpers need the NORTA place: stock program
    assert _desc(m.programs[-1][1], m.programs[-1][0]) == ref


def test_kc_arg_roles(monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import fz_sdpa_kc as F

    md = object()
    F._BUF[id(md)] = "buf"
    try:
        lay = lambda ratio, idx: types.SimpleNamespace(ratio=ratio, indexer=idx, mesh_device=md)
        monkeypatch.setenv("DSV41_FZ_SDPA_KC", "1")
        monkeypatch.delenv("DSV41_FZ_SDPA_KCH", raising=False)
        assert F.kc_arg(lay(2, None)) == dict(role="r", buf="buf", helpers=False)
        assert F.kc_arg(lay(0, None)) is None
        monkeypatch.setenv("DSV41_FZ_SDPA_KCH", "1")
        assert F.kc_arg(lay(2, None)) == dict(role="r", buf="buf", helpers=True)
        assert F.kc_arg(lay(1, object())) == dict(role="w", buf="buf", helpers=False)
        assert F.kc_arg(lay(0, None)) == dict(role="n", buf=None, helpers=True)
        monkeypatch.setenv("DSV41_FZ_SDPA_KC", "0")
        assert F.kc_arg(lay(2, None)) is None  # (helpers on readers only with the cache)
        assert F.kc_arg(lay(0, None)) == dict(role="n", buf=None, helpers=True)
    finally:
        F._BUF.pop(id(md))
