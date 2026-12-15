# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the wiring of the e4m3 decode writer W1 (``kv_row_writer_q.cpp``, P2 F1 M2; b5-model ``p2/P2_F1_CPU_SPEC.md`` s3, ``P2_F1_CPU_SPEC_v3.md`` s1.2 / s3).  No device: ``kv_row_stage`` runs against recorded fakes of the program builders.

* the bf16 stages are untouched: the same kernel file, the same compile / runtime args, no define, no opt level (bit for bit as before M2);
* the e4m3 stage: ``kv_row_writer_q.cpp`` with ``KQ_KS`` = 0 / 1, built at the gate's opt level, the runtime args of the old writer (+ the flag address last), the pool dtype and row width checked (512 plain / 576 K-split);
* the N1 flag: ``KQ_NAN_FLAG`` + one more accessor AFTER the cache's + the flag address as runtime arg 5, an e4m3 feature only; ``kv_pool.nan_flag_*`` build / zero / read the ``[1, 1, 32, 16]`` uint32 tensor (word 0 of each lane page);
* the kernel source: THE quantizer header, no typecast / float, the CB + semaphore protocol identical to ``kv_row_writer_ks.cpp`` (the part the audit already knows), the row write sized by ``row_bytes<KS>()``, the page from ``index[lane]``,
  the flag only for a NaN row; the chain's two call sites pass the pool format and the flag;
* every wiring MUTANT must be caught.
Run from the repo root as every host test: ``env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> pytest --confcutdir=tests`` (never ``--noconftest``).
"""

import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout as kl
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_pool
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

TTNN = Path(kv_pool.__file__).parent
HERE = Path(__file__).resolve().parent
KERNELS = TTNN / "fused" / "qsa_q4" / "kernels"
FP8, BF16 = ttnn.DataType.FP8_E4M3, ttnn.DataType.BFLOAT16


class T:
    """A fake device tensor: what ``kv_row_stage`` reads of one."""

    def __init__(self, name, shape, dtype, addr):
        self.name, self.shape, self.dtype, self._addr = name, tuple(shape), dtype, addr

    def buffer_address(self):
        return self._addr


def tensors(fmt="bf16", ks=False, cols=None):
    dt = FP8 if fmt == "e4m3" else BF16
    width = cols or (kl.KvLayout(fmt, ks).row_cols if fmt == "e4m3" else (544 if ks else 512))
    return (
        T("v", (1, 1, 32, 5248), BF16, 0x1000),
        T("idx", (1, 1, 1, 32), ttnn.uint32, 0x2000),
        T("pool", (1, 1, 4096, width), dt, 0x3000),
        T("flag", (1, 1, 32, 16), ttnn.uint32, 0x4000),
    )


def build(q4, fmt, ks, flag=False, cols=None, lanes=3):
    """Run ``kv_row_stage`` and its ``kernels`` callback; returns (stage, the one recorded reader_kernel call)."""
    calls = []

    def reader_kernel(source, cores, compile_args, runtime_args, defines=(), named=(), opt_level=None, **extra):
        calls.append(
            dict(
                source=source,
                cores=cores,
                compile=list(compile_args),
                runtime=list(runtime_args),
                defines=list(defines),
                opt=opt_level,
                extra=extra,
                named=named,
            )
        )
        return "KD"

    v, idx, pool, fl = tensors(fmt, ks, cols)
    real = fp.reader_kernel
    fp.reader_kernel = reader_kernel
    try:
        kw = {} if fmt == "bf16" and not flag else dict(fmt=fmt)
        if flag:
            kw["nan_flag"] = fl
        stage = q4.kv_row_stage(v, idx, pool, lanes=range(lanes), v_first=156, ks=ks, **kw)
        out = stage.kernels({"acc": lambda t: [f"acc:{t.name}"], "staging_set": "SET"})
    finally:
        fp.reader_kernel = real
    assert out == ["KD"] and len(calls) == 1
    return stage, calls[0]


def check_bf16_is_untouched(q4):
    for ks in (False, True):
        stage, c = build(q4, "bf16", ks)
        assert c["source"] == (q4.KV_ROW_WRITER_KS if ks else q4.KV_ROW_WRITER)
        assert c["defines"] == [] and c["opt"] is None and c["extra"] == {} and c["named"] == ()
        assert c["compile"] == ["acc:v", "acc:idx", "acc:pool"]
        assert [r[1] for r in c["runtime"]] == [[0x1000, 0x2000, 0x3000, 156, lane] for lane in range(3)]
        assert [r[0] for r in c["runtime"]] == stage.cores and c["cores"] == "SET"
        assert [t.name for t in stage.io] == ["v", "idx", "pool"]


def check_e4m3_stage(q4):
    for ks in (False, True):
        stage, c = build(q4, "e4m3", ks)
        assert c["source"] == q4.KV_ROW_WRITER_Q and q4.KV_ROW_WRITER_Q.endswith("kv_row_writer_q.cpp")
        assert c["defines"] == [("KQ_KS", "1" if ks else "0")]
        assert c["opt"] == q4.KV_ROW_WRITER_Q_OPT == "O2"
        assert c["compile"] == ["acc:v", "acc:idx", "acc:pool"]
        assert [r[1] for r in c["runtime"]] == [[0x1000, 0x2000, 0x3000, 156, lane] for lane in range(3)]
        assert [t.name for t in stage.io] == ["v", "idx", "pool"]


def check_nan_flag(q4):
    for ks in (False, True):
        stage, c = build(q4, "e4m3", ks, flag=True)
        assert c["defines"] == [("KQ_KS", "1" if ks else "0"), ("KQ_NAN_FLAG", "1")]
        assert c["compile"] == [
            "acc:v",
            "acc:idx",
            "acc:pool",
            "acc:flag",
        ]  # the flag's accessor follows the cache's (the kernel reads it at cache_args.next_compile_time_args_offset())
        assert [r[1] for r in c["runtime"]] == [
            [0x1000, 0x2000, 0x3000, 156, lane, 0x4000] for lane in range(3)
        ]  # runtime arg 5
        assert [t.name for t in stage.io] == ["v", "idx", "pool", "flag"]


def check_refusals(q4, expect_error):
    # the pool dtype and the writer must agree, both ways
    with expect_error(ValueError, "agree"):
        v, idx, pool, _ = tensors("e4m3", False)
        q4.kv_row_stage(v, idx, pool, lanes=range(2), ks=False, fmt="bf16")
    with expect_error(ValueError, "agree"):
        v, idx, pool, _ = tensors("bf16", False)
        q4.kv_row_stage(v, idx, pool, lanes=range(2), ks=False, fmt="e4m3")
    with expect_error(ValueError, "fmt"):
        v, idx, pool, _ = tensors("bf16", False)
        q4.kv_row_stage(v, idx, pool, lanes=range(2), ks=False, fmt="fp8")
    # the row width: 512 plain, 576 K-split (544 e4m3 bytes are not 64 B aligned; a bf16-width pool of the other format is a silent shift)
    for ks, bad in ((False, 544), (True, 544), (True, 512), (False, 576)):
        with expect_error(ValueError, "row is"):
            v, idx, pool, _ = tensors("e4m3", ks, cols=bad)
            q4.kv_row_stage(v, idx, pool, lanes=range(2), ks=ks, fmt="e4m3")
    # the flag is an e4m3 writer feature
    with expect_error(ValueError, "nan_flag"):
        v, idx, pool, fl = tensors("bf16", False)
        q4.kv_row_stage(v, idx, pool, lanes=range(2), ks=False, nan_flag=fl)


def check_everything(q4, expect_error):
    check_bf16_is_untouched(q4)
    check_e4m3_stage(q4)
    check_nan_flag(q4)
    check_refusals(q4, expect_error)


def test_the_stage_wiring(expect_error):
    check_everything(qsa_q4, expect_error)


def test_the_gate_level_is_the_build_level():
    assert (
        qsa_q4.KV_ROW_WRITER_Q_OPT == "O2"
    )  # tests/test_kv_quant_budget_no_device.py measures the instruction budget at this level


# --------------------------------------------------------------------------------------------------------------------------------------- nan flag tensor helpers
class FlagFake:
    """The few ttnn calls of the flag helpers, recorded."""

    def __init__(self, monkeypatch):
        self.log = []
        self.dev_words = None

        def from_torch(t, dtype=None, layout=None, device=None, memory_config=None):
            self.log.append(("from_torch", tuple(t.shape), dtype, layout, device))
            self.last = t
            return SimpleNamespace(host=t.to(torch.int64), dev=device)  # (torch compares int64, not uint32)

        def copy_host_to_device_tensor(host, dev):
            self.log.append(("copy", tuple(host.host.shape), bool((host.host == 0).all())))

        def to_torch(t, mesh_composer=None):
            self.log.append(("to_torch", mesh_composer))
            return self.dev_words

        monkeypatch.setattr(ttnn, "from_torch", from_torch)
        monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy_host_to_device_tensor)
        monkeypatch.setattr(ttnn, "to_torch", to_torch)
        monkeypatch.setattr(ttnn, "ConcatMeshToTensor", lambda dev, dim: ("concat", dim))


def check_flag_helpers(kvp, monkeypatch):
    f = FlagFake(monkeypatch)
    flag = kvp.nan_flag_create("mesh")
    assert f.log[-1] == ("from_torch", (1, 1, 32, 16), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "mesh")
    assert f.last.dtype == torch.uint32 and bool((f.last.to(torch.int64) == 0).all())
    kvp.nan_flag_reset(flag)
    assert f.log[-1] == (
        "copy",
        (1, 1, 32, 16),
        True,
    )  # a zero host tensor over the device tensor (never a fill: the adapter does it between requests)
    words = torch.zeros(2, 1, 32, 16, dtype=torch.int64)  # two devices
    words[0, 0, 3, 0], words[1, 0, 31, 0] = 7, 1
    words[0, 0, 3, 1] = 99  # word 1 is not the count
    f.dev_words = words.to(torch.uint32)
    got = kvp.nan_flag_read("mesh", flag)
    assert f.log[-1] == ("to_torch", ("concat", 0))
    assert got.shape == (2, 32) and got.dtype.kind in "iu"
    assert int(got[0, 3]) == 7 and int(got[1, 31]) == 1 and int(got.sum()) == 8


def test_the_flag_helpers(monkeypatch):
    check_flag_helpers(kv_pool, monkeypatch)


# --------------------------------------------------------------------------------------------------------------------------------------- the kernel source
def kernel_text(name="kv_row_writer_q.cpp"):
    return (KERNELS / name).read_text()


def test_the_kernel_uses_the_quantizer_header_and_nothing_else_to_convert():
    text = kernel_text()
    code = "\n".join(line.split("//")[0] for line in text.splitlines())
    assert '#include "kv_quant.h"' in code and "kv_quant::write_row<KS>(lane, pack, row, nan)" in code
    for banned in ("typecast", "float", "double", "bfloat", "SFPU", "sfpu"):
        assert banned not in code, f"{banned!r} in the W1 kernel: every pool byte goes through kv_quant.h"
    assert not re.search(
        r"\bpack_tile\b", code
    )  # (``pack_tiles`` is the 16-tile constant; ``pack_tile`` the packer call)
    assert re.search(r"#ifndef KQ_KS\s*\n#error", code), "KQ_KS must be a required define"
    assert "kv_quant::row_bytes<KS>()" in code and "noc.async_write(row, cache, row_bytes," in code
    assert ".page_id = index[lane], .offset_bytes = 0}" in code  # the page of the lane, from the host-staged row index


def protocol(text):
    """The CB / semaphore / handoff skeleton of a row writer: everything from the reservations through the invalidates after the handoff waits."""
    a = text.index("CircularBuffer(cb_pack).reserve_back(pack_tiles);")
    b = text.index("key_normalized_handoff.wait_min(1);\n    invalidate_l1_cache();") + len(
        "key_normalized_handoff.wait_min(1);\n    invalidate_l1_cache();"
    )
    return text[a:b]


def test_the_cb_and_semaphore_protocol_is_the_one_of_the_ks_writer():
    assert protocol(kernel_text()) == protocol(kernel_text("kv_row_writer_ks.cpp"))
    tail_q, tail_ks = kernel_text(), kernel_text("kv_row_writer_ks.cpp")
    for t in (tail_q, tail_ks):
        assert t.rstrip().endswith("key_rotated_handoff.set(0);\n    key_normalized_handoff.set(0);\n}")
        assert t.index("noc.async_write_barrier();") < t.index(
            "key_rotated_handoff.set(0);"
        )  # the handoff is released only after the write has landed


def test_the_flag_is_written_only_for_a_nan_row_and_never_cleared():
    text = kernel_text()
    a, b = text.index("#if KQ_NAN_FLAG"), text.index("#endif", text.index("#if KQ_NAN_FLAG"))
    block = text[a:b]
    assert "if (nan != 0) {" in block and "flag[0] = nan;" in block and ".page_id = lane, .offset_bytes = 0}" in block
    assert block.index("async_write(flag") > block.index("flag[0] = nan;")
    assert "get_arg_val<uint32_t>(5)" in block and "cache_args.next_compile_time_args_offset()" in block
    assert block.count("async_write") == 1
    # the flag write is before the barrier: one barrier covers the row and the flag
    assert text.index("noc.async_write_barrier();") > text.rindex("#endif")


def test_every_sim_rung_mutant_anchor_is_in_the_kernel():
    """``tests/perf/qsa/sim_kvq_rungs.py`` damages the kernel by text replacement: a reformat of the kernel must not silently turn a mutant into the control."""
    import ast

    text = (HERE / "perf" / "qsa" / "sim_kvq_rungs.py").read_text()
    start = text.index("BROKEN = {")
    broken = ast.literal_eval(text[start + len("BROKEN = ") : text.index("}  # fmt: skip", start) + 1])
    kernel = kernel_text()
    assert len(broken) >= 10
    for name, (old, new, rung) in broken.items():
        if old is None:
            continue
        assert (
            kernel.count(old) == 1
        ), f"sim mutant {name}: anchor found {kernel.count(old)} times in kv_row_writer_q.cpp"
        assert new != old and rung in ("Q1", "Q2", "Q3")


def test_the_chain_passes_the_pool_format_and_the_flag_at_both_call_sites():
    stock = (TTNN / "qsa_stock.py").read_text()
    assert stock.count("fmt=self.layout.fmt,") == 2 and stock.count("nan_flag=self.nan_flag,") == 2
    assert (
        "nan_flag=None,\n" in stock and "self.nan_flag = nan_flag" in stock
    )  # (K-D: ring_pos=False follows it in the signature)
    assert "the bf16 writers never emit 0x7F" in stock  # nan_flag on a bf16 chain is refused


# --------------------------------------------------------------------------------------------------------------------------------------- mutants
Q4_MUTANTS = {
    "e4m3_uses_the_ks_writer": ("            source = KV_ROW_WRITER_Q\n", "            source = KV_ROW_WRITER_KS\n"),
    "ks_define_inverted": ('("KQ_KS", "1" if ks else "0")', '("KQ_KS", "0" if ks else "1")'),
    "opt_level_dropped": ("kw = dict(defines=defines, opt_level=KV_ROW_WRITER_Q_OPT)", "kw = dict(defines=defines)"),
    "flag_define_missing": ('+ ([("KQ_NAN_FLAG", "1")] if nan_flag is not None else [])', ""),
    "flag_accessor_before_cache": (
        "                *acc(kv_cache),\n                *(acc(nan_flag) if nan_flag is not None else []),\n",
        "                *(acc(nan_flag) if nan_flag is not None else []),\n                *acc(kv_cache),\n",
    ),
    "flag_accessor_missing": ("                *(acc(nan_flag) if nan_flag is not None else []),\n", ""),
    "flag_address_missing": ("extra = [nan_flag.buffer_address()] if nan_flag is not None else []", "extra = []"),
    "flag_address_before_lane": (
        "                            lane,\n                            *extra,\n",
        "                            *extra,\n                            lane,\n",
    ),
    "flag_not_in_io": (
        "io = [v_ws, row_index, kv_cache] + ([nan_flag] if nan_flag is not None else [])",
        "io = [v_ws, row_index, kv_cache]",
    ),
    "dtype_not_checked": ('if pool_fp8 != (fmt == "e4m3"):', "if False:"),
    "width_not_checked": ("if kv_cache.shape[-1] != want:", "if False:"),
    "flag_on_bf16_allowed": ('if nan_flag is not None and fmt != "e4m3":', "if False:"),
    "bf16_gets_defines": (
        "source, defines, extra, kw = KV_ROW_WRITER_KS if ks else KV_ROW_WRITER, (), [], {}",
        "source, defines, extra, kw = KV_ROW_WRITER_KS if ks else KV_ROW_WRITER, (), [], dict(opt_level=KV_ROW_WRITER_Q_OPT)",
    ),
    "bf16_ks_uses_plain": ("KV_ROW_WRITER_KS if ks else KV_ROW_WRITER, (), [], {}", "KV_ROW_WRITER, (), [], {}"),
    "plain_width_is_ks": (
        'return kv_layout.KvLayout("e4m3", bool(ks)).row_cols',
        'return kv_layout.KvLayout("e4m3", True).row_cols',
    ),
    "fmt_not_validated": ('if fmt not in ("bf16", "e4m3"):', "if False:"),
}
KVP_MUTANTS = {
    "flag_read_returns_word1": ("[:, :, 0]", "[:, :, 1]"),
    "flag_dtype_wrong": (
        "dtype=ttnn.uint32, layout=lay, device=dev, memory_config=mem)\n\n\ndef nan_flag_reset",
        "dtype=ttnn.bfloat16, layout=lay, device=dev, memory_config=mem)\n\n\ndef nan_flag_reset",
    ),
    "flag_one_lane_page_short": ("NAN_FLAG_LANES, NAN_FLAG_WORDS = 32, 16", "NAN_FLAG_LANES, NAN_FLAG_WORDS = 32, 8"),
    "flag_reset_is_a_noop": (
        "    ttnn.copy_host_to_device_tensor(\n        ttnn.from_torch(_flag_host(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), flag\n    )",
        "    pass",
    ),
    "flag_read_without_composer": (
        "host = ttnn.to_torch(flag, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))\n    words",
        "host = ttnn.to_torch(flag)\n    words",
    ),
}


def load_module(path: Path, package: str, old: str, new: str, name: str):
    text = path.read_text()
    assert (
        text.count(old) == 1
    ), f"mutant {name}: anchor found {text.count(old)} times in {path.name}: the source changed, update the mutant"
    spec = importlib.util.spec_from_loader(f"{package}._mut_{name}", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = package
    mod.__file__ = str(path)
    sys.modules[spec.name] = mod
    exec(compile(text.replace(old, new), f"<{name}>", "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize("name", sorted(Q4_MUTANTS))
def test_every_stage_wiring_mutant_is_caught(name, expect_error):
    old, new = Q4_MUTANTS[name]
    mut = load_module(
        TTNN / "fused" / "qsa_q4" / "__init__.py",
        "models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.qsa_q4",
        old,
        new,
        name,
    )
    try:
        check_everything(mut, expect_error)
    except (Exception, pytest.fail.Exception):  # noqa: BLE001
        return
    pytest.fail(f"mutant {name} survived")


@pytest.mark.parametrize("name", sorted(KVP_MUTANTS))
def test_every_flag_helper_mutant_is_caught(name, monkeypatch):
    old, new = KVP_MUTANTS[name]
    mut = load_module(TTNN / "kv_pool.py", "models.demos.blackhole.qwen4_35b_a3b.ttnn", old, new, name)
    try:
        check_flag_helpers(mut, monkeypatch)
    except (Exception, pytest.fail.Exception):  # noqa: BLE001
        return
    pytest.fail(f"mutant {name} survived")
