# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device consistency of the ``gdn_step2`` host wrapper with its three kernels (WP1, b2-gdn/WP1_DESIGN.md): the CB id tables, the
reader / writer argument orders and the L1 budget.  The kernels cannot run before the sync audit, so these catch the transcription
errors a device run would otherwise find as a hang."""

import re
from pathlib import Path

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step2 as g

KERNELS = Path(g.__file__).parent / "kernels"
SOURCES = {name: (KERNELS / f"{name}.cpp").read_text() for name in ("reader", "writer", "compute")}


def numeric_cb_ids(text):
    """name -> id of every ``cb_xxx = N`` of the kernel's constexpr declarations."""
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"\b(cb_\w+)\s*=\s*(\d+)\b", text)}


def python_ids():
    """CB id -> (dtype, tiles per push unit) the host allocates (alias views and the split ids included)."""
    ids = {i: d for i, d, _ in (*g.ROW_CBS, *g.ROW_B_CBS)}
    ids.update({g.CB_SEL_R: g.UINT32, g.CB_SEL_W: g.UINT32})
    for view in (g.CB_STATE, g.CB_SMM, g.CB_STATE_B, g.CB_SMM_B, g.CB_SNEW, g.CB_OUTS, g.CB_SNEW_B, g.CB_OUTS_B, g.CB_S1C, g.CB_S1C_B,
                 g.CB_SNEW2, g.CB_OUTS2, g.CB_SNEW2_B, g.CB_OUTS2_B):  # fmt: skip
        ids[view] = g.FP32
    return ids


def test_same_name_same_id_in_all_kernels():
    seen = {}
    for kernel, text in SOURCES.items():
        for name, number in numeric_cb_ids(text).items():
            assert seen.setdefault(name, number) == number, f"{kernel}: {name} = {number}, elsewhere {seen[name]}"


def test_every_kernel_cb_is_allocated_and_ids_are_unique():
    allocated = python_ids()
    by_id = {}
    for kernel, text in SOURCES.items():
        for name, number in numeric_cb_ids(text).items():
            assert number in allocated, f"{kernel}: {name} = {number} is not allocated by the host"
            by_id.setdefault(number, set()).add(name)
    assert all(len(names) == 1 for names in by_id.values()), by_id
    assert max(allocated) < 64


def test_compute_cb_roles_match_the_host_names():
    compute = numeric_cb_ids(SOURCES["compute"])
    host = {
        "cb_state": g.CB_STATE, "cb_smm": g.CB_SMM, "cb_stateb": g.CB_STATE_B, "cb_smmb": g.CB_SMM_B, "cb_snew": g.CB_SNEW,
        "cb_outs": g.CB_OUTS, "cb_snewb": g.CB_SNEW_B, "cb_outsb": g.CB_OUTS_B, "cb_s1c": g.CB_S1C, "cb_s1cb": g.CB_S1C_B,
        "cb_snew2": g.CB_SNEW2, "cb_outs2": g.CB_OUTS2, "cb_snew2b": g.CB_SNEW2_B, "cb_outs2b": g.CB_OUTS2_B,
    }  # fmt: skip
    for name, number in host.items():
        assert compute[name] == number, name
    assert numeric_cb_ids(SOURCES["reader"])["cb_selr"] == g.CB_SEL_R
    assert numeric_cb_ids(SOURCES["writer"])["cb_selw"] == g.CB_SEL_W


def test_row_b_tables_mirror_row_a():
    """Every row-B CB has its row-A twin of the same dtype (the kernels run the same ops on them) and pages >= the twin's use."""
    twin = {40: 0, 41: 11, 42: 15, 43: 16, 44: 17, 45: 3, 46: 4, 47: 29, 48: 19, 49: 18, 50: 30, 51: 31, 52: 26}
    row_a = {i: (d, p) for i, d, p in g.ROW_CBS}
    for index, dtype, pages in g.ROW_B_CBS:
        assert row_a[twin[index]][0] == dtype, index
        assert pages == row_a[twin[index]][1], index


def kernel_arg_names(text):
    return re.findall(r"const uint32_t (\w+) = get_arg_val<uint32_t>\(arg\+\+\);", text)


def kernel_accessors(text):
    return re.findall(r"constexpr auto (\w+)_args = TensorAccessorArgs<", text)


@pytest.mark.parametrize(
    "kernel,tensors,scalars",
    [("reader", g.READER_TENSOR_ARGS, g.READER_SCALAR_ARGS), ("writer", g.WRITER_TENSOR_ARGS, g.WRITER_SCALAR_ARGS)],
)
def test_argument_order(kernel, tensors, scalars):
    text = SOURCES[kernel]
    expected = [f"{t}_addr" for t in tensors] + list(scalars)
    names = kernel_arg_names(text)
    assert names[: len(expected)] == expected
    # then the (lane, head) pairs: the reader walks them with `arg++` in its item loop, the writer indexes them from `items_arg0` (W1)
    assert names[len(expected) :] == (["lane", "head"] if kernel == "reader" else [])
    assert kernel_accessors(text) == list(tensors)


def test_compute_runtime_args():
    text = SOURCES["compute"]
    assert re.findall(r"get_arg_val<uint32_t>\((\d)\)", text) == ["0", "1", "2"]


def test_defines_cover_the_kernels_requirements():
    needed = set()
    for text in SOURCES.values():
        needed |= set(re.findall(r"#error \"[^\"]*?-D(GDN_\w+)", text))
        needed |= set(re.findall(r"-D(GDN_\w+)", "".join(re.findall(r"#error \"[^\"]*\"", text))))
    assert {"GDN_STATE_CHUNK", "GDN_VALUE_HEADS", "GDN_QK_HEADS", "GDN_CONV_AHEAD"} <= needed
    provided = {"GDN_VALUE_HEADS", "GDN_QK_HEADS", "GDN_STATE_CHUNK", "GDN_CONV_AHEAD"}
    assert needed <= provided


def test_fp32_copy_cbs_are_fp32_cbs_of_the_kernel():
    ids = python_ids()
    assert all(ids[i] == g.FP32 for i in g.FP32_COPY_CBS)
    assert (
        g.CB_S1C in g.FP32_COPY_CBS and 48 in g.FP32_COPY_CBS and 49 in g.FP32_COPY_CBS
    )  # S1 copy view, decay2 / beta2


def test_l1_budget():
    """The audited layout fits one core standalone; the 40-layer model needs the footprint variant (WP1_DESIGN.md section 8)."""
    assert g.l1_bytes(3, "full") < 1_000_000
    assert (
        g.l1_bytes(3, "full") > g.MODEL_L1_BUDGET
    ), "update WP1_DESIGN.md section 8: the audited layout now fits the model"
    with pytest.raises(  # allow-pytest.raises: run with --noconftest, the fixture is in the root conftest
        RuntimeError, match="exceed the L1 budget"
    ):
        g.check_l1(3, footprint="full")


@pytest.mark.parametrize("items", [1, 2, 3])
def test_model_footprint_fits_with_headroom(items):
    assert g.check_l1(items, footprint="model") == g.l1_bytes(items, "model")
    assert g.MODEL_L1_BUDGET - g.l1_bytes(items, "model") >= 8 * 1024


@pytest.mark.parametrize("items", [1, 2, 3])
@pytest.mark.parametrize("footprint", ["full", "model"])
def test_plan_ids_and_alias_capacities(items, footprint):
    plain, allocs, depth_in, _ = g.cb_plan(items, footprint)
    ids = [i for i, _, _ in plain] + [i for group, _ in allocs for i in group] + [g.CB_SEL_R, g.CB_SEL_W]
    assert len(ids) == len(set(ids)), "a CB id is allocated twice"
    assert set(ids) <= set(python_ids())
    for group, tiles in allocs:  # every view's capacity is a whole number of its item units (a push may not wrap)
        assert tiles % (g.STATE_TILES - (g.SPLIT_TILES if g.CB_STATE in group else 0)) == 0 or group[0] in (
            g.CB_STATE_B,
            g.CB_SNEW_B,
            g.CB_SNEW2_B,
        )
    if footprint == "model":
        assert 52 not in ids and g.CB_SNEW2 in dict((grp[0], grp) for grp, _ in allocs)[g.CB_STATE]
        assert dict(((i, p) for i, _, p in plain))[11] == 8 and dict(((i, p) for i, _, p in plain))[41] == 8


def sel_uses(text):
    return re.findall(r"sel_words\[[^\]]+\][^;,)]*", text)


@pytest.mark.parametrize("kernel", ["reader", "writer"])
def test_c1_every_sel_word_is_masked_to_a_slot(kernel):
    """Audit C1: slot = sel_words[lane] & 1u at every site (an unmasked word addresses another head's state pages)."""
    uses = sel_uses(SOURCES[kernel])
    assert uses and all(u.rstrip().endswith("& 1u") for u in uses), uses


@pytest.mark.parametrize("kernel", ["reader", "writer"])
def test_c4_chunk_is_a_whole_number_of_tiles(kernel):
    assert "state_chunk % fp32_tile_bytes == 0" in SOURCES[kernel]
    assert "fp32_tile_bytes % state_chunk" not in SOURCES[kernel]


def test_footprint_defines_are_defaulted_in_the_kernels():
    for kernel in ("writer", "compute"):
        text = SOURCES[kernel]
        assert "#define GDN_S2_IN_S0 0" in text and "#define GDN_OUTG_SHARED 0" in text
    assert "#define GDN_DEPTH_IN 3" in SOURCES["writer"]
    assert "#define GDN_ZONES 0" in SOURCES["compute"]  # profiling zones compile away by default


def test_run2_names_every_kernel_tensor():
    """run2 keys its tensors by the kernels' argument names (a rename once raised KeyError at the first launch)."""
    block = re.search(r"buffers = dict\((.*?)\n    \)", Path(g.__file__).read_text(), re.S).group(1)
    keys = set(re.findall(r"(\w+)=", block))
    assert {*g.READER_TENSOR_ARGS, *g.WRITER_TENSOR_ARGS} <= keys


@pytest.mark.parametrize("kernel", ["reader", "writer"])
def test_w1_no_runtime_arg_is_read_through_the_moving_cursor(kernel):
    """Audit 2 W1: a lambda reading ``get_arg_val(arg + ...)`` sees `arg` AFTER the item loop's ``arg++`` (wrong RTAs at 3 items per core).
    The (lane, head) pairs are read by index from a fixed base."""
    text = SOURCES[kernel]
    assert not re.search(r"get_arg_val<uint32_t>\(\s*arg\s*\+(?!\+)", text)
    if kernel == "writer":
        assert "const uint32_t items_arg0 = arg;" in text
        assert text.index("items_arg0 = arg;") < text.index("auto prefetch_state")
        assert (
            text.count("get_arg_val<uint32_t>(arg++)") == 5
        )  # the 4 tensor addresses and `items`, nothing in the item loops


def test_unrun_paths_are_refused_without_the_opt_in(monkeypatch):
    """Audit 2: footprint=model and a multi-layer ring_commit never ran on a device: loud refusal unless QWEN4_GDN2_UNRUN_OK=1; run2 also
    needs l1_budget for the model footprint."""

    class Stacked:
        shape = (2, 1, 32, 2048)

    monkeypatch.setattr(g, "UNRUN_OK", False)
    with pytest.raises(RuntimeError, match="NEVER run"):  # allow-pytest.raises: run with --noconftest
        g.ring_commit([Stacked(), Stacked(), Stacked()], None, None, None)
    monkeypatch.setattr(g, "FOOTPRINT", "model")
    with pytest.raises(RuntimeError, match="NEVER run"):  # allow-pytest.raises: run with --noconftest
        g.run2(*[None] * 12)
    monkeypatch.setattr(g, "UNRUN_OK", True)
    with pytest.raises(ValueError, match="l1_budget"):  # allow-pytest.raises: run with --noconftest
        g.run2(*[None] * 12)


# ---- audit 3 host-side fixes (A3-1 .. A3-5, A3-8) ----------------------------------------------------------------------------------------------
class FT:
    def __init__(self, shape):
        self.shape = tuple(shape)


def ring_args(layers=2, rows=32, **bad):
    shapes = dict(
        r0=(layers, 1, rows, 2048),
        r1=(layers, 1, rows, 2048),
        r2=(layers, 1, rows, 2048),
        sa=(layers, 1, rows, 2048),
        sb=(layers, 1, rows, 2048),
    )
    shapes.update(bad)
    return [FT(shapes["r0"]), FT(shapes["r1"]), FT(shapes["r2"])], FT(shapes["sa"]), FT(shapes["sb"])


def test_a3_1_ring_page_base_and_shapes_are_checked(monkeypatch):
    monkeypatch.setattr(g, "UNRUN_OK", True)
    ring, sa, sb = ring_args()
    g.check_ring_pages(ring, sa, sb, 0, 32)
    g.check_ring_pages(ring, sa, sb, 64, 32)  # layer 1 of 2
    for base, msg in ((32, "multiple"), (-64, "multiple"), (128, "outside"), (192, "outside")):
        with pytest.raises(ValueError, match=msg):  # allow-pytest.raises: run with --noconftest
            g.check_ring_pages(ring, sa, sb, base, 32)
    ring, sa, sb = ring_args(sa=(1, 1, 32, 2048))  # a stage tensor of another depth
    with pytest.raises(ValueError, match="stage_a"):  # allow-pytest.raises: run with --noconftest
        g.check_ring_pages(ring, sa, sb, 0, 32)
    ring, sa, sb = ring_args(r2=(2, 1, 16, 2048))
    with pytest.raises(ValueError, match=r"ring\[2\]"):  # allow-pytest.raises: run with --noconftest
        g.check_ring_pages(ring, sa, sb, 0, 32)
    ring, sa, sb = ring_args(rows=16)  # the host rows must match the ring's tile rows
    with pytest.raises(ValueError, match="must be"):  # allow-pytest.raises: run with --noconftest
        g.check_ring_pages(ring, sa, sb, 0, 32)


def test_a3_1_stacked_ring_is_an_unrun_path(monkeypatch):
    monkeypatch.setattr(g, "UNRUN_OK", False)
    ring, sa, sb = ring_args()
    g.check_ring_pages(ring, sa, sb, 0, 32)  # layer 0 of one program: the audited shape of use
    with pytest.raises(RuntimeError, match="NEVER run"):  # allow-pytest.raises: run with --noconftest
        g.check_ring_pages(ring, sa, sb, 64, 32)


def test_a3_8_unrun_guard_reads_the_env_at_call_time(monkeypatch):
    monkeypatch.setattr(g, "UNRUN_OK", None)
    monkeypatch.delenv("QWEN4_GDN2_UNRUN_OK", raising=False)
    with pytest.raises(RuntimeError, match="NEVER run"):  # allow-pytest.raises: run with --noconftest
        g.require_unrun_ok("x")
    monkeypatch.setenv("QWEN4_GDN2_UNRUN_OK", "1")  # set AFTER import: honoured
    g.require_unrun_ok("x")


def test_a3_2_flag_words_are_checked_on_the_host(monkeypatch):
    import torch

    g.check_flag_words(torch.tensor([0, 1, 1, 0]))
    for bad in ([2, 0], [0, 7], [0xFFFFFFFF, 0]):
        with pytest.raises(ValueError, match="0 or 1"):  # allow-pytest.raises: run with --noconftest
            g.check_flag_words(torch.tensor(bad, dtype=torch.int64))
    g.check_flag_words(torch.tensor([2, 0]), allow_nonbinary=True)  # the smoke's normalisation probe
    with pytest.raises(ValueError, match="0 or 1"):  # allow-pytest.raises: run with --noconftest
        g.alloc_sel(None, values=torch.tensor([0, 2]))  # refused before any device call


def test_a3_2_commit_step_has_no_unvalidated_op_by_default(monkeypatch):
    calls = []
    for name in ("ne", "typecast", "to_layout", "transpose", "slice", "bitwise_xor", "where", "copy", "deallocate"):
        monkeypatch.setattr(g.ttnn, name, lambda *a, _n=name, **k: calls.append(_n) or FT((1, 1, 32, 1)))
    monkeypatch.setattr(g, "UNRUN_OK", False)
    monkeypatch.setattr(g, "ACCEPT_NORM", "off")
    sel, ring, acc = FT((1, 1, 1, 32)), [FT((1, 1, 32, 2048))] * 3, FT((1, 1, 1, 32))
    g.commit_step(sel, ring, FT((1, 1, 32, 2048)), FT((1, 1, 32, 2048)), acc, 32)
    assert "ne" not in calls and "where" in calls and "bitwise_xor" in calls
    with pytest.raises(RuntimeError, match="NEVER run"):  # allow-pytest.raises: run with --noconftest
        g.commit_step(sel, ring, FT((1, 1, 32, 2048)), FT((1, 1, 32, 2048)), acc, 32, normalise=True)
    monkeypatch.setattr(g, "UNRUN_OK", True)
    calls.clear()
    g.commit_step(sel, ring, FT((1, 1, 32, 2048)), FT((1, 1, 32, 2048)), acc, 32, normalise=True)
    assert calls[0] == "ne"


def test_a3_5_step2_budget_accounts_for_the_fifth_ring_tensor():
    extra = g.extra_ring_bytes_per_core(30, 110)
    assert extra == -(-30 * 64 * 2048 // 110) and 35_000 < extra < 36_000  # the design doc's +35 KB per core
    assert g.MODEL_L1_BUDGET_STEP2 == g.MODEL_L1_BUDGET - extra
    need = g.l1_bytes(3, footprint="model")
    g.check_l1(3, budget=g.MODEL_L1_BUDGET, footprint="model")  # a standalone run fits the 1-row kernel's bar
    with pytest.raises(RuntimeError, match="exceed the L1 budget"):  # allow-pytest.raises: run with --noconftest
        g.check_l1(
            3, budget=g.MODEL_L1_BUDGET_STEP2, footprint="model"
        )  # the model does not, by ~24 KB: loud, not a false pass
    assert 24_000 < need - g.MODEL_L1_BUDGET_STEP2 < 25_000


def test_a3_5_first_call_probe_names_the_clash():
    def clash():
        raise RuntimeError("static CB region clashes with L1 buffers")

    msg = "do not fit next to the resident"
    with pytest.raises(RuntimeError, match=msg):  # allow-pytest.raises: run with --noconftest
        g.first_call_probe(clash)
    assert g.first_call_probe(lambda: 7) == 7


def test_a3_5_plan_stage_b_in_dram_keeps_the_model_budget():
    """The A3-5 resolution: staged row B in DRAM = today's four L1 ring tensors, so the 1-row bar applies and the model footprint fits; both staged rows in DRAM add
    one tensor of headroom; both in L1 is the 24 KB overshoot."""
    foot = g.l1_bytes(3, footprint="model")
    assert g.model_l1_budget("b") == g.MODEL_L1_BUDGET and g.model_l1_budget("") == g.MODEL_L1_BUDGET_STEP2
    assert g.model_l1_budget("ab") == g.MODEL_L1_BUDGET + g.extra_ring_bytes_per_core()
    assert g.check_l1(3, budget=g.model_l1_budget("b"), footprint="model") == foot  # fits
    assert g.check_l1(3, budget=g.model_l1_budget("ab"), footprint="model") == foot
    with pytest.raises(RuntimeError, match="exceed the L1 budget"):  # allow-pytest.raises: run with --noconftest
        g.check_l1(3, budget=g.model_l1_budget(""), footprint="model")
