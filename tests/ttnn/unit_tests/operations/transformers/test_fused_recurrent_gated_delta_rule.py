# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Sanity tests of ttnn.transformer.fused_recurrent_gated_delta_rule:
- four accuracy cases against the registered golden, one multi-token versus chained single-token identity case, and two
  compatibility digests;
- the contract: every validation rule fails on its own message, an unknown keyword is a TypeError, the program config,
  the in-op norm against host-normalised inputs, bf16 inputs, the in-place final state with leading rows, the
  preallocated output (also in q's or k's buffer), and the program cache;
- the geometry: a head split into V-slices, and several units looped on a core, give the bits of whole heads on
  one core each.

The ttnn sanity job ("ttnn misc ops group" in tests/pipeline_reorg/ttnn_sanity_tests.yaml) runs this directory on every
SKU, the ttsim simulators included, which are roughly 100x slower than silicon; this file is sized for that. The digests
and the shape sweeps are hardware-only (the simulator's bits are not the silicon's). The full accuracy matrix, the
identity matrix, the determinism, trace and drift checks and every digest run on hardware in the L2 nightly:
tests/ttnn/nightly/unit_tests/operations/transformers/test_fused_recurrent_gated_delta_rule.py. The helpers the two
files share are in gdn_decode_test_utils.py."""

import zlib

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_pcc, is_blackhole
from tests.ttnn.unit_tests.operations.transformers.gdn_decode_test_utils import (
    K,
    OP,
    SHAPES,
    V,
    assert_accuracy,
    assert_compatibility_golden,
    assert_decode_matches_golden,
    assert_looped_equals_one_unit_per_core,
    assert_multi_token_equals_chained,
    assert_slices_equal_whole_head,
    case_id,
    golden_case_id,
    hw_only,
    make_inputs,
)
from ttnn.operations.transformer_golden import _fused_recurrent_gdn_unit_l1_bytes, l2_norm

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="fused_recurrent_gated_delta_rule is Blackhole-only")

# (shape, batch, tokens, with_state): single-token decode and a 3-draft verify at the 27B TP 4 head count, decode at
# TP 8, and the single-chip 9B head count from a zero state.
SANITY_CASES = [
    ("qwen27b_tp4", 1, 1, True),
    ("qwen27b_tp4", 1, 4, True),
    ("qwen27b_tp8", 1, 1, True),
    ("qwen9b_tp1", 1, 1, False),
]

# Decode and an 8-token verify at the 27B TP 4 head count, from a random state.
SANITY_GOLDEN_CASES = [
    ("qwen27b_tp4", 1, 1, True),
    ("qwen27b_tp4", 1, 8, True),
]


@pytest.mark.parametrize("shape, batch, tokens, with_state", [pytest.param(*c, id=case_id(*c)) for c in SANITY_CASES])
def test_decode_matches_golden(device, shape, batch, tokens, with_state):
    """o and the state after every token (T > 1) or the final state (T = 1) against the golden at the accuracy gates."""
    assert_decode_matches_golden(device, shape, batch, tokens, with_state)


def test_multi_token_equals_chained_single_token(device):
    """One call with 4 tokens and per-token states is bit-identical to 4 chained single-token calls at B 1 (the
    speculative decoder's verify path equals its decode path); the K-draft and batch matrix is in the nightly file."""
    assert_multi_token_equals_chained(device, B=1, K_draft=3)


@hw_only
@pytest.mark.parametrize(
    "shape, batch, tokens, with_state", [pytest.param(*c, id=golden_case_id(*c)) for c in SANITY_GOLDEN_CASES]
)
def test_compatibility_goldens(device, shape, batch, tokens, with_state):
    """The op's bits on fixed inputs against the digests stored in fused_recurrent_gdn_goldens.json: a change of the
    arithmetic anywhere in the call shows here even when it stays within the accuracy gates."""
    assert_compatibility_golden(device, shape, batch, tokens, with_state)


# ---- the contract ----------------------------------------------------------------------------------------------------

Config = ttnn.transformer.FusedRecurrentGdnProgramConfig
B, T, H, HV = 1, 2, 4, 12  # the valid call every rule case starts from: 27B TP 4 head counts, two tokens
_VALID = object()  # "the valid call's initial_state"


def _dev(device, t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, tile=None):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, tile=tile)


def _extra_padding(device, t):
    """t in TILE layout with its rows padded to 64 instead of 32."""
    shape = list(t.shape)
    host = ttnn.from_torch(t, dtype=ttnn.float32).pad(shape[:-2] + [64, shape[-1]], [0] * len(shape), 0.0)
    return host.to(ttnn.TILE_LAYOUT).to(device)


def _view(t):
    """A view of t's memory: a TILE reshape that keeps the last two dims gets its own buffer at t's address."""
    shape = list(t.shape)
    view = ttnn.reshape(ttnn.reshape(t, [shape[0] * shape[1], 1, shape[2], shape[3]]), shape)
    assert view.buffer_unique_id() == t.buffer_unique_id(), "not a view"
    return view


def _i32(device, values):
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )


def _inputs(seed=11, b=B, t=T, h=H, hv=HV, k=K, v=V, **kw):
    return make_inputs(b, t, h, hv, k, v, seed=seed, **kw)


def _op(device, x, *, repl=None, dev_repl=None, initial_state=_VALID, **kw):
    """The op on the valid call's tensors, with torch replacements (uploaded) or device-tensor replacements."""
    repl, dev_repl = repl or {}, dev_repl or {}
    args = []
    for name in ("q", "k", "v", "g", "beta"):
        args.append(dev_repl[name] if name in dev_repl else _dev(device, repl.get(name, x[name])))
    if initial_state is _VALID:
        initial_state = _dev(device, x["initial_state"])
    return OP(*args, initial_state=initial_state, **kw)


# ---- one case per rule of the contract: (id, kwargs builder, message fragment) ---------------------------------------
# The builder returns the keyword arguments of _op for a call that breaks exactly one rule; the message is what the
# TT_FATAL text must contain (a regular expression).
RULES = [
    (
        "q rank",
        lambda d, x: dict(repl={"q": x["q"].reshape(B, T, H * K), "k": x["k"].reshape(B, T, H * K)}),
        r"q must be \[B,T,H,K\]",
    ),
    ("k shape", lambda d, x: dict(repl={"k": x["k"][:, :, :2].contiguous()}), r"k must have q's shape"),
    ("v batch", lambda d, x: dict(repl={"v": x["v"].repeat(2, 1, 1, 1)}), r"v must be \[B,T,HV,V\]"),
    ("g rank", lambda d, x: dict(repl={"g": x["g"][:, :, 0].contiguous()}), r"g must be \[B,T,HV\]"),
    ("beta shape", lambda d, x: dict(repl={"beta": x["beta"][:, :1].contiguous()}), r"beta must be \[B,T,HV\]"),
    (
        "dtype",
        lambda d, x: dict(dev_repl={"q": _dev(d, torch.ones(B, T, H, K, dtype=torch.int32), dtype=ttnn.int32)}),
        r"q must be bfloat16 or float32",
    ),
    (
        "layout",
        lambda d, x: dict(dev_repl={"q": _dev(d, x["q"], layout=ttnn.ROW_MAJOR_LAYOUT)}),
        r"q must be TILE layout",
    ),
    (
        "transposed tiles",
        lambda d, x: dict(dev_repl={"q": _dev(d, x["q"], tile=ttnn.Tile((32, 32), transpose_tile=True))}),
        r"q must use 32x32 tiles that are not transposed",
    ),
    (
        "extra padding",
        lambda d, x: dict(dev_repl={"q": _extra_padding(d, x["q"])}),
        r"q must have the default tile padding",
    ),
    (
        "one dtype",
        lambda d, x: dict(dev_repl={"k": _dev(d, x["k"], dtype=ttnn.bfloat16)}),
        r"q, k and v must share one dtype",
    ),
    (
        "HV % H",
        lambda d, x: dict(repl={"q": _inputs(h=5)["q"], "k": _inputs(h=5)["k"]}),
        r"HV \(12\) must be a multiple of H \(5\)",
    ),
    (
        "K % 32",
        lambda d, x: dict(repl={"q": _inputs(k=100)["q"], "k": _inputs(k=100)["k"]}),
        r"K and V must be non-zero multiples of 32",
    ),
    ("T > 32", lambda d, x: dict(repl=_inputs(t=33)), r"T \(33\) exceeds the maximum of 32"),
    (
        "inplace without state",
        lambda d, x: dict(initial_state=None, inplace_final_state=True),
        r"requires initial_state",
    ),
    (
        "inplace vs per-token",
        lambda d, x: dict(inplace_final_state=True, output_per_token_state=True),
        r"inplace_final_state and output_per_token_state are exclusive",
    ),
    (
        "state shape",
        lambda d, x: dict(initial_state=_dev(d, x["initial_state"][..., :64].contiguous())),
        r"initial_state must be \[Bs, HV, K, V\]",
    ),
    (
        "state dtype",
        lambda d, x: dict(initial_state=_dev(d, x["initial_state"], dtype=ttnn.bfloat16)),
        r"initial_state must be \[Bs, HV, K, V\] fp32",
    ),
    (
        "state rows below B",
        lambda d, x: dict(
            repl={n: _inputs(b=2)[n] for n in ("q", "k", "v", "g", "beta")}, initial_state=_dev(d, x["initial_state"])
        ),
        r"Bs >= B",
    ),
    (
        "state tiles",
        lambda d, x: dict(initial_state=_dev(d, x["initial_state"], tile=ttnn.Tile((32, 16)))),
        r"initial_state must use 32x32 tiles",
    ),
    (
        "ring tiles",
        lambda d, x: dict(
            initial_state=_dev(d, torch.zeros(T * B * HV, K, V), tile=ttnn.Tile((32, 16))),
            initial_state_block_idx=_i32(d, list(range(B * HV))),
            output_per_token_state=True,
        ),
        r"initial_state must use 32x32 tiles",
    ),
    (
        "output shape",
        lambda d, x: dict(output_tensor=_dev(d, torch.zeros(B, T, HV, 64))),
        r"output_tensor must be \[B, T, HV, V\]",
    ),
    (
        "output dtype",
        lambda d, x: dict(output_tensor=_dev(d, torch.zeros(B, T, HV, V), dtype=ttnn.bfloat16)),
        r"output_tensor must be \[B, T, HV, V\] in the input dtype",
    ),
    (
        "output tiles",
        lambda d, x: dict(output_tensor=_dev(d, torch.zeros(B, T, HV, V), tile=ttnn.Tile((16, 32)))),
        r"output_tensor must use 32x32 tiles",
    ),
    (
        "ring needs per-token",
        lambda d, x: dict(initial_state_block_idx=_i32(d, list(range(B * HV)))),
        r"initial_state_block_idx requires output_per_token_state",
    ),
    ("num_slices", lambda d, x: dict(program_config=Config(num_slices=3)), r"num_slices must be 1, 2 or 4"),
    (
        "num_slices divides V / 32",
        lambda d, x: dict(
            repl={"v": _inputs(v=96)["v"]},
            initial_state=_dev(d, _inputs(v=96)["initial_state"]),
            program_config=Config(num_slices=2),
        ),
        r"num_slices \(2\) must divide V / 32 \(3\)",
    ),
    (
        "units_per_core",
        lambda d, x: dict(program_config=Config(units_per_core=0)),
        r"units_per_core must be at least 1",
    ),
    (
        "output_tensor in initial_state's buffer",  # T = HV = K: o has the state's shape
        lambda d, x: (lambda s: dict(repl=_inputs(t=32, hv=32, k=32, v=32), initial_state=s, output_tensor=s))(
            _dev(d, _inputs(t=32, hv=32, k=32, v=32)["initial_state"])
        ),
        r"output_tensor must not share initial_state's buffer",
    ),
    (
        "inplace_final_state into v",  # T = HV = K: v has the state's shape
        lambda d, x: (
            lambda s: dict(
                repl=_inputs(t=32, hv=32, k=32, v=32), dev_repl={"v": s}, initial_state=s, inplace_final_state=True
            )
        )(_dev(d, _inputs(t=32, hv=32, k=32, v=32)["v"])),
        r"with inplace_final_state, initial_state must not share v's buffer",
    ),
    (
        "output_tensor in a view of initial_state",
        lambda d, x: (lambda s: dict(repl=_inputs(t=32, hv=32, k=32, v=32), initial_state=s, output_tensor=_view(s)))(
            _dev(d, _inputs(t=32, hv=32, k=32, v=32)["initial_state"])
        ),
        r"output_tensor must not share initial_state's buffer",
    ),
    (
        "sharded memory_config",
        lambda d, x: dict(memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)),
        r"memory_config must be interleaved, not sharded",
    ),
    (
        "units_per_core needs more cores than the grid",
        lambda d, x: dict(
            repl=_inputs(b=16, t=1),
            initial_state=_dev(d, _inputs(b=16, t=1)["initial_state"]),
            program_config=Config(num_slices=1, units_per_core=1),
        ),
        r"units_per_core \(1\) puts 192 units on 192 cores, and the grid has \d+",
    ),
]


@pytest.mark.parametrize("case", RULES, ids=[c[0] for c in RULES])
def test_rejects(device, case, expect_error):
    """Each rule of the contract fails on its own message. Every call is valid but for the one rule it breaks, so the
    message proves the rule and not an earlier check."""
    _, build, message = case
    x = _inputs()
    with expect_error(RuntimeError, message):
        _op(device, x, **build(device, x))


def test_unknown_keyword_is_a_type_error(device, expect_error):
    """A keyword this signature does not have (the state pool's, here) is a TypeError, not a rejection message."""
    x = _inputs()
    with expect_error(TypeError, r"incompatible function arguments"):
        _op(device, x, state_indices=_i32(device, [0]))


def test_program_config_default_equals_none(device):
    """A program config with every field left to the op gives the same bits as no config, and prints."""
    x = _inputs(seed=12)
    o_none, s_none = _op(device, x, output_per_token_state=True)
    o_cfg, s_cfg = _op(device, x, output_per_token_state=True, program_config=Config())
    assert torch.equal(ttnn.to_torch(o_none), ttnn.to_torch(o_cfg))
    assert torch.equal(ttnn.to_torch(s_none), ttnn.to_torch(s_cfg))
    assert repr(Config(num_slices=4)) == "FusedRecurrentGdnProgramConfig(num_slices=4, units_per_core=None)"


@pytest.mark.parametrize(
    "mode, dtype, norm",
    [
        pytest.param("per_token", ttnn.float32, False, id="per_token-fp32"),
        pytest.param("inplace", ttnn.bfloat16, True, id="inplace-bf16-norm", marks=hw_only),
        pytest.param("ring", ttnn.bfloat16, True, id="ring-bf16-norm", marks=hw_only),
        pytest.param("zero", ttnn.float32, True, id="zero-fp32-norm", marks=hw_only),
    ],
)
def test_slices_equal_whole_head(device, mode, dtype, norm):
    """A head split into 2 and into 4 V-slices, one core each, gives the bits of the whole head on one core. The
    matrix over the shapes and the modes is in the nightly file."""
    assert_slices_equal_whole_head(device, "qwen27b_tp4", 1, 2, mode, dtype=dtype, norm=norm)


@pytest.mark.parametrize(
    "mode, dtype, norm, num_slices, units_per_core",
    [
        pytest.param("per_token", ttnn.float32, False, 1, (3,), id="per_token-fp32-nv1"),
        pytest.param("inplace", ttnn.bfloat16, True, 4, (2, 4), id="inplace-bf16-norm-nv4", marks=hw_only),
        pytest.param("ring", ttnn.float32, True, 2, (3, 12), id="ring-fp32-norm-nv2", marks=hw_only),
    ],
)
def test_units_looped_per_core(device, mode, dtype, norm, num_slices, units_per_core):
    """Several units looped on a core give the bits of one unit per core. The matrix over the modes, and the batches
    with more heads than cores, are in the nightly file."""
    assert_looped_equals_one_unit_per_core(
        device, "qwen27b_tp4", 1, 2, mode, dtype=dtype, norm=norm, num_slices=num_slices, units_per_core=units_per_core
    )


@pytest.mark.parametrize(
    "shape",
    ["qwen27b_tp4"] + [pytest.param(s, marks=hw_only) for s in SHAPES if s != "qwen27b_tp4"],
)
def test_qk_l2norm_in_kernel_matches_host_norm(device, shape):
    """The op on raw q, k with use_qk_l2norm_in_kernel, and the op on inputs normalised by the golden module's l2_norm
    (the same formula, eps inside the root), both match the golden at the accuracy gates. Between themselves they agree
    to the tf32 truncation of their FPU operands: the in-kernel form feeds the FPU the raw rows and folds 1/|k| and
    scale/|q| into the products, the host form feeds it the normalised rows, so the two truncations differ by up to
    2^-10 per element and the results by a few 1e-3 of their maximum, at a PCC above 0.99999."""
    sh = SHAPES[shape]
    x = make_inputs(
        1, 1, sh.num_key_heads, sh.num_value_heads, K, V, seed=zlib.crc32(shape.encode()), normalize_qk=False
    )
    o_in, s_in = _op(device, x, output_final_state=True, use_qk_l2norm_in_kernel=True)
    o_host, s_host = _op(device, x, output_final_state=True, repl={"q": l2_norm(x["q"]), "k": l2_norm(x["k"])})
    o_ref, s_ref = ttnn.get_golden_function(OP)(
        x["q"],
        x["k"],
        x["v"],
        x["g"],
        x["beta"],
        initial_state=x["initial_state"],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    for label, ref, got in (
        ("o, norm in kernel", o_ref, o_in),
        ("state, norm in kernel", s_ref, s_in),
        ("o, norm on host", o_ref, o_host),
        ("state, norm on host", s_ref, s_host),
    ):
        assert_accuracy(ref, ttnn.to_torch(got), label)
    for label, a, b in (("o", o_host, o_in), ("state", s_host, s_in)):
        ref, got = ttnn.to_torch(a).double(), ttnn.to_torch(b).double()
        passed, pcc = comp_pcc(ref, got, 0.99999)
        rel = (ref - got).abs().max().item() / ref.abs().max().item()
        assert passed and rel <= 5e-3, f"{label}: pcc {pcc}, max |delta| / max |ref| {rel:.2e}"


@pytest.mark.parametrize(
    "gate_dtype, norm_in_kernel, with_state",
    [
        pytest.param(ttnn.bfloat16, True, True, id="bf16_gates-norm-s0"),
        pytest.param(ttnn.bfloat16, False, False, id="bf16_gates-zero_state", marks=hw_only),
        pytest.param(ttnn.float32, True, False, id="norm-zero_state", marks=hw_only),
        pytest.param(ttnn.float32, False, True, id="s0", marks=hw_only),
    ],
)
def test_bf16_inputs_match_the_golden(device, gate_dtype, norm_in_kernel, with_state):
    """bf16 q, k, v: o comes back bf16, and o and the state after each token match the golden on the same rounded
    values. The four cases cover each pair of options: bf16 g and beta, the norm in the kernel, a zero state."""
    x = _inputs(seed=14, normalize_qk=not norm_in_kernel, with_state=with_state)
    names = ["q", "k", "v"] + (["g", "beta"] if gate_dtype == ttnn.bfloat16 else [])
    rounded = {n: x[n].to(torch.bfloat16).float() for n in names}
    dev = {n: _dev(device, rounded[n], dtype=ttnn.bfloat16) for n in names}
    s0 = _dev(device, x["initial_state"]) if with_state else None
    o, state = _op(
        device,
        x,
        dev_repl=dev,
        initial_state=s0,
        output_per_token_state=True,
        use_qk_l2norm_in_kernel=norm_in_kernel,
    )
    assert o.dtype == ttnn.bfloat16
    ref = {**x, **rounded}
    o_ref, s_ref = ttnn.get_golden_function(OP)(
        ref["q"],
        ref["k"],
        ref["v"],
        ref["g"],
        ref["beta"],
        initial_state=x["initial_state"],
        output_per_token_state=True,
        use_qk_l2norm_in_kernel=norm_in_kernel,
    )
    assert_accuracy(o_ref, ttnn.to_torch(o).float(), "o")
    state = ttnn.to_torch(state)
    for t in range(T):
        assert_accuracy(s_ref[:, t], state[:, t], f"state after token {t}")


def test_inplace_final_state_with_leading_rows(device):
    """A state of Bs = B + 2 rows: rows [0:B] come back as the final state of the plain run, the other rows are
    byte-identical to before, and the returned tensor is the caller's buffer."""
    x = _inputs(seed=15)
    torch.manual_seed(15)
    extra = 0.05 * torch.randn(2, HV, K, V, dtype=torch.float32)
    pool_t = torch.cat([x["initial_state"], extra], dim=0)
    _, plain = _op(device, x, output_final_state=True)
    pool = _dev(device, pool_t)
    _, back = _op(device, x, initial_state=pool, inplace_final_state=True)
    assert back.buffer_address() == pool.buffer_address(), "inplace_final_state returned a copy"
    got = ttnn.to_torch(pool)
    assert torch.equal(got[:B], ttnn.to_torch(plain)), "rows [0:B] differ from the final state of the plain run"
    assert torch.equal(got[B:], extra), "rows [B:Bs] were touched"


def test_output_tensor_is_written_in_place(device):
    """o lands in the caller's preallocated tensor, which is what the op returns."""
    x = _inputs(seed=16)
    o_plain, _ = _op(device, x)
    out = _dev(device, torch.zeros(B, T, HV, V))
    o, _ = _op(device, x, output_tensor=out)
    assert o.buffer_address() == out.buffer_address(), "output_tensor was not returned"
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(o_plain))


@pytest.mark.parametrize("shared", ["q", pytest.param("k", marks=hw_only)])
def test_output_tensor_in_q_or_k_buffer(device, shared, expect_error):
    """output_tensor may be q or k itself (H = HV, K = V). The op then runs whole heads, also after a call of the same
    shapes with its own output put the split program in the cache. o has the bits of that call. A split asked for in
    the program config is rejected."""
    x = _inputs(seed=17, h=2, hv=2)
    zeros = torch.zeros(B, T, 2, V)
    o_split, _ = _op(device, x, output_tensor=_dev(device, zeros))
    n = device.num_program_cache_entries()
    buf = _dev(device, x[shared])
    o, _ = _op(device, x, dev_repl={shared: buf}, output_tensor=buf)
    assert o.buffer_address() == buf.buffer_address(), "output_tensor was not returned"
    assert torch.equal(ttnn.to_torch(buf), ttnn.to_torch(o_split))
    assert device.num_program_cache_entries() == n + 1, "the call ran the split program"
    _op(device, x, output_tensor=_dev(device, zeros), program_config=Config(num_slices=1))
    assert device.num_program_cache_entries() == n + 1, "the call did not run the whole-head program"
    buf = _dev(device, x[shared])
    with expect_error(RuntimeError, r"output_tensor shares q's or k's buffer"):
        _op(device, x, dev_repl={shared: buf}, output_tensor=buf, program_config=Config(num_slices=4))
    with expect_error(RuntimeError, r"output_tensor shares q's or k's buffer"):
        _op(device, x, dev_repl={shared: buf}, output_tensor=_view(buf), program_config=Config(num_slices=4))


def test_pick_leaves_l1_for_the_outputs(device, expect_error):
    """With the outputs in L1, the default slice count is one whose buffers fit next to them. L1 is filled so that the
    buffers of two slices (the pick at B 4) fit before the outputs are allocated but not after; the op then takes four
    slices, with the bits of an explicit four-slice call."""
    b, t, hv, kt, vt = 4, 2, HV, K // 32, V // 32
    x = _inputs(seed=18, b=b, t=t)
    grid = device.compute_with_storage_grid_size()
    assert b * hv * 2 <= grid.x * grid.y < b * hv * 4, "the pick at this shape must be two slices"
    l1 = ttnn.L1_MEMORY_CONFIG
    banks = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks
    base = ttnn.device.get_allocator_base_address(device, ttnn.BufferType.L1)
    per_bank = lambda pages: -(-pages // banks) * 4096  # fp32 tiles
    outputs = per_bank(b * t * vt) + per_bank(b * t * hv * kt * vt)  # o (HV pads to one tile row) and the states
    blk = -(-(b * hv * 4) // 64) * 64
    worst2 = _fused_recurrent_gdn_unit_l1_bytes(kt, vt // 2, 1, True, True, blk)  # the pick's bound for two slices
    worst4 = _fused_recurrent_gdn_unit_l1_bytes(kt, vt // 4, 2, True, True, blk)
    # Fill L1 down to the two-slice bound plus half the outputs: two slices fit before them and not after.
    probe = _dev(device, torch.zeros(1, 1, 32, 32 * banks))
    probe_ttnn = ttnn.to_memory_config(probe, l1)
    filler_bytes = probe_ttnn.buffer_address() - base - worst2 - outputs // 2
    filler = ttnn.to_memory_config(_dev(device, torch.zeros(1, 1, 32, 32 * banks * (filler_bytes // 4096))), l1)
    room = filler.buffer_address() - base
    assert worst2 <= room < worst2 + outputs and worst4 <= room - outputs, (room, worst2, worst4, outputs)

    def run(**kw):
        o, s = _op(device, x, output_per_token_state=True, memory_config=l1, **kw)
        got = ttnn.to_torch(o), ttnn.to_torch(s)
        ttnn.deallocate(o)
        ttnn.deallocate(s)
        return got

    with expect_error(RuntimeError, r"one unit's buffers take"):
        run(program_config=Config(num_slices=2))
    o4, s4 = run(program_config=Config(num_slices=4))
    o, s = run()
    assert torch.equal(o, o4) and torch.equal(s, s4), "the default is not the four-slice call"
    ttnn.deallocate(filler)
    ttnn.deallocate(probe_ttnn)


@hw_only
def test_program_cache_grows_only_with_the_program(device):
    """Repeated calls and a default program config add no program-cache entries; a different batch width does."""
    x = _inputs(seed=13)
    _op(device, x, output_final_state=True)
    n = device.num_program_cache_entries()
    _op(device, x, output_final_state=True)
    assert device.num_program_cache_entries() == n, "a repeated call compiled a new program"
    _op(device, x, output_final_state=True, program_config=Config())
    assert device.num_program_cache_entries() == n, "a default program config compiled a new program"
    _op(device, _inputs(seed=13, b=2), output_final_state=True)
    assert device.num_program_cache_entries() > n, "a different B reused a program"
