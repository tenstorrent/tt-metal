# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device tests of ttnn.transformer.fused_recurrent_gated_delta_rule on hardware: the full accuracy matrix against its
registered golden (the served per-device head counts, HV 6, 8, 12, 24, 32 with their key-head counts; the batch widths
within the grid; the token counts of decode and of speculative verify with 3, 7 and 11 draft tokens; with and without an
initial state), the multi-token versus chained single-token identity matrix, run-to-run and trace-versus-eager
determinism, drift over 64 chained steps against an fp64 reference, and the compatibility digests of the op's bits on
fixed inputs. The layer-input tests run the newer options at every served shape: bf16 inputs, the norm in the kernel,
the in-place state, the preallocated output and ring mode.

Runs on hardware in the L2 nightly ("ttnn nightly transformers tests" in tests/pipeline_reorg/ops_unit_tests.yaml). The
sanity subset that gates every PR, on the simulators too, is
tests/ttnn/unit_tests/operations/transformers/test_fused_recurrent_gated_delta_rule.py; the helpers the two files share
are in tests/ttnn/unit_tests/operations/transformers/gdn_decode_test_utils.py."""

import zlib

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.unit_tests.operations.transformers.gdn_decode_test_utils import (
    BATCHES,
    K,
    MAX_TOKENS,
    OP,
    P150_CORES,
    PCC_MIN,
    SHAPES,
    STATE_MODES,
    V,
    accuracy_cases,
    assert_accuracy,
    assert_compatibility_golden,
    assert_batch_beyond_grid,
    assert_decode_matches_golden,
    assert_looped_equals_one_unit_per_core,
    assert_multi_token_equals_chained,
    assert_slices_equal_whole_head,
    case_id,
    golden_case_id,
    golden_cases,
    make_inputs,
    metrics,
    run_op,
    to_device,
)
from ttnn.operations.transformer_golden import recurrent_gated_delta_rule

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="fused_recurrent_gated_delta_rule is Blackhole-only")

# Input dtype and where q and k are normalised. fp32 with the norm on the host is the accuracy matrix above.
LAYER_OPTIONS = [
    pytest.param(ttnn.bfloat16, True, id="bf16-norm"),
    pytest.param(ttnn.bfloat16, False, id="bf16"),
    pytest.param(ttnn.float32, True, id="fp32-norm"),
]


def _widest_batch(sh):
    return max(b for b in BATCHES if b * sh.num_value_heads <= P150_CORES)


def layer_cases():
    """(shape, B, T, with_state) per served shape. B (1 or the widest that fits), T (1 or 12) and the zero state each
    appear together with each other."""
    for name, sh in SHAPES.items():
        if not sh.supported_today:
            continue
        wide = _widest_batch(sh)
        for B, T, with_state in ((1, 1, True), (wide, 12, True), (1, 12, False), (wide, 1, False)):
            yield name, B, T, with_state


def _layer_inputs(device, x, dtype):
    """q, k, v, g and beta on the device in dtype, and the values the golden must use (rounded to bf16 when dtype is
    bf16)."""
    names = ("q", "k", "v", "g", "beta")
    ref = {n: x[n].to(torch.bfloat16).float() if dtype == ttnn.bfloat16 else x[n] for n in names}
    args = [ttnn.from_torch(ref[n], dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device) for n in names]
    return args, ref


def _ring(states):
    """[B, T, HV, K, V] per-token states in the ring layout: block t * B * HV + b * HV + hv."""
    B, T, HV = states.shape[:3]
    return states.permute(1, 0, 2, 3, 4).reshape(T * B * HV, K, V)


@pytest.mark.parametrize("shape, B, T, with_state", [pytest.param(*c, id=case_id(*c)) for c in accuracy_cases()])
def test_decode_matches_golden(device, shape, B, T, with_state):
    """o and the state after every token (T > 1) or the final state (T = 1) against the golden at the accuracy gates."""
    assert_decode_matches_golden(device, shape, B, T, with_state)


@pytest.mark.parametrize("dtype, norm", LAYER_OPTIONS)
@pytest.mark.parametrize("shape, B, T, with_state", [pytest.param(*c, id=case_id(*c)) for c in layer_cases()])
def test_layer_inputs_match_golden(device, shape, B, T, with_state, dtype, norm):
    """The calling convention of the layer: bf16 inputs or the norm in the kernel. o and the state after every token
    (T > 1) or the final state (T = 1) match the golden on the same rounded inputs."""
    sh = SHAPES[shape]
    seed = zlib.crc32(f"layer-{shape}-{B}-{T}".encode())
    x = make_inputs(
        B, T, sh.num_key_heads, sh.num_value_heads, K, V, seed=seed, normalize_qk=not norm, with_state=with_state
    )
    args, ref = _layer_inputs(device, x, dtype)
    s0 = to_device(device, x["initial_state"]) if with_state else None
    per_token = T > 1
    o, state = OP(
        *args,
        initial_state=s0,
        output_final_state=not per_token,
        output_per_token_state=per_token,
        use_qk_l2norm_in_kernel=norm,
    )
    assert o.dtype == dtype
    o_ref, state_ref = ttnn.get_golden_function(OP)(
        ref["q"],
        ref["k"],
        ref["v"],
        ref["g"],
        ref["beta"],
        initial_state=x["initial_state"],
        output_final_state=not per_token,
        output_per_token_state=per_token,
        use_qk_l2norm_in_kernel=norm,
    )
    assert_accuracy(o_ref, ttnn.to_torch(o).float(), "o")
    state = ttnn.to_torch(state)
    if per_token:
        for t in range(T):
            assert_accuracy(state_ref[:, t], state[:, t], f"state after token {t}")
    else:
        assert_accuracy(state_ref, state, "final state")


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("shape", [name for name, sh in SHAPES.items() if sh.supported_today])
def test_inplace_state_and_output_tensor_equal_plain_call(device, shape, dtype):
    """inplace_final_state on a state with two extra rows, and o written into a preallocated output_tensor, give the
    bits of the plain call. Rows [B:] of the state are untouched, and the caller's buffers come back."""
    sh = SHAPES[shape]
    B, T, HV = _widest_batch(sh), 4, sh.num_value_heads
    x = make_inputs(B, T, sh.num_key_heads, HV, K, V, seed=zlib.crc32(f"inplace-{shape}".encode()), normalize_qk=False)
    args, _ = _layer_inputs(device, x, dtype)
    o_plain, state_plain = OP(
        *args,
        initial_state=to_device(device, x["initial_state"]),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    extra = 0.05 * torch.randn(2, HV, K, V, generator=torch.Generator().manual_seed(1))
    pool = to_device(device, torch.cat([x["initial_state"], extra]))
    out = ttnn.from_torch(torch.zeros(B, T, HV, V), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    o, state = OP(*args, initial_state=pool, inplace_final_state=True, output_tensor=out, use_qk_l2norm_in_kernel=True)
    assert o.buffer_address() == out.buffer_address(), "output_tensor was not returned"
    assert state.buffer_address() == pool.buffer_address(), "inplace_final_state returned a copy"
    pool_back = ttnn.to_torch(pool)
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(o_plain)), "o differs from the plain call"
    assert torch.equal(pool_back[:B], ttnn.to_torch(state_plain)), "rows [0:B] differ from the plain final state"
    assert torch.equal(pool_back[B:], extra), "rows [B:] were touched"


@pytest.mark.parametrize(
    "dtype, norm", [pytest.param(ttnn.float32, False, id="fp32"), pytest.param(ttnn.bfloat16, True, id="bf16-norm")]
)
@pytest.mark.parametrize(
    "shape, B, T", [("qwen27b_tp4", 1, 12), ("qwen27b_tp4", 2, 12), ("qwen35b_a3b_tp4", 8, 4), ("qwen9b_tp1", 2, 4)]
)
def test_ring_mode_matches_golden(device, shape, B, T, dtype, norm):
    """Two calls on one ring. The first starts head h from block h. The second starts each user from the state after a
    different token of the first call, and reuses the first call's program. o and the ring each call leaves match the
    golden."""
    sh = SHAPES[shape]
    HV = sh.num_value_heads
    BH = B * HV
    seed = zlib.crc32(f"ring-{shape}-{B}-{T}".encode())
    golden = ttnn.get_golden_function(OP)
    ring = torch.zeros(T * BH, K, V)
    x_a = make_inputs(B, T, sh.num_key_heads, HV, K, V, seed=seed, normalize_qk=not norm)
    ring[:BH] = x_a["initial_state"].reshape(BH, K, V)
    ring_dev = to_device(device, ring)

    def call_and_check(x, idx, s0, label):
        args, ref = _layer_inputs(device, x, dtype)
        idx_dev = ttnn.from_torch(
            torch.tensor(idx, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        )
        o, state = OP(
            *args,
            initial_state=ring_dev,
            initial_state_block_idx=idx_dev,
            output_per_token_state=True,
            use_qk_l2norm_in_kernel=norm,
        )
        assert state.buffer_address() == ring_dev.buffer_address(), f"{label}: ring mode returned a copy"
        o_ref, states_ref = golden(
            ref["q"],
            ref["k"],
            ref["v"],
            ref["g"],
            ref["beta"],
            initial_state=s0,
            output_per_token_state=True,
            use_qk_l2norm_in_kernel=norm,
        )
        assert_accuracy(o_ref, ttnn.to_torch(o).float(), f"{label}: o")
        ring_back, ring_ref = ttnn.to_torch(ring_dev), _ring(states_ref)
        for t in range(T):
            blocks = slice(t * BH, (t + 1) * BH)
            assert_accuracy(ring_ref[blocks], ring_back[blocks], f"{label}: ring after token {t}")
        return ring_back

    ring_a = call_and_check(x_a, list(range(BH)), x_a["initial_state"], "first call")
    entries = device.num_program_cache_entries()
    # User b starts from the state after token mi[b]: head h = b * HV + hv reads block mi[b] * BH + h.
    mi = ([T - 1, 0] + [(3 * b + 1) % T for b in range(B - 2)])[:B]
    idx = [mi[h // HV] * BH + h for h in range(BH)]
    x_b = make_inputs(B, T, sh.num_key_heads, HV, K, V, seed=seed + 1, normalize_qk=not norm)
    call_and_check(x_b, idx, ring_a[idx].reshape(B, HV, K, V), "second call")
    assert device.num_program_cache_entries() == entries, "the second call compiled a new program"


def slice_cases():
    """(shape, B, T, mode): every served shape at B 1 in every state mode, and the 27B TP 4 head count at B 2, where
    four slices per head fill 96 cores. T is 1 for the modes that leave one state and 3 for the per-token ones."""
    for name, sh in SHAPES.items():
        if not sh.supported_today:
            continue
        for mode in STATE_MODES:
            yield name, 1, (3 if mode in ("per_token", "ring") else 1), mode
    for mode in STATE_MODES:
        yield "qwen27b_tp4", 2, 4, mode


@pytest.mark.parametrize(
    "dtype, norm", [pytest.param(ttnn.float32, False, id="fp32"), pytest.param(ttnn.bfloat16, True, id="bf16-norm")]
)
@pytest.mark.parametrize(
    "shape, B, T, mode", [pytest.param(*c, id=f"{c[0]}-B{c[1]}-T{c[2]}-{c[3]}") for c in slice_cases()]
)
def test_slices_equal_whole_head(device, shape, B, T, mode, dtype, norm):
    """A head split into 2 and into 4 V-slices, one core per slice, gives the bits of the whole head on one core: o and
    the state the mode leaves (the final state, from a given state and from zeros; the per-token states; the caller's
    state in place, with its extra row; the ring)."""
    assert_slices_equal_whole_head(device, shape, B, T, mode, dtype=dtype, norm=norm)


@pytest.mark.parametrize(
    "dtype, norm", [pytest.param(ttnn.float32, False, id="fp32"), pytest.param(ttnn.bfloat16, True, id="bf16-norm")]
)
@pytest.mark.parametrize("num_slices", [1, 4])
@pytest.mark.parametrize("mode", STATE_MODES)
def test_units_looped_per_core(device, mode, num_slices, dtype, norm):
    """2, 3, 4 and 12 units looped on a core give the bits of one unit per core, at the 27B TP 4 head count with whole
    heads and with four slices per head, in every state mode."""
    T = 3 if mode in ("per_token", "ring") else 1
    assert_looped_equals_one_unit_per_core(
        device, "qwen27b_tp4", 1, T, mode, dtype=dtype, norm=norm, num_slices=num_slices
    )


def beyond_grid_cases():
    """(B, T, mode, dtype, norm): batches of 16 and 32 at HV 12 (192 and 384 heads), decode in the modes that leave
    one state and a 3-draft verify in the per-token ones, in fp32; and one case of each kind with bf16 inputs and the
    norm in the kernel."""
    for B in (16, 32):
        for T, modes in ((1, ("final", "zero", "inplace")), (4, ("per_token", "ring"))):
            for mode in modes:
                yield B, T, mode, ttnn.float32, False
    yield 32, 1, "final", ttnn.bfloat16, True
    yield 16, 4, "per_token", ttnn.bfloat16, True


@pytest.mark.parametrize(
    "B, T, mode, dtype, norm",
    [pytest.param(*c, id=f"B{c[0]}-T{c[1]}-{c[2]}-{'bf16-norm' if c[4] else 'fp32'}") for c in beyond_grid_cases()],
)
def test_batch_beyond_grid(device, B, T, mode, dtype, norm):
    """A batch with more heads than the grid has cores runs in one call, units looped per core: o and the state in
    bits against the same batch rows run 8 at a time with one unit per core, and o against the golden."""
    assert_batch_beyond_grid(device, B, T, mode, dtype=dtype, norm=norm)


def test_default_pick_fits_l1(device):
    """K 512, HV 24: the estimates of whole heads, two and four slices tie (the state traffic is the bound), and a whole
    head's buffers do not fit L1. The op's pick skips whole heads, and the call matches the golden."""
    B, T, H, HV, key_dim, value_dim = 1, 1, 24, 24, 512, 128
    geometry = dict(
        batch_size=B,
        num_value_heads=HV,
        value_dim=value_dim,
        key_dim=key_dim,
        grid_size=device.compute_with_storage_grid_size(),
    )
    helper = ttnn.transformer.fused_recurrent_gated_delta_rule_geometry
    assert helper(**geometry).num_slices == 1  # without L1, the tie goes to whole heads
    assert helper(**geometry, l1_size=ttnn.get_max_worker_l1_unreserved_size()).num_slices > 1
    x = make_inputs(B, T, H, HV, key_dim, value_dim, seed=zlib.crc32(b"k512-hv24"), with_state=True)
    o, state = run_op(device, x, output_final_state=True)
    o_ref, state_ref = ttnn.get_golden_function(OP)(
        x["q"], x["k"], x["v"], x["g"], x["beta"], initial_state=x["initial_state"], output_final_state=True
    )
    assert_accuracy(o_ref, o, "o")
    assert_accuracy(state_ref, state, "final state")


@pytest.mark.parametrize("B", [1, 8])
@pytest.mark.parametrize("K_draft", [3, 7, 11, MAX_TOKENS - 1])
def test_multi_token_equals_chained_single_token(device, K_draft, B):
    """One call with T = K + 1 tokens and per-token states is bit-identical to K + 1 chained single-token calls, each
    fed the previous call's state: the speculative decoder's verify path equals its decode path. The last K gives the
    most tokens one call takes."""
    assert_multi_token_equals_chained(device, B=B, K_draft=K_draft)


@pytest.mark.parametrize("with_state", [True, False], ids=["s0", "zero"])
def test_most_tokens_in_one_call_match_golden(device, with_state):
    """MAX_TOKENS tokens in one call: o and the state after every token against the golden."""
    assert_decode_matches_golden(device, "qwen27b_tp4", 1, MAX_TOKENS, with_state)


@pytest.mark.parametrize("shape, B, T", [("qwen27b_tp4", 8, 4), ("qwen9b_tp1", 2, 1)])
def test_repeat_runs_are_identical(device, shape, B, T):
    """Five launches of the same inputs (uploaded afresh each time) give the same bits."""
    sh = SHAPES[shape]
    x = make_inputs(B, T, sh.num_key_heads, sh.num_value_heads, K, V, seed=zlib.crc32(f"repeat-{shape}".encode()))
    per_token = T > 1
    o_first, state_first = run_op(device, x, output_final_state=not per_token, output_per_token_state=per_token)
    for launch in range(2, 6):
        o, state = run_op(device, x, output_final_state=not per_token, output_per_token_state=per_token)
        assert torch.equal(o, o_first) and torch.equal(state, state_first), f"launch {launch} differs from launch 1"


@pytest.mark.parametrize("device_params", [{"trace_region_size": 2000000}], indirect=True)
@pytest.mark.parametrize("bf16_norm", [False, True], ids=["fp32", "bf16-norm"])
@pytest.mark.parametrize("B, T", [(1, 4), (8, 1)])
def test_trace_equals_eager(device, B, T, bf16_norm):
    """The call captured into a trace and replayed three times gives the eager result bit for bit. The inputs are
    persistent device tensors written before the capture; the outputs are read through the captured handles after
    each replay."""
    sh = SHAPES["qwen27b_tp4"]
    x = make_inputs(
        B,
        T,
        sh.num_key_heads,
        sh.num_value_heads,
        K,
        V,
        seed=zlib.crc32(f"trace-{B}-{T}".encode()),
        normalize_qk=not bf16_norm,
    )
    per_token = T > 1
    dtype = ttnn.bfloat16 if bf16_norm else ttnn.float32
    args, _ = _layer_inputs(device, x, dtype)
    inputs = dict(zip(("q", "k", "v", "g", "beta"), args))
    inputs["initial_state"] = to_device(device, x["initial_state"])

    def call():
        return OP(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            inputs["g"],
            inputs["beta"],
            initial_state=inputs["initial_state"],
            output_final_state=not per_token,
            output_per_token_state=per_token,
            use_qk_l2norm_in_kernel=bf16_norm,
        )

    o_eager, state_eager = call()
    o_eager, state_eager = ttnn.to_torch(o_eager), ttnn.to_torch(state_eager)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    o_traced, state_traced = call()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        for replay in range(1, 4):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            o, state = ttnn.to_torch(o_traced), ttnn.to_torch(state_traced)
            assert torch.equal(o, o_eager) and torch.equal(state, state_eager), f"replay {replay} differs from eager"
    finally:
        ttnn.release_trace(device, trace_id)


@pytest.mark.parametrize("shape", ["qwen27b_tp4", "qwen9b_tp1"])
def test_fp64_drift(device, shape):
    """64 chained single-token steps from a random state, the state kept on the device between steps, against the
    recurrence computed in fp64: the PCC of o and of the state at every step, and the error curve in the log."""
    sh = SHAPES[shape]
    steps = 64
    x = make_inputs(1, steps, sh.num_key_heads, sh.num_value_heads, K, V, seed=zlib.crc32(f"drift-{shape}".encode()))
    state_dev = to_device(device, x["initial_state"])
    state_ref = x["initial_state"].to(torch.float64)
    curve = []
    for t in range(steps):
        sl = slice(t, t + 1)
        o_dev, state_dev = OP(
            to_device(device, x["q"][:, sl]),
            to_device(device, x["k"][:, sl]),
            to_device(device, x["v"][:, sl]),
            to_device(device, x["g"][:, sl]),
            to_device(device, x["beta"][:, sl]),
            initial_state=state_dev,
            output_final_state=True,
        )
        o_ref, state_ref = recurrent_gated_delta_rule(
            x["q"][:, sl],
            x["k"][:, sl],
            x["v"][:, sl],
            x["beta"][:, sl],
            x["g"][:, sl],
            initial_state=state_ref,
            output_final_state=True,
            dtype=torch.float64,
        )
        m_o, m_state = metrics(o_ref, ttnn.to_torch(o_dev)), metrics(state_ref, ttnn.to_torch(state_dev))
        curve.append((m_o["pcc"], m_state["pcc"], m_state["max_abs_rel"]))
        assert m_o["pcc"] >= PCC_MIN and m_state["pcc"] >= PCC_MIN, f"step {t}: o {m_o}, state {m_state}"
    logger.info(
        f"{shape}: after 64 steps o pcc {curve[-1][0]:.7f}, state pcc {curve[-1][1]:.7f}; state max|d|/max|ref| at "
        f"steps 1/8/16/32/64: " + " ".join(f"{curve[i][2]:.1e}" for i in (0, 7, 15, 31, 63))
    )


@pytest.mark.parametrize("shape, B, T, with_state", [pytest.param(*c, id=golden_case_id(*c)) for c in golden_cases()])
def test_compatibility_goldens(device, shape, B, T, with_state):
    """The op's bits on fixed inputs against the digests stored next to gdn_decode_test_utils.py
    (fused_recurrent_gdn_goldens.json): a change of the arithmetic anywhere in the call shows here even when it stays
    within the accuracy gates. GDN_GOLDENS_UPDATE=1 rewrites the case's entry, so the diff of the JSON in the PR that
    changes the bits is the review artefact."""
    assert_compatibility_golden(device, shape, B, T, with_state)
