# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of ttnn.transformer.fused_recurrent_gated_delta_rule aimed at the parts of its design that are hardest to get
right, beyond the served shapes (K = V = 128) the other files of the op cover:

- the unit loop of the three kernels (a core runs several units, the reader one unit ahead): every state mode at even
  and odd token counts, uneven splits (cores with q and q + 1 units), all units on one core;
- the state CBs under two ids and the S CB that holds one or two states: geometries that make the views' read pointers
  alternate, the in-kernel norm included (the utd view of the double-buffered qk16);
- the reader's tile gathers: K != V, one tile, tile counts that are not powers of two, more than 13 V tile columns
  (the NoC transaction ids of the state columns repeat), HV > 32 and H > 32 (several tile rows of heads), token rows
  past 15 (the second half of a g / beta tile), bf16 and fp32 in every combination of q/k/v, g and beta;
- the writer: the bf16 rounding of o against the fp32 output, the state layouts, an output that shares an input's
  buffer while units are looped;
- isolation: a NaN in one head does not reach another head that the same core runs after it;
- the host's pick of the slices: a call runs without a program config whenever it runs with some slice count given
  (a unit sized against more L1 than the device has for CBs is picked, and fails when the CBs are placed);
- one cached program on other buffers and other data, twenty runs of one looped program, tensors in L1.

Every measured call is preceded by a call of the same program on NaN inputs, which leaves NaN in every circular buffer
and (at the same addresses) in the outputs, so a tile read before it has landed, a padding that is not zeroed again or
a row the writer skips shows as a non-finite result instead of the previous call's correct bits.

The bits of a case under each geometry are compared with the one-unit-per-core run of whole heads, and o and the state
against the golden at the op's accuracy gates. GDN_DIGESTS_OUT=<file> appends each call's digests as JSON lines, and
GDN_DIGESTS_REF=<file> compares against such a file: the bits under Watcher with LLK asserts are the bits without."""

import hashlib
import json
import os
import zlib
from dataclasses import dataclass

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.unit_tests.operations.transformers.gdn_decode_test_utils import (
    MAX_ABS_REL,
    PCC_MIN,
    make_inputs,
    pcc,
)

# One device for the module: the cases share the program cache, as the calls of a model do.
pytestmark = [
    pytest.mark.skipif(not is_blackhole(), reason="fused_recurrent_gated_delta_rule is Blackhole-only"),
    pytest.mark.use_module_device,
]

OP = ttnn.transformer.fused_recurrent_gated_delta_rule
Config = ttnn.transformer.FusedRecurrentGdnProgramConfig
F32, BF16 = ttnn.float32, ttnn.bfloat16
NAMES = ("q", "k", "v", "g", "beta")
PER_TOKEN_MODES = ("per_token", "ring")


@dataclass(frozen=True)
class Case:
    name: str
    B: int
    T: int
    H: int
    HV: int
    K: int
    V: int
    mode: str = "final"  # none, final, zero, per_token, inplace, ring
    in_dtype: object = F32  # q, k, v (and o)
    g_dtype: object = F32
    b_dtype: object = F32
    norm: bool = False

    @property
    def heads(self):
        return self.B * self.HV

    def dtype_of(self, name):
        return {"g": self.g_dtype, "beta": self.b_dtype}.get(name, self.in_dtype)


def _dt(d):
    return "bf16" if d == BF16 else "fp32"


def _rounded(t, dtype):
    """The values the device holds after an upload in dtype."""
    return t.to(torch.bfloat16).float() if dtype == BF16 else t


def _upload(device, t, dtype, mem=None):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)


def _digest(t):
    if t is None:
        return "none"
    return hashlib.sha256(t.detach().to(torch.float32).contiguous().numpy().tobytes()).hexdigest()


# ---- digests across runs (plain run against the run under Watcher) ---------------------------------------------------
_DIGESTS_OUT = os.environ.get("GDN_DIGESTS_OUT")
_DIGESTS_REF = None
if os.environ.get("GDN_DIGESTS_REF"):
    _DIGESTS_REF = {}
    with open(os.environ["GDN_DIGESTS_REF"]) as f:
        for line in f:
            rec = json.loads(line)
            _DIGESTS_REF[rec["key"]] = (rec["o"], rec["state"])


def record_digests(key, o, state):
    got = (_digest(o), _digest(state))
    if _DIGESTS_OUT:
        with open(_DIGESTS_OUT, "a") as f:
            f.write(json.dumps({"key": key, "o": got[0], "state": got[1]}) + "\n")
    if _DIGESTS_REF is not None and key in _DIGESTS_REF:
        assert got == _DIGESTS_REF[key], f"{key}: the bits differ from the reference run's"


# ---- one call ------------------------------------------------------------------------------------------------------
def make_case_inputs(case, seed_tag=""):
    seed = zlib.crc32(f"risk-{case.name}-{seed_tag}".encode())
    x = make_inputs(case.B, case.T, case.H, case.HV, case.K, case.V, seed=seed, normalize_qk=not case.norm)
    gen = torch.Generator().manual_seed(seed ^ 0x5EED)
    # The pool's row beyond the batch (in place) and a ring whose every block holds a state (ring mode).
    x["extra"] = 0.05 * torch.randn(1, case.HV, case.K, case.V, generator=gen)
    x["ring"] = 0.05 * torch.randn(case.T, case.B, case.HV, case.K, case.V, generator=gen)
    return x


def poison_of(x):
    """The same call's inputs, all NaN."""
    return {name: (torch.full_like(t, float("nan")) if t is not None else None) for name, t in x.items()}


def run_call(device, x, case, cfg, *, rows=None, alias=None, in_mem=None, out_mem=None):
    """One call of the op on batch rows [b0, b1) of x in the case's mode and dtypes. Returns (o, state) as torch
    tensors, batch-major: state is None ("none"), the final state [n, HV, K, V] ("final", "zero"), the per-token states
    [n, T, HV, K, V] ("per_token", and "ring": the ring the call leaves, reordered), or the caller's pool
    [n + 1, HV, K, V] with its extra row last ("inplace"). alias names the input whose buffer o is written into."""
    B_all, T, HV = x["v"].shape[:3]
    K, V = x["q"].shape[-1], x["v"].shape[-1]
    b0, b1 = rows if rows is not None else (0, B_all)
    n = b1 - b0
    BH = n * HV
    args = [_upload(device, x[name][b0:b1], case.dtype_of(name), in_mem) for name in NAMES]
    kwargs = dict(use_qk_l2norm_in_kernel=case.norm, program_config=cfg)
    if out_mem is not None:
        kwargs["memory_config"] = out_mem
    if alias is not None:
        kwargs["output_tensor"] = args[NAMES.index(alias)]
    s0 = x["initial_state"][b0:b1]
    state_dev = lambda t: _upload(device, t, F32, in_mem)
    mode = case.mode
    if mode == "none":
        o, state = OP(*args, initial_state=state_dev(s0), **kwargs)
        assert state is None, "a state came back although none was asked for"
    elif mode == "final":
        o, state = OP(*args, initial_state=state_dev(s0), output_final_state=True, **kwargs)
        state = ttnn.to_torch(state)
    elif mode == "zero":
        o, state = OP(*args, output_final_state=True, **kwargs)
        state = ttnn.to_torch(state)
    elif mode == "per_token":
        o, state = OP(*args, initial_state=state_dev(s0), output_per_token_state=True, **kwargs)
        state = ttnn.to_torch(state)
    elif mode == "inplace":
        pool = state_dev(torch.cat([s0, x["extra"]]))
        o, state = OP(*args, initial_state=pool, inplace_final_state=True, **kwargs)
        assert state.buffer_address() == pool.buffer_address(), "inplace_final_state returned a copy"
        state = ttnn.to_torch(pool)
    elif mode == "ring":
        # Head h of the whole batch starts from the block of token row h % T; the ring of the rows run here is their
        # part of the whole batch's ring: block t * BH + h.
        ring = state_dev(x["ring"][:, b0:b1].reshape(T * BH, K, V))
        idx = torch.tensor([((b0 * HV + h) % T) * BH + h for h in range(BH)], dtype=torch.int32)
        idx_dev = ttnn.from_torch(idx, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        o, state = OP(*args, initial_state=ring, initial_state_block_idx=idx_dev, output_per_token_state=True, **kwargs)
        assert state.buffer_address() == ring.buffer_address(), "ring mode returned a copy"
        state = ttnn.to_torch(ring).reshape(T, n, HV, K, V).transpose(0, 1).contiguous()
    else:
        raise ValueError(mode)
    if alias is not None:
        assert o.buffer_address() == args[NAMES.index(alias)].buffer_address(), "output_tensor returned a copy"
    return ttnn.to_torch(o).float(), state


def measured_call(device, x, case, cfg, **kw):
    """The call on NaN inputs first (the same program, so the same cores, CB slots and, usually, buffer addresses),
    then the call itself."""
    run_call(device, poison_of(x), case, cfg, **kw)
    o, state = run_call(device, x, case, cfg, **kw)
    assert torch.isfinite(o).all(), "o has non-finite values after a NaN call of the same program"
    assert state is None or torch.isfinite(state).all(), "the state has non-finite values after a NaN call"
    return o, state


def _l1_line(e):
    lines = [line for line in str(e).splitlines() if "L1" in line]
    return lines[0][:300] if lines else None


def try_call(device, x, case, cfg, **kw):
    """The measured call, or None when the device has no L1 for the geometry's buffers (the op's message or the
    framework's, when the program's CBs are placed)."""
    try:
        return measured_call(device, x, case, cfg, **kw)
    except RuntimeError as e:
        if _l1_line(e) is None:
            raise
        logger.info(f"{case.name} {cfg}: {_l1_line(e)}")
        return None


def grid_cores(device):
    g = device.compute_with_storage_grid_size()
    return g.x * g.y


def baseline_call(device, x, case):
    """Whole heads, one unit per core. A batch with more heads than cores runs as many rows at a time as fit. None when
    a whole head's buffers do not fit L1."""
    one = Config(num_slices=1, units_per_core=1)
    cores = grid_cores(device)
    if case.heads <= cores:
        return try_call(device, x, case, one)
    chunk = cores // case.HV
    assert chunk >= 1, "one batch row does not fit the grid one head per core"
    parts = [try_call(device, x, case, one, rows=(b0, min(b0 + chunk, case.B))) for b0 in range(0, case.B, chunk)]
    if any(p is None for p in parts):
        return None
    o = torch.cat([p[0] for p in parts])
    if case.mode == "none":
        return o, None
    if case.mode == "inplace":  # each part's pool ends with the extra row
        return o, torch.cat([p[1][:-1] for p in parts] + [parts[-1][1][-1:]])
    return o, torch.cat([p[1] for p in parts])


def golden_of(x, case):
    ref = {name: _rounded(x[name], case.dtype_of(name)) for name in NAMES}
    B, T, HV = case.B, case.T, case.HV
    if case.mode == "ring":
        init = torch.stack([x["ring"][h % T, h // HV, h % HV] for h in range(B * HV)]).reshape(B, HV, case.K, case.V)
    elif case.mode == "zero":
        init = None
    else:
        init = x["initial_state"]
    per_token = case.mode in PER_TOKEN_MODES
    o_ref, st_ref = ttnn.get_golden_function(OP)(
        ref["q"],
        ref["k"],
        ref["v"],
        ref["g"],
        ref["beta"],
        initial_state=init,
        output_final_state=not per_token,
        output_per_token_state=per_token,
        use_qk_l2norm_in_kernel=case.norm,
    )
    if case.mode == "none":
        st_ref = None
    elif case.mode == "inplace":
        st_ref = torch.cat([st_ref, x["extra"]])
    return o_ref, st_ref


def assert_close(ref, got, label):
    """The op's accuracy gates (PCC, and max |delta| relative to max |reference|), with the worst heads named."""
    assert ref.shape == got.shape, f"{label}: shape {tuple(got.shape)}, the golden's is {tuple(ref.shape)}"
    assert torch.isfinite(got).all(), f"{label}: non-finite values"
    p = pcc(ref, got)
    delta = (ref.double() - got.double()).abs()
    max_abs, scale = delta.max().item(), ref.abs().max().item()
    if p >= PCC_MIN and max_abs <= MAX_ABS_REL * scale:
        return
    flat = delta.reshape(delta.shape[0], -1)
    worst = torch.topk(flat.max(dim=1).values, min(4, flat.shape[0]))
    where = ", ".join(f"row {i.item()}: {v.item():.3e}" for v, i in zip(worst.values, worst.indices))
    pytest.fail(f"{label}: pcc {p:.7f}, max |delta| {max_abs:.3e} against max |ref| {scale:.3e}; worst batch {where}")


def assert_same_bits(got, want, label):
    for name, a, b in (("o", got[0], want[0]), ("the state", got[1], want[1])):
        if a is None and b is None:
            continue
        if torch.equal(a, b):
            continue
        d = (a.double() - b.double()).abs()
        bad = (a != b).reshape(a.shape[0], -1).sum(dim=1)
        pytest.fail(
            f"{label}: {name} differs in {int((a != b).sum())} of {a.numel()} elements, max |d| {d.max().item():.3e}; "
            f"differing elements per batch row {bad.tolist()}"
        )


def geometries(case, cores):
    """(num_slices, units_per_core) pairs: every slice count the case takes, one unit per core and 2, 3, 5 and all the
    units looped on a core, each kept once per (NV, cores); and the op's own pick, last."""
    seen, out = set(), []
    Vt = case.V // 32
    for nv in (1, 2, 4):
        if Vt % nv:
            continue
        n = case.heads * nv
        for upc in (1, 2, 3, 5, n):
            c = -(-n // upc)
            if upc > n or c > cores or (nv, c) in seen or ((nv, upc) == (1, 1) and case.heads <= cores):
                continue
            seen.add((nv, c))
            out.append((nv, upc))
    out.append((None, None))
    return out


def run_case(device, case):
    x = make_case_inputs(case)
    cores = grid_cores(device)
    o_ref, st_ref = golden_of(x, case)
    want = baseline_call(device, x, case)
    if want is not None:
        assert_close(o_ref, want[0], "baseline o")
        if st_ref is not None:
            assert_close(st_ref, want[1], "baseline state")
        record_digests(f"{case.name}/baseline", *want)
    ran, refused = [], []
    for nv, upc in geometries(case, cores):
        cfg = Config(num_slices=nv, units_per_core=upc) if nv is not None else None
        label = f"num_slices {nv} units_per_core {upc}"
        got = try_call(device, x, case, cfg)
        if got is None:  # no L1 for this geometry's buffers
            assert nv is not None or not ran, f"the op's pick does not fit L1, but {ran} do"
            refused.append((nv, upc))
            continue
        if want is None:  # whole heads do not fit L1: the first geometry that runs is the reference
            assert_close(o_ref, got[0], f"{label}: o")
            if st_ref is not None:
                assert_close(st_ref, got[1], f"{label}: state")
            want = got
        assert_same_bits(got, want, label)
        record_digests(f"{case.name}/nv{nv}-upc{upc}", *got)
        ran.append((nv, upc))
    assert len(ran) >= 2, f"only {ran} ran; no L1 for {refused}"
    logger.info(f"{case.name}: {len(ran)} geometries {ran}; no L1 for {refused}")


# ---- the matrix ----------------------------------------------------------------------------------------------------
# name: (B, H, HV, K, V) and what the shape is there for.
SHAPES = {
    "tp4": (1, 4, 12, 128, 128),  # the served shape: Kt = Vt = 4, NV 1, 2, 4
    "tile1": (2, 2, 6, 32, 32),  # one tile each way: the smallest unit, whole heads only
    "wide_v": (1, 3, 6, 64, 256),  # K < V, 8 V columns: an update run of 4 of 8; slices of 4 and 2 columns
    "tall_k": (2, 2, 4, 256, 64),  # K > V, 8 K rows: slices of one column
    "v448": (1, 1, 3, 32, 448),  # 14 V columns: the state columns' transaction ids repeat; slices of 7
    "hv40": (1, 5, 40, 64, 64),  # two tile rows of value heads, 8 value heads per key head
    "h40": (1, 40, 40, 32, 64),  # two tile rows of key heads
    "prime": (1, 1, 13, 96, 160),  # 3 x 5 tiles, 13 units: uneven splits on every looped geometry
    "v1024": (1, 2, 2, 32, 1024),  # 32 V columns: slices of 32, 16 and 8
    "k512": (1, 2, 4, 512, 128),  # whole heads do not fit L1: the pick must slice
    "b3": (3, 7, 7, 64, 128),  # three batch rows, 21 heads
    "beyond": (10, 4, 12, 128, 128),  # 120 heads: more than a 110-core grid, so the default loops
}
MODES = ("final", "zero", "per_token", "inplace", "ring", "none")
DTYPES = (  # q/k/v, g, beta
    (F32, F32, F32),
    (BF16, BF16, BF16),
    (BF16, F32, BF16),
    (F32, BF16, F32),
    (BF16, BF16, F32),
    (F32, F32, BF16),
)
# Token counts per shape: decode, even and odd counts (the ring CB a unit ends on alternates), and for some shapes the
# token rows past 15 and the most tokens a call takes.
TOKENS = {
    "tp4": (1, 2, 3, 4, 5, 17),
    "tile1": (1, 2, 3, 6, 32),
    "wide_v": (1, 2, 3, 4, 5),
    "tall_k": (1, 2, 3, 4, 5),
    "v448": (1, 2, 3, 4),
    "hv40": (1, 2, 3, 20),
    "h40": (1, 2, 5, 32),
    "prime": (1, 2, 3, 4, 7),
    "v1024": (1, 2, 3),
    "k512": (1, 2, 3),
    "b3": (1, 2, 3, 4, 9),
    "beyond": (1, 2, 3),
}


def matrix():
    """Per shape one case per token count. The mode rotates with the shape and the token count; the dtype combination
    and the norm are then the ones the mode has met least, so across the matrix every mode meets every dtype
    combination, both settings of the norm and decode, even and odd token counts."""
    from collections import Counter

    seen = Counter()
    cases = []
    for si, (shape, (B, H, HV, K, V)) in enumerate(SHAPES.items()):
        for ti, T in enumerate(TOKENS[shape]):
            mode = MODES[(si + ti) % len(MODES)]
            di = min(range(len(DTYPES)), key=lambda d: (seen[mode, "d", d], seen[shape, "d", d], seen["d", d], d))
            norm = min((False, True), key=lambda n: (seen[mode, "n", n], seen[di, "n", n], seen[shape, "n", n], n))
            for key in ((mode, "d", di), (shape, "d", di), ("d", di), (mode, "n", norm), (di, "n", norm)):
                seen[key] += 1
            seen[shape, "n", norm] += 1
            in_d, g_d, b_d = DTYPES[di]
            name = f"{shape}-T{T}-{mode}-{_dt(in_d)}_{_dt(g_d)}_{_dt(b_d)}{'-norm' if norm else ''}"
            cases.append(Case(name, B, T, H, HV, K, V, mode, in_d, g_d, b_d, norm))
    return cases


MATRIX = matrix()


@pytest.mark.parametrize("case", MATRIX, ids=[c.name for c in MATRIX])
def test_geometries_give_the_same_bits(device, case):
    """Every geometry of the case gives the bits of whole heads one per core, which match the golden."""
    run_case(device, case)


# ---- the modes at the served shape, every token parity, looped ------------------------------------------------------
LOOPED = [
    Case(f"looped-{mode}-T{T}-{_dt(d)}{'-norm' if norm else ''}", 1, T, 4, 12, 128, 128, mode, d, d, d, norm)
    for mode in MODES
    for T, d, norm in ((2, F32, False), (3, BF16, True), (4, BF16, False), (5, F32, True))
]


@pytest.mark.parametrize("case", LOOPED, ids=[c.name for c in LOOPED])
def test_looped_units_every_mode_and_token_parity(device, case):
    """The existing looped tests run T = 1 (final, zero, in place) and T = 3 (per token, ring): here every mode runs at
    2, 3, 4 and 5 tokens, so a unit ends on either ring CB and the token CBs' slot sets start a unit on either set."""
    run_case(device, case)


# ---- the writer's bf16 rounding ------------------------------------------------------------------------------------
@pytest.mark.parametrize("norm", [False, True], ids=["host_norm", "norm"])
@pytest.mark.parametrize("cfg", [(1, 1), (1, 3), (4, 5)], ids=lambda c: f"nv{c[0]}-upc{c[1]}")
def test_bf16_output_is_the_fp32_output_rounded(device, cfg, norm):
    """q, k and v that are bf16 values give the compute kernel the same fp32 tiles whether they are uploaded as fp32 or
    as bf16, so the states agree in bits and the bf16 o is the fp32 o rounded to nearest even, in every element."""
    base = Case("bf16-rne", 1, 3, 4, 12, 128, 128, "per_token", F32, F32, F32, norm)
    x = make_case_inputs(base)
    for name in ("q", "k", "v"):
        x[name] = x[name].to(torch.bfloat16).float()
    pc = Config(num_slices=cfg[0], units_per_core=cfg[1])
    o32, st32 = measured_call(device, x, base, pc)
    as_bf16 = Case("bf16-rne", 1, 3, 4, 12, 128, 128, "per_token", BF16, F32, F32, norm)
    o16, st16 = measured_call(device, x, as_bf16, pc)
    assert torch.equal(st16, st32), "the states differ between bf16 and fp32 uploads of the same values"
    want = o32.to(torch.bfloat16).float()
    bad = int((o16 != want).sum())
    assert bad == 0, f"{bad} of {want.numel()} elements of the bf16 o are not the fp32 o rounded to nearest even"


# ---- an output that shares an input's buffer, units looped -----------------------------------------------------------
ALIAS_CASES = [
    # (alias, dtype, num_slices, units_per_core)
    *[(a, d, None, upc) for a in ("q", "k") for d in (F32, BF16) for upc in (1, 2, 5, 12)],
    *[("v", d, nv, upc) for d in (F32, BF16) for nv in (1, 2) for upc in (1, 3)],
]


@pytest.mark.parametrize(
    "alias, dtype, nv, upc", ALIAS_CASES, ids=[f"{a}-{_dt(d)}-nv{nv}-upc{upc}" for a, d, nv, upc in ALIAS_CASES]
)
def test_output_in_an_input_buffer_with_looped_units(device, alias, dtype, nv, upc):
    """o written into q's, k's or v's buffer (H = HV, K = V) while a core loops over units, the reader a unit ahead:
    the bits of the call that writes o into its own tensor."""
    case = Case(f"alias-{alias}", 2, 2, 6, 6, 64, 64, "final", dtype, dtype, dtype, False)
    x = make_case_inputs(case)
    want = measured_call(device, x, case, Config(num_slices=1, units_per_core=1))
    got = measured_call(device, x, case, Config(num_slices=nv, units_per_core=upc), alias=alias)
    assert_same_bits(got, want, f"o in {alias}'s buffer")


# ---- isolation between the units a core runs -------------------------------------------------------------------------
@pytest.mark.parametrize("cfg", [(1, 12), (1, 5), (4, 48), (2, 7)], ids=lambda c: f"nv{c[0]}-upc{c[1]}")
@pytest.mark.parametrize("dtype", [F32, BF16], ids=_dt)
def test_a_nan_head_does_not_reach_the_heads_run_after_it(device, cfg, dtype):
    """Head 5 gets a NaN v and head 7 a NaN state. On a core that runs them and then other heads, the other heads'
    o and states are the bits of the call without the NaNs: nothing of a unit survives into the next one (DEST slots,
    parked SFPU scalars, CB paddings, the state ring)."""
    case = Case("nan-head", 1, 3, 4, 12, 128, 128, "per_token", dtype, dtype, dtype, True)
    x = make_case_inputs(case)
    clean = measured_call(device, x, case, Config(num_slices=1, units_per_core=1))
    bad = dict(x)
    bad["v"] = x["v"].clone()
    bad["v"][:, :, 5] = float("nan")
    bad["initial_state"] = x["initial_state"].clone()
    bad["initial_state"][:, 7] = float("nan")
    o, state = run_call(device, bad, case, Config(num_slices=cfg[0], units_per_core=cfg[1]))
    others = [hv for hv in range(12) if hv not in (5, 7)]
    for hv in (5, 7):  # how the NaN shows in its own head is the hardware's business; it is logged, not asserted
        logger.info(f"head {hv}: {int((~torch.isfinite(o[:, :, hv])).sum())} of {o[:, :, hv].numel()} o non-finite")
    assert torch.equal(o[:, :, others], clean[0][:, :, others]), "a NaN head changed another head's o"
    assert torch.equal(state[:, :, others], clean[1][:, :, others]), "a NaN head changed another head's state"


# ---- the program cache: one program, other buffers and other data ----------------------------------------------------
@pytest.mark.parametrize("mode", ["inplace", "ring", "per_token"])
def test_cached_program_follows_the_buffers(device, mode):
    """Three calls of one looped program on different data, with another tensor allocated between them so every buffer
    moves: each call gives the bits of one unit per core on its own data, and the cache holds the two programs."""
    case = Case(f"cache-{mode}", 2, 3, 4, 8, 64, 128, mode, BF16, F32, BF16, True)
    looped = Config(num_slices=2, units_per_core=3)
    one = Config(num_slices=1, units_per_core=1)
    entries = None
    held = []
    for i in range(3):
        x = make_case_inputs(case, seed_tag=str(i))
        want = run_call(device, x, case, one)
        got = run_call(device, x, case, looped)
        assert_same_bits(got, want, f"call {i}")
        if entries is None:
            entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries, f"call {i} added a program"
        held.append(_upload(device, torch.zeros(1, 1, 32 * (i + 1), 64), F32))  # moves the next call's buffers


# ---- run-to-run determinism of a looped program ------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case, cfg",
    [
        (Case("repeat-fp32", 1, 3, 4, 12, 128, 128, "per_token", F32, F32, F32, False), (4, 5)),
        (Case("repeat-bf16", 2, 2, 4, 12, 128, 128, "inplace", BF16, BF16, BF16, True), (2, 3)),
        (Case("repeat-v448", 1, 2, 1, 3, 32, 448, "final", F32, F32, F32, False), (1, 3)),
        (Case("repeat-zero", 1, 1, 4, 12, 128, 128, "zero", BF16, F32, F32, False), (1, 12)),
    ],
    ids=lambda v: v.name if isinstance(v, Case) else f"nv{v[0]}-upc{v[1]}",
)
def test_looped_program_repeats_its_bits(device, case, cfg):
    """Twenty runs of one looped program, a NaN call before each: the reader lands the next unit's state and token
    while the compute runs, so a race between them would show as bits that change from run to run."""
    x = make_case_inputs(case)
    pc = Config(num_slices=cfg[0], units_per_core=cfg[1])
    first = measured_call(device, x, case, pc)
    for i in range(1, 20):
        assert_same_bits(measured_call(device, x, case, pc), first, f"run {i}")


# ---- tensors in L1 ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["inplace", "per_token", "zero"])
@pytest.mark.parametrize("dtype", [F32, BF16], ids=_dt)
def test_tensors_in_l1(device, mode, dtype):
    """The inputs, the state and the outputs interleaved in L1 instead of DRAM: the bits of the DRAM call."""
    case = Case(f"l1-{mode}", 1, 2, 2, 6, 32, 64, mode, dtype, dtype, dtype, False)
    x = make_case_inputs(case)
    want = measured_call(device, x, case, Config(num_slices=1, units_per_core=1))
    l1 = ttnn.L1_MEMORY_CONFIG
    for cfg in ((1, 1), (2, 5)):
        got = measured_call(device, x, case, Config(num_slices=cfg[0], units_per_core=cfg[1]), in_mem=l1, out_mem=l1)
        assert_same_bits(got, want, f"L1, num_slices {cfg[0]} units_per_core {cfg[1]}")


# ---- the op's pick runs -----------------------------------------------------------------------------------------------
PICK_SHAPES = [  # (B, H, HV, K, V, T)
    (1, 1, 2, 32, 2048, 1),
    (1, 1, 1, 1024, 32, 2),
    (1, 2, 2, 512, 256, 1),
    (1, 1, 3, 256, 512, 2),
    (2, 3, 3, 96, 352, 1),
    (1, 4, 24, 512, 128, 1),
    (1, 1, 1, 768, 768, 1),
    (12, 1, 10, 64, 64, 2),
    # A whole head's buffers (1,484,800 B) fit the largest L1 a device can be opened with (1,530,976 B on Blackhole)
    # but not what a default device has for CBs (1,460,288 B); two slices fit.
    (1, 32, 32, 320, 192, 1),
    (1, 16, 16, 800, 64, 1),
    (4, 12, 12, 320, 192, 1),
]


@pytest.mark.parametrize("shape", PICK_SHAPES, ids=lambda s: "B{}-H{}-HV{}-K{}-V{}-T{}".format(*s))
@pytest.mark.parametrize("dtype, mode", [(F32, "final"), (BF16, "ring")], ids=["fp32-final", "bf16-ring"])
def test_the_ops_pick_runs_when_a_slice_count_runs(device, shape, dtype, mode):
    """Without a program config the op runs whenever the call runs with some slice count given, and matches the
    golden; it fails for L1 only when every slice count does. What fits is the device's answer, not a formula's: each
    slice count is tried."""
    B, H, HV, K, V, T = shape
    case = Case("pick-" + "-".join(map(str, shape)), B, T, H, HV, K, V, mode, dtype, dtype, dtype, True)
    x = make_case_inputs(case)
    runs, refused = [], {}
    for nv in (1, 2, 4):
        if (V // 32) % nv:
            continue
        try:
            measured_call(device, x, case, Config(num_slices=nv))
            runs.append(nv)
        except RuntimeError as e:
            assert _l1_line(e), f"num_slices {nv} failed on something other than L1: {str(e)[:400]}"
            refused[nv] = _l1_line(e)
    try:
        o, state = measured_call(device, x, case, None)
    except RuntimeError as e:
        assert _l1_line(e), f"the call failed on something other than L1: {str(e)[:400]}"
        assert not runs, f"the op's pick fails ({_l1_line(e)}), but the call runs with num_slices {runs}"
        return
    assert runs, f"the op's pick runs although no slice count given runs: {refused}"
    o_ref, st_ref = golden_of(x, case)
    assert_close(o_ref, o, "o")
    assert_close(st_ref, state, "state")
