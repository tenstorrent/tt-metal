# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the golden recorder's model identity (reference/hf_harness.py): hy4_specs/
hy4_backbone_decode_spec.md sections 5.1 and 3.4, work package B3.

* ``load_golden`` refuses a golden of another checkpoint or another latent eps than the process's, and takes a file
  without the fields as a preview golden at 1e-6 (a process without HY4_HF_MODEL counts as a preview process); the
  finders go through it.
* ``run_checkpoint``: a recording at another latent eps is marked as such and refused where the checkpoint's eps runs.
* The RoPE pairing patch refuses a modeling module without ``apply_rotary_pos_emb`` or whose attention / indexer do
  not call it by name, and a model whose forward did not go through the patch (or whose patch was swapped after it
  was loaded).
* The rotations: tencent/Hy4's equals transformers v5.24.0 ``hy_v4_vl``'s fp32 formula bit for bit; the preview's is
  bit-equal to the function its goldens were recorded with (a frozen copy below) on random BF16 inputs.
* With transformers' ``hy_v4`` (the recorder's environment only; skipped elsewhere): the patch on the real module
  and a small HYV4Model; the latent eps set by ``_set_eps``; ``hf_config`` of both real checkpoints (the preview's
  config is the one from_pretrained builds, in every field HF reads; Hy4's per-layer lists are its text_config's).
  And the wiring on the real checkpoints at 1 layer: ``load_truncated_model`` (eps, rotation, watch, meta, the
  half-split refusal) and ``record_golden`` into tmp_path (meta read back, k_pass at the checkpoint's eps, bit for
  bit); the vision-token refusal of both recorders.
* The eps patch refuses a norm that does not read ``variance_epsilon``; a recording at another latent eps is named
  as such and kept out of golden directories; spec 5.3 gate 1's evaluator (``decode_gate``).

No device, no ttnn. Writes only under pytest's tmp_path. The two checkpoint directories: $HY4_DF8O_HY4 and
$HY4_DF8O_PREVIEW, with this host's paths as defaults (as tests/test_checkpoint_host.py).
"""

from __future__ import annotations

import os
import types
from pathlib import Path

import pytest
import torch

from models.experimental.hy4_preview import checkpoint as C
from models.experimental.hy4_preview.reference import hf_harness as H

DIRS = {
    "hy4": Path(os.environ.get("HY4_DF8O_HY4", "/mnt/data/zni/models/Hy4")),
    "preview": Path(os.environ.get("HY4_DF8O_PREVIEW", "/mnt/data/zni/models/Hy4-preview")),
}


def _ck(family: str, latent_eps: float | None = None) -> C.CheckpointInfo:
    """A synthetic CheckpointInfo (no directory read): only name and eps matter to the golden check."""
    hy4 = family == "hy4"
    return C.CheckpointInfo(
        family=family,
        name=C.FAMILIES[family],
        root=Path(f"/nonexistent/{family}"),
        revision=None,
        fingerprint="0" * 32,
        text={},
        latent_eps=(1e-5 if hy4 else 1e-6) if latent_eps is None else latent_eps,
        norm_eps=1e-5,
        hc_eps=1e-6,
        index_key_eps=1e-5,
        mtp_layers=0 if hy4 else 1,
        forms=("plain", "dfly2") if hy4 else ("plain", "mtp", "dfly2"),
        mask_token_id=120009 if hy4 else None,
        vision_token_ids=tuple(range(120118, 120125)) if hy4 else (),
        latent_scale=1.0430,
    )


def _golden(tmp_path: Path, name: str, **meta) -> Path:
    path = tmp_path / name
    torch.save({"meta": {"rope_pairing": "interleaved", **meta}, "input_ids": torch.arange(4)}, path)
    return path


@pytest.fixture
def interleaved(monkeypatch):
    monkeypatch.setenv("HY4_ROPE_PAIRING", "interleaved")


# ---------------------------------------------------------------------------------------------------------------
# load_golden
# ---------------------------------------------------------------------------------------------------------------
def test_load_golden_checks_model_and_eps(tmp_path, interleaved):
    plain = _golden(tmp_path, "fieldless.pt")
    hy4 = _golden(tmp_path, "hy4.pt", model={"name": C.MODEL}, latent_eps=1e-5)
    hy4_1e6 = _golden(tmp_path, "hy4_1e6.pt", model={"name": C.MODEL}, latent_eps=1e-6)
    preview = _golden(tmp_path, "preview.pt", model={"name": C.PREVIEW}, latent_eps=1e-6)
    preview_1e5 = _golden(tmp_path, "preview_1e5.pt", model={"name": C.PREVIEW}, latent_eps=1e-5)

    # a field-less file is the preview's at 1e-6
    assert H.golden_model(torch.load(plain, weights_only=False)) == (C.PREVIEW, 1e-6)
    assert H.load_golden(plain, _ck("preview"))["meta"] == {"rope_pairing": "interleaved"}
    with pytest.raises(  # allow-pytest.raises
        AssertionError, match=r"recorded on tencent/Hy4-preview at latent eps 1e-06; .* tencent/Hy4 "
    ):
        H.load_golden(plain, _ck("hy4"))

    assert H.load_golden(hy4, _ck("hy4"))["meta"]["latent_eps"] == 1e-5
    assert H.load_golden(preview, _ck("preview"))["meta"]["model"]["name"] == C.PREVIEW
    for path, ck in ((hy4, _ck("preview")), (preview, _ck("hy4"))):  # the other family
        with pytest.raises(  # allow-pytest.raises
            AssertionError, match="HY4_HF_MODEL and HY4_GOLDEN_DIR must change together"
        ):
            H.load_golden(path, ck)
    for path, ck in ((hy4_1e6, _ck("hy4")), (preview_1e5, _ck("preview")), (hy4, _ck("hy4", 1e-6))):  # another eps
        with pytest.raises(AssertionError, match="latent eps"):  # allow-pytest.raises: a host check
            H.load_golden(path, ck)

    # the pairing is still checked, and first
    half = _golden(tmp_path, "half.pt", model={"name": C.MODEL}, latent_eps=1e-5, rope_pairing="half_split")
    with pytest.raises(AssertionError, match="RoPE pairing 'half_split'"):  # allow-pytest.raises: a host check
        H.load_golden(half, _ck("hy4"))


def test_load_golden_default_is_the_process(tmp_path, interleaved, monkeypatch):
    """Without ``ck``: the process's checkpoint; a process without HY4_HF_MODEL is a preview process at 1e-6. The
    finders read through load_golden."""
    monkeypatch.delenv(C.ROOT_ENV, raising=False)
    monkeypatch.delenv(C.FAMILY_ENV, raising=False)
    assert H.process_model() == (C.PREVIEW, 1e-6)
    H.load_golden(_golden(tmp_path, "fieldless.pt"))
    H.load_golden(_golden(tmp_path, "preview.pt", model={"name": C.PREVIEW}, latent_eps=1e-6))
    with pytest.raises(AssertionError, match="tencent/Hy4 at latent eps 1e-05"):  # allow-pytest.raises: a host check
        H.load_golden(_golden(tmp_path, "hy4.pt", model={"name": C.MODEL}, latent_eps=1e-5))

    root = tmp_path / "goldens"
    root.mkdir()
    _golden(root, "hy4_decode_L1_P2_T1_bfloat16_000000000000.pt", model={"name": C.MODEL}, latent_eps=1e-5)
    with pytest.raises(AssertionError, match="tencent/Hy4 at latent eps"):  # allow-pytest.raises: a host check
        H.find_decode_golden(1, 2, root=root)
    _golden(root, "hy4_prefill_L1_S2_bfloat16_000000000000.pt")
    assert H.find_golden(1, 2, root=root)["meta"]["file"].endswith("hy4_prefill_L1_S2_bfloat16_000000000000.pt")


@pytest.mark.parametrize("family", ["hy4", "preview"])
def test_load_golden_real_process(tmp_path, interleaved, monkeypatch, family):
    """With HY4_HF_MODEL at a real directory (and HY4_FAMILY naming it): that checkpoint's goldens only."""
    if not (DIRS[family] / "config.json").is_file():
        pytest.skip(f"{DIRS[family]} is not on this host")
    monkeypatch.setenv(C.ROOT_ENV, str(DIRS[family]))
    monkeypatch.setenv(C.FAMILY_ENV, family)
    ck = C.checkpoint()
    assert H.process_model() == (ck.name, ck.latent_eps)
    own = _golden(tmp_path, "own.pt", model=ck.stamp(), latent_eps=ck.latent_eps)
    H.load_golden(own)
    other = "preview" if family == "hy4" else "hy4"
    foreign = _golden(tmp_path, "foreign.pt", model={"name": C.FAMILIES[other]}, latent_eps=_ck(other).latent_eps)
    with pytest.raises(AssertionError, match="must change together"):  # allow-pytest.raises: a host check
        H.load_golden(foreign)
    if family == "hy4":
        with pytest.raises(AssertionError, match="tencent/Hy4-preview at latent eps 1e-06"):  # allow-pytest.raises
            H.load_golden(_golden(tmp_path, "fieldless.pt"))
    else:
        H.load_golden(_golden(tmp_path, "fieldless.pt"))


def test_run_checkpoint_latent_eps_override(tmp_path, interleaved):
    """A recording at another latent eps (spec 5.3 gate 4) is the checkpoint with that eps; its golden is refused in a
    process of the checkpoint's own eps."""
    hy4 = _ck("hy4")
    assert H.run_checkpoint(hy4) is hy4 and H.run_checkpoint(hy4, 1e-5) is hy4
    other = H.run_checkpoint(hy4, 1e-6)
    assert other.latent_eps == 1e-6 and other.name == hy4.name and other.stamp() == hy4.stamp()
    golden = _golden(tmp_path, "eps1e-6.pt", model=other.stamp(), latent_eps=other.latent_eps)
    H.load_golden(golden, other)
    with pytest.raises(  # allow-pytest.raises
        AssertionError, match="latent eps 1e-06; this process runs tencent/Hy4 at 1e-05"
    ):
        H.load_golden(golden, hy4)


# ---------------------------------------------------------------------------------------------------------------
# the pairing patch
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture
def rotary_state(monkeypatch):
    """A fresh process-wide patch state, put back after the test."""
    monkeypatch.setattr(H, "_HF_ROTARY", {})


def _module(name: str, calls_by_name: bool = True, with_function: bool = True):
    """A stand-in modeling module: the function, and an attention and an indexer whose forward calls it by name (or
    calls something else)."""
    module = types.ModuleType(name)

    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        return q, k

    if with_function:
        module.apply_rotary_pos_emb = apply_rotary_pos_emb
    namespace = {}
    call = "apply_rotary_pos_emb" if calls_by_name else "something_else"
    exec(f"def forward(self, q, k, cos, sin):\n    return {call}(q, k, cos, sin)\n", module.__dict__, namespace)
    module.HYV4Attention = type("HYV4Attention", (), {"forward": namespace["forward"]})
    module.HYV4Indexer = type("HYV4Indexer", (), {"forward": namespace["forward"]})
    return module


def test_pairing_patch_refuses_a_module_without_the_function(rotary_state):
    with pytest.raises(  # allow-pytest.raises
        AssertionError, match="has no apply_rotary_pos_emb: the RoPE pairing patch would do nothing"
    ):
        H.set_hf_rope_pairing("interleaved", module=_module("fake_no_fn", with_function=False))
    with pytest.raises(  # allow-pytest.raises
        AssertionError, match="HYV4Attention.forward does not call apply_rotary_pos_emb by name"
    ):
        H.set_hf_rope_pairing("interleaved", module=_module("fake_other_name", calls_by_name=False))
    assert H._HF_ROTARY == {}, "a refused module must leave the patch state untouched"


def test_pairing_patch_installs_and_restores(rotary_state):
    module = _module("fake_hy_v4")
    original = module.apply_rotary_pos_emb
    assert H.set_hf_rope_pairing("interleaved", fp32=True, module=module) == "interleaved"
    assert module.apply_rotary_pos_emb.rotation is H._apply_rotary_pos_emb_interleaved_fp32
    assert H.set_hf_rope_pairing("interleaved", module=module) == "interleaved"
    assert module.apply_rotary_pos_emb.rotation is H._apply_rotary_pos_emb_interleaved
    assert H.set_hf_rope_pairing("half_split", module=module) == "half_split"
    assert module.apply_rotary_pos_emb is original
    with pytest.raises(AssertionError, match="only the interleaved one"):  # allow-pytest.raises: a host check
        H.set_hf_rope_pairing("half_split", fp32=True, module=module)


class _Model(torch.nn.Module):
    """``layers`` layers; a forward calls the module's rotation ``rotations`` times."""

    def __init__(self, module, layers: int, rotations: int):
        super().__init__()
        self.module, self.rotations, self.rope_pairing = module, rotations, "interleaved"
        self.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(layers))

    def forward(self, x):
        cos = torch.ones(1, x.shape[2], 8, dtype=x.dtype)  # x [B, H, S, d]
        for _ in range(self.rotations):
            x, _ = self.module.apply_rotary_pos_emb(x, x, cos, 0 * cos)
        return x


def test_pairing_patch_must_be_called_in_the_forward(rotary_state):
    module = _module("fake_hy_v4_watch")
    H.set_hf_rope_pairing("interleaved", module=module)
    x = torch.randn(1, 2, 3, 8, dtype=torch.bfloat16)
    good = _Model(module, layers=2, rotations=2)
    H._watch_rope(good, module)
    torch.testing.assert_close(good(x), x)  # cos 1, sin 0: the rotation is the identity
    for rotations in (0, 1):
        silent = _Model(module, layers=2, rotations=rotations)
        H._watch_rope(silent, module)
        with pytest.raises(  # allow-pytest.raises
            AssertionError, match=f"was called {rotations} times in a forward of 2 layers"
        ):
            silent(x)
    # a second load of the same pairing and precision installs a new wrapper of the same rotation: accepted
    H.set_hf_rope_pairing("interleaved", module=module)
    torch.testing.assert_close(good(x), x)
    # the patch is process-wide: a later swap is refused at the next forward of a model loaded before it
    H.set_hf_rope_pairing("interleaved", fp32=True, module=module)
    with pytest.raises(AssertionError, match="changed since this model was loaded"):  # allow-pytest.raises
        good(x)
    H.set_hf_rope_pairing("half_split", module=module)
    with pytest.raises(AssertionError, match="changed since this model was loaded"):  # allow-pytest.raises
        good(x)


def test_hf_rope_patched_restores(rotary_state):
    """The context manager tests use: the pairing while the block runs, the module's own function afterwards (also
    when the block raises), nothing changed on a module the site check refuses."""
    module = _module("fake_hy_v4_ctx")
    original = module.apply_rotary_pos_emb
    with H.hf_rope_patched(module, "interleaved") as pairing:
        assert pairing == "interleaved"
        assert module.apply_rotary_pos_emb.rotation is H._apply_rotary_pos_emb_interleaved
    assert module.apply_rotary_pos_emb is original
    with pytest.raises(RuntimeError, match="inside"):  # allow-pytest.raises: a host check
        with H.hf_rope_patched(module, "interleaved", fp32=True):
            raise RuntimeError("inside")
    assert module.apply_rotary_pos_emb is original
    refused = _module("fake_hy_v4_ctx_other", calls_by_name=False)
    before = refused.apply_rotary_pos_emb
    with pytest.raises(AssertionError, match="does not call apply_rotary_pos_emb by name"):  # allow-pytest.raises
        with H.hf_rope_patched(refused, "interleaved"):
            pass
    assert refused.apply_rotary_pos_emb is before


# ---------------------------------------------------------------------------------------------------------------
# the eps patch's site, a measurement's target, gate 1
# ---------------------------------------------------------------------------------------------------------------
class _NormReadsVarianceEpsilon(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.variance_epsilon = 1e-6

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)


class _NormReadsEps(torch.nn.Module):
    """Keeps its eps under another name: setting variance_epsilon on it would change nothing."""

    def __init__(self):
        super().__init__()
        self.eps = 1e-6

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class _NormStoresButIgnores(_NormReadsEps):
    def __init__(self):
        super().__init__()
        self.variance_epsilon = 1e-6  # present, but its forward reads self.eps


def test_eps_patch_refuses_a_norm_that_does_not_read_it():
    H._check_eps_site(_NormReadsVarianceEpsilon())
    for norm in (_NormReadsEps(), _NormStoresButIgnores()):
        with pytest.raises(AssertionError, match="the latent eps patch would do nothing"):  # allow-pytest.raises
            H._check_eps_site(norm)


def test_measurement_target(tmp_path, monkeypatch):
    """A recording at another latent eps carries the eps in its name and never goes into HY4_GOLDEN_DIR or a directory
    of ordinary goldens; the checkpoint's own eps keeps the ordinary path."""
    golden_dir, other = tmp_path / "golden", tmp_path / "eps1e-6"
    golden_dir.mkdir()
    monkeypatch.setattr(H, "GOLDEN_ROOT", golden_dir)
    own = _ck("hy4")
    measured = H.run_checkpoint(own, 1e-6)
    name = "hy4_decode_L6_P31_T32_bfloat16_2fa5f8fd8b14.pt"
    assert H.measurement_target(golden_dir / name, own, own) == golden_dir / name
    out = H.measurement_target(other / name, measured, own)
    assert out == other / "hy4_decode_L6_P31_T32_bfloat16_2fa5f8fd8b14_latent_eps1e-06.pt"
    with pytest.raises(  # allow-pytest.raises
        AssertionError, match=r"may not go into the golden directory .*HY4_GOLDEN_DIR"
    ):
        H.measurement_target(golden_dir / name, measured, own)
    elsewhere = tmp_path / "goldens_by_hand"
    elsewhere.mkdir()
    (elsewhere / name).write_bytes(b"")  # an ordinary golden there
    with pytest.raises(AssertionError, match="holds goldens at the checkpoint's own eps"):  # allow-pytest.raises
        H.measurement_target(elsewhere / name, measured, own)
    other.mkdir()
    out.write_bytes(b"")  # measurements beside measurements are fine
    assert H.measurement_target(other / name, measured, own) == out


def _decode_golden(cached, full_logits):
    return {"logits": torch.tensor(full_logits, dtype=torch.float32), "cached_logits_argmax": torch.tensor(cached)}


def test_decode_gate():
    """5.3 gate 1: finite logits, ceil(29 / 32 x steps) agreeing steps, every other step a near tie (< 0.5 logit)."""
    rows = [[0.0, 1.0, 0.0]] * 32
    ok, line = H.decode_gate(_decode_golden([1] * 32, rows))
    assert ok and line.endswith(": PASS") and "on 32 of 32 steps (need 29)" in line
    near = [[0.0, 1.0, 0.9]] * 3 + rows[3:]  # three steps where the cached pick (2) loses by 0.1
    ok, line = H.decode_gate(_decode_golden([2] * 3 + [1] * 29, near))
    assert ok and "on 29 of 32 steps" in line and "(0, 0.1)" in line
    ok, line = H.decode_gate(_decode_golden([2] * 4 + [1] * 28, [[0.0, 1.0, 0.9]] * 4 + rows[4:]))
    assert not ok and line.endswith(": FAIL")  # 28 of 32
    ok, line = H.decode_gate(_decode_golden([0] + [1] * 31, rows))
    assert not ok and "(0, 1.0)" in line  # a clear disagreement
    ok, line = H.decode_gate(_decode_golden([1] * 32, [[0.0, float("nan"), 0.0]] + rows[1:]))
    assert not ok and "NOT FINITE" in line
    ok, line = H.decode_gate(_decode_golden([1] * 6, rows[:6]))
    assert ok and "(need 6)" in line


# ---------------------------------------------------------------------------------------------------------------
# the rotations
# ---------------------------------------------------------------------------------------------------------------
def _frozen_preview_rotation(q, k, cos, sin, unsqueeze_dim=1):
    """hf_harness._apply_rotary_pos_emb_interleaved as of 0de1ab5e13b, the function the preview's interleaved
    goldens were recorded with (copied, not imported: it must not follow a change of the module)."""
    half = cos.shape[-1] // 2
    cos = cos[..., :half].unsqueeze(unsqueeze_dim)
    sin = sin[..., :half].unsqueeze(unsqueeze_dim)

    def rot(x):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).flatten(-2)

    return rot(q), rot(k)


def _v524_rotate_half(x):
    """transformers v5.24.0 hy_v4_vl rotate_half (dfly2_ref/transformers_v5.24.0_hy/hy_v4_vl/modeling_hy_v4_vl.py)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _v524_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """transformers v5.24.0 hy_v4_vl apply_rotary_pos_emb, copied (that version is not installed on this host)."""
    original_dtype = q.dtype
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    cos = cos[..., : cos.shape[-1] // 2].repeat_interleave(2, dim=-1)
    sin = sin[..., : sin.shape[-1] // 2].repeat_interleave(2, dim=-1)
    q_embed = (q.float() * cos) + (_v524_rotate_half(q).float() * sin)
    k_embed = (k.float() * cos) + (_v524_rotate_half(k).float() * sin)
    return q_embed.to(original_dtype), k_embed.to(original_dtype)


def _hf_cos_sin(positions: torch.Tensor, dim: int = 64, theta: float = 1e7, dtype=torch.bfloat16):
    """cos / sin as HF's rotary embedding hands them: cat(freqs, freqs), cast to the model dtype. [1, S, dim]"""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    freqs = positions[None, :, None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


# the two call shapes: the attention [B, H, S, d] (unsqueeze_dim 1), the indexer [B, S, H, d] (unsqueeze_dim 2)
SHAPES = [((2, 8, 33, 64), (2, 1, 33, 64), 1), ((2, 33, 8, 64), (2, 33, 1, 64), 2)]


def _inputs(q_shape, k_shape, unsqueeze_dim, seed):
    g = torch.Generator().manual_seed(seed)
    S = q_shape[2] if unsqueeze_dim == 1 else q_shape[1]
    positions = torch.randint(0, 1 << 20, (S,), generator=g)
    cos, sin = _hf_cos_sin(positions)
    cos, sin = cos.expand(q_shape[0], -1, -1), sin.expand(q_shape[0], -1, -1)
    q = (torch.randn(q_shape, generator=g) * 4).to(torch.bfloat16)
    k = (torch.randn(k_shape, generator=g) * 4).to(torch.bfloat16)
    return q, k, cos, sin


@pytest.mark.parametrize("q_shape,k_shape,unsqueeze_dim", SHAPES, ids=["attention", "indexer"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hy4_rotation_is_the_fp32_formula(q_shape, k_shape, unsqueeze_dim, seed):
    q, k, cos, sin = _inputs(q_shape, k_shape, unsqueeze_dim, seed)
    got = H._apply_rotary_pos_emb_interleaved_fp32(q, k, cos, sin, unsqueeze_dim)
    want = _v524_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim)
    for a, b in zip(got, want):
        assert a.dtype == torch.bfloat16 and torch.equal(a, b)
    # the formula itself, written out per pair in float64 from the same BF16 operands: one rounding to BF16 apart
    c, s = cos[..., :32].double().unsqueeze(unsqueeze_dim), sin[..., :32].double().unsqueeze(unsqueeze_dim)
    for x, y in zip((q, k), got):
        x1, x2 = x[..., 0::2].double(), x[..., 1::2].double()
        exact = torch.stack((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).flatten(-2)
        torch.testing.assert_close(y.double(), exact, rtol=2**-8, atol=1e-6)
    # and it is not the preview's BF16 rotation (the patch makes a difference on these inputs)
    old = _frozen_preview_rotation(q, k, cos, sin, unsqueeze_dim)
    assert not all(torch.equal(a, b) for a, b in zip(got, old))


@pytest.mark.parametrize("q_shape,k_shape,unsqueeze_dim", SHAPES, ids=["attention", "indexer"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_preview_rotation_unchanged(q_shape, k_shape, unsqueeze_dim, seed):
    q, k, cos, sin = _inputs(q_shape, k_shape, unsqueeze_dim, seed)
    got = H._apply_rotary_pos_emb_interleaved(q, k, cos, sin, unsqueeze_dim)
    want = _frozen_preview_rotation(q, k, cos, sin, unsqueeze_dim)
    for a, b in zip(got, want):
        assert a.dtype == b.dtype and torch.equal(a, b)


# ---------------------------------------------------------------------------------------------------------------
# with transformers' hy_v4 (the recorder's environment)
# ---------------------------------------------------------------------------------------------------------------
def _hy_v4():
    return pytest.importorskip("transformers.models.hy_v4.modeling_hy_v4")


def _tiny_model(M, layers: int = 2, rms_norm_eps: float = 1e-5):
    from transformers.models.hy_v4.configuration_hy_v4 import HYV4Config

    config = HYV4Config(
        vocab_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=64,
        intermediate_size=96,
        moe_intermediate_size=32,
        num_hidden_layers=layers,
        num_attention_heads=4,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        n_routed_experts=8,
        num_experts_per_tok=2,
        mlp_layer_types=["dense"] + ["sparse"] * (layers - 1),
        indexer_types=["full"] + ["shared"] * (layers - 1),
        index_topk=64,
        index_head_dim=16,
        index_n_heads=2,
        rms_norm_eps=rms_norm_eps,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7},
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    return M.HYV4Model(config).eval()


@pytest.mark.parametrize("fp32", [False, True], ids=["preview", "hy4"])
def test_patch_on_the_real_module(rotary_state, monkeypatch, fp32):
    """transformers' hy_v4 passes the site check, a forward of a small model goes through the patch (once per layer
    in the attention, once more in a full layer's indexer), and the module's function is put back afterwards."""
    M = _hy_v4()
    monkeypatch.setattr(M, "apply_rotary_pos_emb", M.apply_rotary_pos_emb)  # restored after the test
    model = _tiny_model(M)
    model.rope_pairing = H.set_hf_rope_pairing("interleaved", fp32=fp32, module=M)
    H._watch_rope(model, M)
    with torch.no_grad():
        model(input_ids=torch.arange(5)[None] + 3, use_cache=False)
    assert H._HF_ROTARY["calls"] == 3  # 2 attentions + layer 0's indexer


def test_set_eps_refuses_a_norm_without_the_attribute():
    M = _hy_v4()
    model = _tiny_model(M)
    model.layers[1].self_attn.kv_a_layernorm = _NormReadsEps()
    with pytest.raises(AssertionError, match="the latent eps patch would do nothing"):  # allow-pytest.raises
        H._set_eps(model, _ck("hy4"))


def test_set_eps(monkeypatch):
    """_set_eps puts the checkpoint's latent eps on q_a / kv_a_layernorm and asserts the other eps."""
    M = _hy_v4()
    model = _tiny_model(M)
    assert {layer.self_attn.q_a_layernorm.variance_epsilon for layer in model.layers} == {1e-6}  # HF's default
    H._set_eps(model, _ck("hy4"))
    for layer in model.layers:
        assert layer.self_attn.q_a_layernorm.variance_epsilon == 1e-5
        assert layer.self_attn.kv_a_layernorm.variance_epsilon == 1e-5
    H._set_eps(model, _ck("preview"))
    assert {layer.self_attn.kv_a_layernorm.variance_epsilon for layer in model.layers} == {1e-6}
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host check
        H._set_eps(_tiny_model(M, rms_norm_eps=1e-6), _ck("hy4"))  # its layer norms are not the checkpoint's


@pytest.mark.parametrize("family", ["hy4", "preview"])
def test_hf_config_of_the_real_checkpoints(family):
    """The HF config is built from the text config: Hy4's per-layer lists (only in text_config) and values reach
    it, the keys HF does not take are dropped by name; for the preview every field HF reads is what from_pretrained
    gave before (the recorder's config did not change for it)."""
    _hy_v4()
    from transformers.models.hy_v4.configuration_hy_v4 import HYV4Config

    if not (DIRS[family] / "config.json").is_file():
        pytest.skip(f"{DIRS[family]} is not on this host")
    ck = C.checkpoint(DIRS[family])
    config, dropped = H.hf_config(ck)
    assert config.num_hidden_layers == 78 and list(config.mlp_layer_types) == ["dense"] + ["sparse"] * 77
    assert list(config.indexer_types) == ck.text["indexer_types"]
    assert config.rms_norm_eps == 1e-5 and config.hc_eps == 1e-6 and config.q_lora_rank == 2048
    assert config.rope_parameters["rope_theta"] == 1e7
    assert "qk_norm" not in vars(config) and not any(key.startswith("dfly_") for key in vars(config))
    if family == "hy4":
        assert {"qk_norm", "dfly_num_hidden_layers", "image_token_id", "num_nextn_predict_layers"} <= set(dropped)
        assert {"rope_parameters.mrope_section", "rope_parameters.mrope_interleaved"} <= set(dropped)
        assert set(config.rope_parameters) == {"rope_theta", "rope_type"}
    else:
        before = HYV4Config.from_pretrained(str(DIRS[family]))
        import dataclasses

        for field in dataclasses.fields(HYV4Config):
            assert getattr(config, field.name) == getattr(before, field.name), field.name
        assert config.num_key_value_heads == before.num_key_value_heads and config.head_dim == before.head_dim


def test_hf_config_checks_the_layer_lists(monkeypatch):
    """hf_config refuses an HF config whose per-layer lists are not the text config's (a list HF re-derived from other
    keys would be another model)."""
    _hy_v4()
    if not (DIRS["hy4"] / "config.json").is_file():
        pytest.skip(f"{DIRS['hy4']} is not on this host")
    ck = C.checkpoint(DIRS["hy4"])
    monkeypatch.setattr(H, "_hf_layer_types", lambda values: list(reversed(list(values))))
    with pytest.raises(  # allow-pytest.raises
        AssertionError, match="HF's config holds .* the checkpoint's text config"
    ):
        H.hf_config(ck)


# ---------------------------------------------------------------------------------------------------------------
# the loader and the recorder on the real checkpoints, at 1 layer (layer 0: dense, memory-mapped; seconds)
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture
def real(rotary_state, monkeypatch, request):
    """(hy_v4's modeling module, the checkpoint) with this process set to the family's directory, interleaved; the
    module's RoPE function is put back after the test."""
    M = _hy_v4()
    family = request.param
    if not (DIRS[family] / "config.json").is_file():
        pytest.skip(f"{DIRS[family]} is not on this host")
    monkeypatch.setattr(M, "apply_rotary_pos_emb", M.apply_rotary_pos_emb)
    monkeypatch.setenv(C.ROOT_ENV, str(DIRS[family]))
    monkeypatch.setenv(C.FAMILY_ENV, family)
    monkeypatch.setenv("HY4_ROPE_PAIRING", "interleaved")
    return M, C.checkpoint()


_TOKENS = torch.tensor([[120000, 1001, 2002, 3003, 4004]])


@pytest.mark.parametrize("real", ["hy4", "preview"], indirect=True)
def test_load_truncated_model_wiring(real):
    """What load_truncated_model applies to the model that records: the checkpoint's latent eps on q_a / kv_a, the
    family's rotation installed (fp32 for tencent/Hy4, the preview's BF16 one), the watch on its forward, the meta
    fields; tencent/Hy4 refuses the half-split pairing."""
    M, ck = real
    hy4 = ck.family == "hy4"
    model = H.load_truncated_model(DIRS[ck.family], 1)
    assert model.checkpoint_info is ck and model.rope_pairing == "interleaved"
    assert ck.latent_eps == (1e-5 if hy4 else 1e-6)
    for layer in model.layers:
        assert layer.self_attn.q_a_layernorm.variance_epsilon == ck.latent_eps
        assert layer.self_attn.kv_a_layernorm.variance_epsilon == ck.latent_eps
    want = H._apply_rotary_pos_emb_interleaved_fp32 if hy4 else H._apply_rotary_pos_emb_interleaved
    assert M.apply_rotary_pos_emb.rotation is want

    calls = H._HF_ROTARY.get("calls", 0)
    with torch.no_grad():
        model(input_ids=_TOKENS, use_cache=False)
    assert H._HF_ROTARY["calls"] - calls == 2  # layer 0's attention and its (full) indexer
    # the watch is on: another rotation installed after the load refuses the next forward; the same one does not
    H.set_hf_rope_pairing("interleaved", fp32=not hy4, module=M)
    with pytest.raises(  # allow-pytest.raises
        AssertionError, match="changed since this model was loaded"
    ), torch.no_grad():
        model(input_ids=_TOKENS, use_cache=False)
    H.set_hf_rope_pairing("interleaved", fp32=hy4, module=M)
    with torch.no_grad():
        model(input_ids=_TOKENS, use_cache=False)

    meta = H.model_meta(model)
    assert meta["model"] == ck.stamp() and meta["model"]["family"] == ck.family
    assert meta["latent_eps"] == ck.latent_eps and meta["index_key_eps"] == ck.index_key_eps
    recorder = meta["recorder"]
    assert recorder["class"].endswith("modeling_hy_v4.HYV4Model") and recorder["patches"]["latent_eps"] == ck.latent_eps
    rotation = "fp32, rounded once" if hy4 else "model dtype"
    assert recorder["patches"]["rope"] == {"pairing": "interleaved", "rotation": rotation}
    if hy4:
        assert recorder["summary"].endswith("patched to v5.24.0 hy_v4_vl in the pairing (fp32) and the latent eps")
        assert {"rope_parameters.mrope_section", "qk_norm"} <= set(recorder["config_dropped"])
        with pytest.raises(  # allow-pytest.raises
            AssertionError, match="rotates adjacent pairs: pairing 'half_split' refused"
        ):
            H.load_truncated_model(DIRS["hy4"], 1, pairing="half_split")
    else:
        assert recorder["summary"].endswith("hy_v4, RoPE patched to adjacent pairs (model-dtype rotation)")


@pytest.mark.parametrize("real", ["hy4", "preview"], indirect=True)
def test_record_golden_at_one_layer(real, tmp_path):
    """record_golden end to end at 1 layer into tmp_path: the meta names the model, both eps and the recorder and is
    read back through load_golden by this process (and refused by the other family's); the recorded k_pass is HF's
    RMSNorm of the recorded kv_a at the checkpoint's latent eps, bit for bit (the eps reached the recording)."""
    M, ck = real
    golden = H.record_golden(num_layers=1, seq_len=16, path=DIRS[ck.family], root=tmp_path)
    (file,) = tmp_path.glob("hy4_prefill_L1_S16_bfloat16_*.pt")
    assert golden["meta"]["file"] == str(file)
    back = H.load_golden(file)
    meta = back["meta"]
    assert meta["model"] == ck.stamp() and meta["latent_eps"] == ck.latent_eps
    assert meta["index_key_eps"] == ck.index_key_eps and meta["rope_pairing"] == "interleaved"
    assert meta["recorder"]["patches"]["latent_eps"] == ck.latent_eps
    other = "preview" if ck.family == "hy4" else "hy4"
    with pytest.raises(AssertionError, match="must change together"):  # allow-pytest.raises: a host check
        H.load_golden(file, _ck(other))

    rank = 512
    (weight,) = H.checkpoint_tensors(["model.layers.0.self_attn.kv_a_layernorm.weight"], DIRS[ck.family], None)
    rec = back["layers"][0]
    for eps in (1e-5, 1e-6):
        norm = M.HYV4RMSNorm(rank, eps=eps)
        norm.weight = torch.nn.Parameter(weight, requires_grad=False)
        with torch.no_grad():
            same = torch.equal(norm(rec["kv_a"][:, :rank]), rec["k_pass"])
        assert same == (eps == ck.latent_eps), (eps, ck.latent_eps)


@pytest.mark.parametrize("real", ["hy4"], indirect=True)
def test_recorder_refuses_vision_tokens(real, tmp_path, monkeypatch):
    """Both recorders refuse a prompt with one of tencent/Hy4's vision tokens before loading anything."""
    _, ck = real
    ids = torch.tensor([120000, 11, 22, ck.vision_token_ids[0], 33])
    with pytest.raises(ValueError, match="is a vision token of tencent/Hy4"):  # allow-pytest.raises: a host check
        H.record_decode_golden(ids, 1, 1, DIRS["hy4"], root=tmp_path)
    monkeypatch.setattr(H, "tokenize", lambda prompt, path=None, seq_len=None: ids)
    with pytest.raises(ValueError, match="is a vision token of tencent/Hy4"):  # allow-pytest.raises: a host check
        H.record_golden("x", 1, None, DIRS["hy4"], root=tmp_path)
    assert not list(tmp_path.iterdir())
