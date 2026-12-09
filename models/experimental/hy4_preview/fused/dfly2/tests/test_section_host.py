# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the draft section's host parts (fused/dfly2/section.py, control.py; spec hy4_specs/
dfly2_device_spec.md WP5): no device is opened, but run with TT_METAL_MOCK_CLUSTER_DESC_PATH (and HY4_MOCK=1) as every
pytest of this work (spec section 6).

  pack        control.latent_pack against the host model of the append's FP8 rows (fused/layer_attn/tests/
              host_fp8_rows.py store) in both modes (equal, but for "nearest" ties: one step away from zero, the
              append's half step + cut, where host_fp8_rows rounds them to even), the reader's flush of subnormals, latent_scale on k_pass only
  hooks       reference forward_layers(latents=, count=): None is the reference as it was, the hook's rows are the
              ones the store holds and the block's later rows read, count stops behind that many layers
  keys        control.trunc_sig / rope_cut / z_control(key_bits=) (spec section 10): the cut toward zero to 5
              significant bits for both signs, a value of <= 5 bits unchanged; the RoPE part only; key_bits None
              bit-equal to the control without the option, 5 equal to the plain control fed the cut rows by hand
  block       section.block_words: the BLOCK page's words (src 0 .. 7, NONE as 0xFFFFFFFF, start 8 .. 15)
  sites       Drafter.site_indices: a draft layer's attention site even, its MLP site odd, Z behind them, the
              backbone's 2 N + 1 skipped (the site chain's parity)
  kernels     the drop counter's change in sm_reader.cpp is inside SM_SOURCE_DROPS (the text without the define is
              the committed one); z_hub.cpp reads nothing but its transport words and x
"""

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.experimental.hy4_preview.fused.dfly2 import control as C
from models.experimental.hy4_preview.fused.dfly2 import section as SE
from models.experimental.hy4_preview.reference import dfly2 as D
from models.experimental.hy4_preview.reference.test_dfly2_host import small_model

FUSED = Path(__file__).resolve().parents[2]
BASE = "b3b467fd81b"  # the tree this package starts from


def rows(n=24, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(n, 576, generator=g) * scale
    r[:, :512] *= torch.exp(torch.randn(n, 4, generator=g)).repeat_interleave(128, dim=1)  # (blocks of other ranges)
    r[0, :64] *= 1e-5  # (a block with subnormal codes beside its large ones)
    return r


# ---------------------------------------------------------------------------------------------------------- pack
def host_store():
    """e4m3 and store of fused/layer_attn/tests/host_fp8_rows.py, taken from its text (the module itself imports the
    checkpoint harness at import, which needs a checkpoint directory: only the two functions are run here)."""
    import ast

    path = FUSED / "layer_attn" / "tests" / "host_fp8_rows.py"
    tree = ast.parse(path.read_text())
    keep = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ("e4m3", "store")]
    assert len(keep) == 2
    space = {"torch": torch}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), space)
    return SimpleNamespace(e4m3=space["e4m3"], store=space["store"])


def e4m3_step(a: torch.Tensor) -> torch.Tensor:
    a = a.abs().double()
    return torch.where(
        a < 2.0**-6, torch.full_like(a, 2.0**-9), 2.0 ** (torch.floor(torch.log2(a.clamp(min=2.0**-6))) - 3)
    )


def check_nearest(got: torch.Tensor, host: torch.Tensor, v: torch.Tensor) -> int:
    """``got`` (control.e4m3 "nearest" of v) against ``host`` (host_fp8_rows' e4m3 "nearest": ties to even): equal
    off the ties; on a tie (v exactly half way between two e4m3 values) one step AWAY from zero, as the append's
    half step + cut rounds (attn_append_compute.cpp calculate_e4m3_half_step). Returns the ties seen."""
    a = v.abs().double()
    step = e4m3_step(a)
    tie = (a / step - torch.floor(a / step)) == 0.5
    assert torch.equal(got[~tie], host[~tie])
    away = torch.sign(v[tie]).double() * ((torch.floor(a[tie] / step[tie]) + 1) * step[tie]).clamp(max=448.0)
    assert torch.equal(got[tie].double(), away)
    return int(tie.sum())


@pytest.mark.parametrize("mode", ["truncate", "nearest"])
def test_pack_is_the_append_host_model(mode):
    HF = host_store()
    r = rows()
    want = HF.store(r, "trunc" if mode == "truncate" else "nearest")
    got = C.latent_pack(mode, flush=False)(r)
    v = torch.linspace(-500, 500, 4001)  # (step 0.25: ties at 8.5, 9.5, .. and 17, 19, .. )
    if mode == "truncate":
        assert torch.equal(got, want)
        assert torch.equal(C.e4m3(v, mode), HF.e4m3(v, "trunc"))
        return
    # nearest: the RoPE part and the values off the ties as host_fp8_rows has them; a tie one step away from zero
    assert torch.equal(got[:, 512:], want[:, 512:])
    p = r[:, :512].to(torch.bfloat16).float().reshape(-1, 4, 128)
    scale = torch.pow(2.0, torch.ceil(torch.log2(p.abs().amax(-1, keepdim=True).clamp(min=1e-4) / 448.0)))
    q = p / scale
    ties = check_nearest((got[:, :512].reshape(-1, 4, 128) / scale), (want[:, :512].reshape(-1, 4, 128) / scale), q)
    assert ties > 0, "the rows hold ties (1 in 16 BF16 values)"
    assert check_nearest(C.e4m3(v, mode), HF.e4m3(v, "nearest"), v) > 0
    # the half-away rule itself on a few values (8.5 -> 9, 9.5 -> 10, -8.5 -> -9, 2^-9 * 1.5 -> 2^-9 * 2)
    probe = torch.tensor([8.5, 9.5, -8.5, 1.5 * 2.0**-9, 0.5 * 2.0**-9, 8.25, 447.0])
    want_p = torch.tensor([9.0, 10.0, -9.0, 2.0 * 2.0**-9, 2.0**-9, 8.0, 448.0])
    assert torch.equal(C.e4m3(probe, "nearest"), want_p)


def test_pack_flush_scale_rope():
    r = rows()
    packed = C.latent_pack("nearest")(r)
    plain = C.latent_pack("nearest", flush=False)(r)
    p = r[:, :512].to(torch.bfloat16).float().reshape(-1, 4, 128)
    scale = torch.pow(2.0, torch.ceil(torch.log2(p.abs().amax(-1, keepdim=True).clamp(min=1e-4) / 448.0)))
    code = (plain[:, :512].reshape(-1, 4, 128) / scale).abs()
    sub = (code > 0) & (code < 2.0**-6)
    assert bool(sub.any()), "the rows hold subnormal codes"
    assert bool((packed[:, :512].reshape(-1, 4, 128)[sub] == 0).all())
    assert torch.equal(packed[:, :512].reshape(-1, 4, 128)[~sub], plain[:, :512].reshape(-1, 4, 128)[~sub])
    assert torch.equal(packed[:, 512:], r[:, 512:].to(torch.bfloat16).float())
    # (every stored value within half a step of the BF16 input in nearest mode; truncation never away from zero)
    step = torch.where(
        code < 2.0**-6,
        torch.full_like(code, 2.0**-9),
        2.0 ** (torch.floor(torch.log2(code.clamp(min=2.0**-6))) - 3),
    )
    assert bool(((plain[:, :512].reshape(-1, 4, 128) - p).abs() <= 0.5 * step * scale * (1 + 1e-6)).all())
    t = C.latent_pack("truncate", flush=False)(r)
    assert bool((t[:, :512].abs() <= r[:, :512].to(torch.bfloat16).float().abs()).all())
    s = C.latent_pack("truncate", latent_scale=1.043, flush=False)(r)
    assert torch.allclose(s[:, :512], t[:, :512] * 1.043) and torch.equal(s[:, 512:], t[:, 512:])
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        C.latent_pack("nearest", latent_scale=1.043)


def packed_bytes(r: torch.Tensor, mode: str) -> torch.Tensor:
    """uint8 [n, 656]: rows [n, 576] packed as the append stores them (512 e4m3 codes, unflushed | 4 fp32
    power-of-two scales | 64 BF16 RoPE values), from latent_pack's own arithmetic."""
    p = r[:, :512].float().to(torch.bfloat16).float().reshape(-1, 4, 128)
    scale = torch.pow(2.0, torch.ceil(torch.log2(p.abs().amax(-1, keepdim=True).clamp(min=1e-4) / C.E4M3_MAX)))
    code = C.e4m3(p / scale, mode).reshape(-1, 512)
    fp8 = code.to(torch.float8_e4m3fn)
    assert torch.equal(fp8.float(), code), "an e4m3 value the fp8 type does not hold"
    parts = [
        fp8.view(torch.uint8),
        scale.reshape(-1, 4).float().contiguous().view(torch.uint8),
        r[:, 512:].float().to(torch.bfloat16).contiguous().view(torch.uint8),
    ]
    out = torch.cat(parts, dim=1)
    assert out.shape[1] == SE.ROW_BYTES
    return out


@pytest.mark.parametrize("mode, latent_scale", [("nearest", None), ("truncate", None), ("truncate", 1.043)])
def test_image_rows_is_the_pack(mode, latent_scale):
    """section.image_rows (store_rows' decode of the store's bytes, read through the mesh composer on the board)
    against control.latent_pack (the host control's rows): byte layout, chip / stripe row of a position, the
    reader's flush of subnormal codes, the scales, latent_scale on the latent values only, RoPE BF16."""
    from models.experimental.hy4_preview.fused.kv_store import frames as fr

    positions = [0, 1, 127, 128, 129, 4095, 4096, 4223, 5000, 8191, 8192, 2099, 2100, 16383]
    r = rows(len(positions), seed=3)
    chips, slots, R = fr.CHIPS, 3, 16384 // fr.CHIPS
    image = torch.zeros(chips, slots, R, SE.ROW_BYTES, dtype=torch.uint8)
    slot = 2
    packed = packed_bytes(r, mode)
    for k, p in enumerate(positions):
        image[fr.chip_of(p), slot, fr.stripe_row(p)] = packed[k]
    got = SE.image_rows(image, slot, positions, latent_scale)
    want = C.latent_pack(mode, latent_scale=latent_scale)(r)
    assert torch.equal(got, want)
    # another slot holds nothing; the order of the positions is the caller's
    assert not SE.image_rows(image, 1, positions).any()
    back = list(reversed(range(len(positions))))
    assert torch.equal(SE.image_rows(image, slot, [positions[k] for k in back], latent_scale), want[back])
    assert SE.image_rows(image, slot, []).shape == (0, 576)


# ---------------------------------------------------------------------------------------------------------- hooks
def block_inputs(model, anchor=12, width=4, seed=1):
    cfg = model.cfg
    g = torch.Generator().manual_seed(seed)
    latent = cfg.attention.kv_lora_rank + cfg.attention.qk_rope_head_dim
    stores = []
    for _ in range(cfg.num_layers):
        s = torch.full((anchor + width, latent), float("nan"))
        s[:anchor] = torch.randn(anchor, latent, generator=g)
        stores.append(s)
    picks = [torch.randperm(anchor, generator=g)[: cfg.target_index_topk] for _ in range(cfg.num_layers)]
    x = torch.randn(width, cfg.hidden_size, generator=g)
    positions = torch.arange(anchor, anchor + width)
    return x, positions, stores, D.block_indices(cfg, picks, anchor, width)


def test_forward_layers_hooks():
    model = small_model()
    x, positions, stores, indices = block_inputs(model)
    plain = [s.clone() for s in stores]
    z0 = model.forward_layers(x, positions, plain, indices)
    same = [s.clone() for s in stores]
    z1 = model.forward_layers(x, positions, same, indices, latents=lambda v: v)
    assert torch.equal(z0, z1) and all(torch.equal(a, b) for a, b in zip(plain, same))
    # a hook that changes the rows: the store holds the hook's rows and z moves
    hooked = [s.clone() for s in stores]
    rec = []
    q = lambda v: (v * 64).round() / 64
    z2 = model.forward_layers(x, positions, hooked, indices, latents=q, record=rec)
    for i, layer in enumerate(rec):
        assert torch.equal(hooked[i][positions], q(layer.latent)), i
    assert not torch.equal(z0, z2)
    # count: the first layer only, the final norm behind it
    one = [s.clone() for s in stores]
    rec1 = []
    z3 = model.forward_layers(x, positions, one, indices, count=1, record=rec1)
    assert len(rec1) == 1
    from models.experimental.hy4_preview.reference.attention import rms_norm

    assert torch.allclose(z3, rms_norm(rec1[0].x_out, model.final_norm, model.cfg.norm_eps))
    assert torch.isnan(one[1][positions]).all(), "a layer behind count wrote its store"


def test_z_control_rounds_x_and_z():
    model = small_model()
    x, positions, stores, indices = block_inputs(model)
    z = C.z_control(model, x, positions, [s.clone() for s in stores], indices)
    want = model.forward_layers(C.bf16(x), positions, [s.clone() for s in stores], indices)
    assert torch.equal(z, C.bf16(want))


# ---------------------------------------------------------------------------------------------------------- keys
def bits_of(t: torch.Tensor) -> torch.Tensor:
    return t.float().contiguous().view(torch.int32)


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-equal (NaN rows included)."""
    return a.shape == b.shape and torch.equal(bits_of(a), bits_of(b))


def sig_bits(v: torch.Tensor) -> torch.Tensor:
    """The significant bits of each normal fp32 value (0 for 0): 24 less the trailing zeros of its 24-bit mantissa."""
    u = bits_of(v).long() & 0x7FFFFFFF
    m = (u & 0x7FFFFF) | (1 << 23)
    tz, alive = torch.zeros_like(m), torch.ones_like(m, dtype=torch.bool)
    for b in range(24):
        alive &= ((m >> b) & 1) == 0
        tz += alive.long()
    return torch.where(u == 0, torch.zeros_like(m), 24 - tz)


def test_trunc_sig_toward_zero():
    g = torch.Generator().manual_seed(4)
    v = C.bf16(torch.randn(4096, generator=g) * torch.exp(3 * torch.randn(4096, generator=g)))
    v[:4] = torch.tensor([0.0, -0.0, 1.0, -1.0])
    t = C.trunc_sig(v, 5)
    assert (sig_bits(t) <= 5).all()
    nz = v != 0
    assert torch.equal(torch.sign(t[nz]), torch.sign(v[nz])) and (t.abs() <= v.abs()).all(), "not toward zero"
    # the largest 5-bit magnitude not above |v|: one step of the 5th bit more lies above |v|
    _, e = torch.frexp(v.double())
    step = torch.ldexp(torch.ones_like(v.double()), e - 5)
    assert ((t.abs().double() + step)[nz] > v.abs().double()[nz]).all()
    # toward zero for both signs: symmetric in the sign, up for negatives, down for positives
    assert torch.equal(C.trunc_sig(-v, 5), -t)
    neg = v < 0
    assert neg.any() and (t[neg] >= v[neg]).all() and (t[~neg] <= v[~neg]).all()
    assert (t[neg] > v[neg]).any() and (t[v > 0] < v[v > 0]).any()
    # a value with <= 5 significant bits is unchanged
    few = sig_bits(v) <= 5
    assert few.any() and (~few).any() and torch.equal(t[few], v[few])
    exact = torch.tensor([0.75, -0.75, 31.0, -31.0, -1.9375 * 2**-10, 2.0**-30])
    assert torch.equal(C.trunc_sig(exact, 5), exact)
    assert torch.equal(
        C.trunc_sig(torch.tensor([33.0, -33.0, 1.984375, -1.984375]), 5), torch.tensor([32.0, -32.0, 1.9375, -1.9375])
    )
    odd = C.trunc_sig(torch.tensor([float("inf"), -float("inf"), float("nan")]), 5)
    assert odd[0] == float("inf") and odd[1] == -float("inf") and torch.isnan(odd[2])


def test_rope_cut_touches_the_rope_part_only():
    r = C.latent_pack("nearest")(rows(seed=2))
    cut = C.rope_cut(r, 5)
    assert cut.dtype == r.dtype and same(cut[:, : C.LATENT], r[:, : C.LATENT])
    assert same(cut[:, C.LATENT :], C.trunc_sig(r[:, C.LATENT :], 5))
    assert not same(cut[:, C.LATENT :], r[:, C.LATENT :])
    # (the e4m3 latent part has <= 4 significant bits: a cut over the whole row would not move it either)
    assert same(C.trunc_sig(r[:, : C.LATENT], 5), r[:, : C.LATENT])
    assert same(C.rope_cut(cut, 5), cut)


def test_z_control_key_bits():
    model = small_model()
    x, positions, stores, indices = block_inputs(model)
    latent = model.cfg.attention.kv_lora_rank
    pack = C.bf16  # (the small model's rows: no FP8 pack; the RoPE part BF16 as the store holds it)
    cut = lambda t: C.rope_cut(t, 5, latent)
    # None: bit-equal to the control without the option; the caller's stores written as before
    s0, s1 = [s.clone() for s in stores], [s.clone() for s in stores]
    z0 = C.z_control(model, x, positions, s0, indices, pack)
    z1 = C.z_control(model, x, positions, s1, indices, pack, key_bits=None)
    assert same(z0, z1) and all(same(a, b) for a, b in zip(s0, s1))
    assert not same(s0[0], stores[0])
    # 5: the plain control fed the cut history rows and the pack followed by the cut; the caller's stores untouched
    s5, rec5, rech = [s.clone() for s in stores], [], []
    z5 = C.z_control(model, x, positions, s5, indices, pack, record=rec5, key_bits=5)
    assert all(same(a, b) for a, b in zip(s5, stores)), "key_bits wrote the caller's stores"
    hand = [cut(s) for s in stores]
    zh = C.z_control(model, x, positions, hand, indices, lambda v: cut(pack(v)), record=rech)
    assert same(z5, zh) and not same(z5, z0)
    for i, layer in enumerate(rech):
        assert same(hand[i][positions], cut(pack(layer.latent))), i
    # only the RoPE part moves: the history rows' latent part reaches the attention as it was, and keys whose RoPE
    # part already has <= 5 bits give the same z with and without the option
    hist = int(positions[0])  # (``hand`` holds the block's rows behind it now)
    for h, s in zip(hand, stores):
        assert same(h[:hist, :latent], s[:hist, :latent]) and not same(h[:hist, latent:], s[:hist, latent:])
    za = C.z_control(model, x, positions, [cut(s) for s in stores], indices, lambda v: cut(pack(v)))
    zb = C.z_control(model, x, positions, [cut(s) for s in stores], indices, lambda v: cut(pack(v)), key_bits=5)
    assert same(za, zb)
    # no pack (the fp32 reference's form): the cut on the rows as computed
    zn = C.z_control(model, x, positions, [s.clone() for s in stores], indices, None, key_bits=5)
    zm = C.z_control(model, x, positions, [cut(s) for s in stores], indices, cut)
    assert same(zn, zm)


# ---------------------------------------------------------------------------------------------------------- block
def test_block_words():
    w = SE.block_words([0, 0, 0, None, -1, 7, 2, 2], [40, 40, 40, 0, 0, 9, 3, 3])
    assert w[:8] == [0, 0, 0, SE.WORD_NONE, SE.WORD_NONE, 7, 2, 2] and w[8:] == [40, 40, 40, 0, 0, 9, 3, 3]
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        SE.block_words([8] + [None] * 7, [0] * 8)


# ---------------------------------------------------------------------------------------------------------- sites
def test_site_indices_keep_the_chain_parity():
    d = SE.Drafter.__new__(SE.Drafter)
    for n_layers, paired in ((78, (61, 65, 69, 73, 77)), (6, (1, 3, 5))):
        d.paired = paired
        idx = d.site_indices(n_layers)
        head = 2 * n_layers
        assert idx["attn"][0] == head + 2 and all(a % 2 == 0 for a in idx["attn"])
        assert all(m == a + 1 and m % 2 == 1 for a, m in zip(idx["attn"], idx["mlp"]))
        assert all(idx["attn"][i + 1] == idx["mlp"][i] + 1 for i in range(len(paired) - 1))
        assert idx["z"] == idx["mlp"][-1] + 1
        # (the chain: an MLP site's program brings the next entry; ihc_site set_chain's rule in layer_attn)
        chain_next = lambda index: index + 1 if index % 2 == 1 else None
        assert all(chain_next(idx["mlp"][i]) == idx["attn"][i + 1] for i in range(len(paired) - 1))


# ---------------------------------------------------------------------------------------------------------- kernels
def committed(path: Path):
    try:
        root = subprocess.run(
            ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        ).stdout.strip()
        rel = path.resolve().relative_to(root)
        return subprocess.run(
            ["git", "-C", root, "show", f"{BASE}:{rel}"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


DROPS_BLOCK = re.compile(r"#ifdef SM_SOURCE_DROPS\n.*?#else\n", re.S)


def test_drop_counter_change_is_inside_its_define():
    """sm_reader.cpp: the only change against the tree before this package is the SM_SOURCE_DROPS branch (an L1
    word -> a DRAM word): a build without the define (every backbone layer, and a draft layer without the counter)
    compiles the text it compiled."""
    path = FUSED / "sparse_mla" / "kernels" / "sm_reader.cpp"
    head = committed(path)
    if head is None:
        pytest.skip("no git checkout to compare with")
    now = path.read_text()
    assert len(DROPS_BLOCK.findall(now)) == 1 and len(DROPS_BLOCK.findall(head)) == 1
    assert DROPS_BLOCK.sub("", now) == DROPS_BLOCK.sub("", head)
    block = DROPS_BLOCK.findall(now)[0]
    assert "get_noc_addr_from_bank_id<true>(0, SM_SOURCE_DROPS)" in block and "tt_l1_ptr" not in block.split("\n", 1)[1]


def test_z_hub_kernel_words():
    text = (FUSED / "dfly2" / "kernels" / "z_hub.cpp").read_text()
    assert "wait_word(hy4l::W_X, 1, hy4l::ST_X)" in text and "take_word(hy4l::W_X, 1)" in text
    assert "W_GATHER" not in text and "W_S1" not in text, "Z's hub takes no list: no units, no merge"
