# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the draft section's host parts (fused/dfly2/section.py, control.py; spec hy4_specs/
dfly2_device_spec.md WP5): no device is opened, but run with TT_METAL_MOCK_CLUSTER_DESC_PATH (and HY4_MOCK=1) as every
pytest of this work (spec section 6).

  pack        control.latent_pack against the host model of the append's FP8 rows (fused/layer_attn/tests/
              host_fp8_rows.py store) in both modes, the reader's flush of subnormals, latent_scale on k_pass only
  hooks       reference forward_layers(latents=, count=): None is the reference as it was, the hook's rows are the
              ones the store holds and the block's later rows read, count stops behind that many layers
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


@pytest.mark.parametrize("mode", ["truncate", "nearest"])
def test_pack_is_the_append_host_model(mode):
    HF = host_store()
    r = rows()
    want = HF.store(r, "trunc" if mode == "truncate" else "nearest")
    got = C.latent_pack(mode, flush=False)(r)
    assert torch.equal(got, want)
    for v in torch.linspace(-500, 500, 4001)[None]:
        assert torch.equal(C.e4m3(v, mode), HF.e4m3(v, "trunc" if mode == "truncate" else "nearest"))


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
