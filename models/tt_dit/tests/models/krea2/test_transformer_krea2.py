# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Krea-2 DiT modules vs the fp32 CPU reference (models/tt_dit/reference/krea2/mmdit.py) at the
production size 2048 x 2048 (512 text + 16384 image tokens), on a BH Galaxy (4, 8): TP 4 on mesh
axis 0, SP 8 on mesh axis 1.

- test_block_krea2: one SingleStreamBlock (block 0 of the real checkpoint when KREA2_WEIGHTS is
  set, else random), with the real time vector (tmlp, tproj) at t = 0.75. Both matmul fidelities
  are measured; the module default is asserted.
- test_transformer_krea2: the DiT with its first 2 blocks, embeddings and last layer (text fusion
  excluded: its output is the input here), velocity on the image rows.

The reference runs in fp32 from the bf16 checkpoint; its attention runs one kv head and a block
of query rows at a time so the score matrix stays small (same math).
"""

from __future__ import annotations

import os
import time

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn

from ....models.transformers.krea2.transformer_krea2 import NUM_MODULATIONS, KreaTransformer, KreaTransformerBlock
from ....models.transformers.krea2.transformer_krea2 import _device_major as device_major
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....reference.krea2 import mmdit
from ....utils import tensor
from ....utils.test import ring_params

WEIGHTS = os.environ.get("KREA2_WEIGHTS")
HIDDEN = 6144
HEADS = 48
KV_HEADS = 12
TEXT_LEN = 512
GRID = 128  # 2048 px / VAE 8 / patch 2
IMAGE_LEN = GRID * GRID
VALID_TEXT = 300
T = 0.75

CONFIG = mmdit.SingleMMDiTConfig(
    features=HIDDEN, tdim=256, txtdim=2560, heads=HEADS, kvheads=KV_HEADS, multiplier=4, layers=28, patch=2,
    channels=16, txtheads=20, txtkvheads=20, txtlayers=12,
)  # fmt: skip

BARS = {ttnn.MathFidelity.HiFi2: (0.9999, 0.01), ttnn.MathFidelity.HiFi4: (0.9999, 0.01)}

MESH_PARAMS = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology"),
    [pytest.param((4, 8), 1, 0, 2, ring_params, ttnn.Topology.Ring, id="bh_galaxy_sp8tp4")],
    indirect=["mesh_device", "device_params"],
)


def _chunked_attention(q, k, v, mask=None, scale=None, gqa=False):
    """mmdit.attention with the key mask, one kv head and 4096 query rows at a time."""
    group = q.shape[1] // k.shape[1]
    key_mask = None if mask is None else mask.any(dim=-2, keepdim=True)
    out = torch.empty(q.shape[0], q.shape[1], q.shape[2], v.shape[3], dtype=q.dtype)
    for h in range(k.shape[1]):
        heads = slice(h * group, (h + 1) * group)
        for start in range(0, q.shape[2], 4096):
            rows = slice(start, start + 4096)
            out[:, heads, rows] = F.scaled_dot_product_attention(
                q[:, heads, rows], k[:, h : h + 1], v[:, h : h + 1], attn_mask=key_mask, scale=scale, enable_gqa=True
            )
    return out.permute(0, 2, 1, 3).reshape(q.shape[0], q.shape[2], -1)


@pytest.fixture(autouse=True)
def _patch_reference_attention(monkeypatch):
    monkeypatch.setattr(mmdit, "attention", _chunked_attention)


def _load(prefixes: tuple[str, ...]) -> dict[str, torch.Tensor] | None:
    if not WEIGHTS:
        return None
    from safetensors import safe_open

    out = {}
    with safe_open(os.path.join(WEIGHTS, "turbo.safetensors"), framework="pt") as f:
        for key in f.keys():
            if key.startswith(prefixes):
                out[key] = f.get_tensor(key)
    return out


def _randomize(module: torch.nn.Module) -> None:
    # The reference initializes norm scales and modulation biases to zero; give them some spread.
    torch.manual_seed(0)
    for name, p in module.named_parameters():
        with torch.no_grad():
            if name.endswith(("scale", "lin")):
                p.normal_(0.0, 0.1)


def _metrics(ref: torch.Tensor, out: torch.Tensor) -> tuple[float, float]:
    a, b = ref.flatten().double(), out.flatten().double()
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    return pcc, ((a - b).square().mean().sqrt() / a.std()).item()


def _record(results: list, case: str, ref: torch.Tensor, out: torch.Tensor, bar: tuple[float, float], asserted: bool):
    pcc, rmse_std = _metrics(ref, out)
    ok = pcc >= bar[0] and rmse_std <= bar[1]
    logger.info(
        f"METRIC case={case} pcc={pcc:.6f} rmse_std={rmse_std:.6f} bar_pcc={bar[0]} bar_rmse_std={bar[1]} "
        f"pass={ok} asserted={asserted}"
    )
    if asserted:
        results.append((case, ok))


def _parallel(mesh_device, sp_axis: int, tp_axis: int) -> DiTParallelConfig:
    shape = tuple(mesh_device.shape)
    return DiTParallelConfig(
        cfg_parallel=ParallelFactor(factor=1, mesh_axis=0),
        tensor_parallel=ParallelFactor(factor=shape[tp_axis], mesh_axis=tp_axis),
        sequence_parallel=ParallelFactor(factor=shape[sp_axis], mesh_axis=sp_axis),
    )


def _time_ms(fn, mesh_device, iters: int = 3) -> float:
    fn()
    ttnn.synchronize_device(mesh_device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    ttnn.synchronize_device(mesh_device)
    return (time.perf_counter() - start) * 1e3 / iters


def _key_mask(valid_text: int) -> torch.Tensor:
    m = torch.ones(1, TEXT_LEN + IMAGE_LEN, dtype=torch.bool)
    m[:, valid_text:TEXT_LEN] = False
    return m


@pytest.mark.timeout(900)
@MESH_PARAMS
def test_block_krea2(mesh_device, sp_axis, tp_axis, num_links, device_params, topology) -> None:
    parallel_config = _parallel(mesh_device, sp_axis, tp_axis)
    tp = parallel_config.tensor_parallel.factor
    ccl_manager = CCLManager(mesh_device, num_links=num_links, topology=topology)

    sd = _load(("blocks.0.", "tmlp.", "tproj."))
    ref_block = mmdit.SingleStreamBlock(HIDDEN, HEADS, 4, False, KV_HEADS)
    tmlp = torch.nn.Sequential(torch.nn.Linear(256, HIDDEN), torch.nn.GELU("tanh"), torch.nn.Linear(HIDDEN, HIDDEN))
    tproj = torch.nn.Sequential(torch.nn.GELU("tanh"), torch.nn.Linear(HIDDEN, 6 * HIDDEN))
    if sd is not None:
        ref_block.load_state_dict({k[len("blocks.0.") :]: v for k, v in sd.items() if k.startswith("blocks.0.")})
        tmlp.load_state_dict({k[len("tmlp.") :]: v for k, v in sd.items() if k.startswith("tmlp.")})
        tproj.load_state_dict({k[len("tproj.") :]: v for k, v in sd.items() if k.startswith("tproj.")})
        logger.info("real weights: block 0, tmlp, tproj")
    else:
        _randomize(ref_block)
        logger.info("random weights")
    # The reference model runs in bf16: round the weights, compute in fp32.
    ref_block = ref_block.bfloat16().float()
    block_state = {k: v.bfloat16() for k, v in ref_block.state_dict().items()}

    torch.manual_seed(1)
    seq = TEXT_LEN + IMAGE_LEN
    x = torch.randn(1, seq, HIDDEN)
    x[..., torch.randperm(HIDDEN)[:8]] *= 20  # a few large-magnitude channels, as in DiT residuals
    x = x.bfloat16().float()
    with torch.no_grad():
        temb = mmdit.temb(torch.tensor([T]), 256, dtype=torch.bfloat16).float()
        tvec = tproj.bfloat16().float()(tmlp.bfloat16().float()(temb)).bfloat16().float()  # [1, 1, 6 * HIDDEN]
    pos = KreaTransformer.positions(TEXT_LEN, GRID, GRID)
    freqs = mmdit.PositionalEncoding(HIDDEN, [32, 48, 48], theta=1e3)(pos[None].double())
    key_mask = _key_mask(VALID_TEXT)

    start = time.perf_counter()
    with torch.no_grad():
        ref = ref_block(x, tvec, freqs, key_mask[:, None, None, :])
    logger.info(f"CPU reference block: {time.perf_counter() - start:.1f} s")

    order = KreaTransformer.token_order(VALID_TEXT, TEXT_LEN, IMAGE_LEN)
    logical_n = VALID_TEXT + IMAGE_LEN
    act_axes = [None, sp_axis, tp_axis]
    tt_x = tensor.from_torch(x[:, order], device=mesh_device, mesh_axes=act_axes)
    tvec_dev = device_major(tvec.reshape(-1), [HIDDEN] * NUM_MODULATIONS, tp).reshape(1, 1, -1)
    tt_tvec = tensor.from_torch(tvec_dev, device=mesh_device, mesh_axes=[None, None, tp_axis])
    cos, sin = KreaTransformer.rope_tables(pos[order])
    tt_cos = tensor.from_torch(cos, device=mesh_device, mesh_axes=[None, None, sp_axis, None])
    tt_sin = tensor.from_torch(sin, device=mesh_device, mesh_axes=[None, None, sp_axis, None])

    results = []
    for fidelity in (ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4):
        block = KreaTransformerBlock(
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            matmul_fidelity=fidelity,
        )
        block.load_torch_state_dict(block_state)

        def run():
            return block(tt_x, tvec=tt_tvec, cos=tt_cos, sin=tt_sin, logical_n=logical_n)

        out = tensor.to_torch(run(), mesh_axes=act_axes)
        out_ref_order = torch.empty_like(out)
        out_ref_order[:, order] = out
        valid = key_mask[0]
        asserted = fidelity == ttnn.MathFidelity.HiFi2
        _record(results, f"block_{fidelity.name}", ref[:, valid], out_ref_order[:, valid].float(), BARS[fidelity], asserted)
        logger.info(f"TIMING case=block_{fidelity.name} ms={_time_ms(run, mesh_device):.2f}")
        del block

    failed = [c for c, ok in results if not ok]
    assert not failed, f"below bar: {failed}"


def _reference_dit(model: mmdit.SingleStreamDiT, img, context, t, pos, mask):
    """SingleStreamDiT.forward after the text fusion (context is the fusion output)."""
    img = model.first(img)
    t = model.tmlp(mmdit.temb(t, model.config.tdim, dtype=img.dtype))
    tvec = model.tproj(t)
    context = model.txtmlp(context)
    txtlen, imglen = context.shape[1], img.shape[1]
    combined = torch.cat((context, img), dim=1)
    freqs = model.posemb(pos)
    for block in model.blocks:
        combined = block(combined, tvec, freqs, mask[:, None, None, :])
    return model.last(combined, t)[:, txtlen : txtlen + imglen]


@pytest.mark.timeout(900)
@MESH_PARAMS
@pytest.mark.parametrize("num_layers", [2])
def test_transformer_krea2(mesh_device, sp_axis, tp_axis, num_links, device_params, topology, num_layers) -> None:
    parallel_config = _parallel(mesh_device, sp_axis, tp_axis)
    ccl_manager = CCLManager(mesh_device, num_links=num_links, topology=topology)

    config = mmdit.SingleMMDiTConfig(**{**CONFIG.__dict__, "layers": num_layers})
    ref_model = mmdit.SingleStreamDiT(config)
    keep = tuple(f"blocks.{i}." for i in range(num_layers)) + ("first.", "tmlp.", "tproj.", "txtmlp.", "last.")
    sd = _load(keep)
    if sd is not None:
        missing, unexpected = ref_model.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith("txtfusion.") for k in missing), (missing, unexpected)
        logger.info(f"real weights: {num_layers} blocks + embeddings")
    else:
        _randomize(ref_model)
        logger.info("random weights")
    ref_model = ref_model.bfloat16().float().eval()
    state = {k: v.bfloat16() for k, v in ref_model.state_dict().items() if not k.startswith("txtfusion.")}

    torch.manual_seed(2)
    img = torch.randn(1, IMAGE_LEN, 64).bfloat16().float()  # patchified noise latent
    context = torch.randn(1, TEXT_LEN, 2560).bfloat16().float()  # stand-in for the text fusion output
    pos = KreaTransformer.positions(TEXT_LEN, GRID, GRID)
    key_mask = _key_mask(VALID_TEXT)

    start = time.perf_counter()
    with torch.no_grad():
        ref = _reference_dit(ref_model, img, context, torch.tensor([T]), pos[None].double(), key_mask)
    logger.info(f"CPU reference ({num_layers} layers): {time.perf_counter() - start:.1f} s")

    model = KreaTransformer(
        num_layers=num_layers, mesh_device=mesh_device, ccl_manager=ccl_manager, parallel_config=parallel_config
    )
    model.load_torch_state_dict(state)

    replicated = [None, None, None]
    tt_context = tensor.from_torch(context, device=mesh_device, mesh_axes=replicated)
    tt_txt = model.place_text(model.embed_context(tt_context), valid_text=VALID_TEXT, image_len=IMAGE_LEN)
    tt_img = model.place_image(img, valid_text=VALID_TEXT, text_len=TEXT_LEN)
    tt_mask = model.image_mask(valid_text=VALID_TEXT, text_len=TEXT_LEN, image_len=IMAGE_LEN)
    tt_temb = tensor.from_torch(KreaTransformer.timestep_embedding(T), device=mesh_device, mesh_axes=replicated)
    tt_cos, tt_sin = model.place_rope(pos, valid_text=VALID_TEXT, text_len=TEXT_LEN)

    def run():
        return model(
            img=tt_img, txt=tt_txt, image_mask=tt_mask, temb=tt_temb, cos=tt_cos, sin=tt_sin,
            logical_n=VALID_TEXT + IMAGE_LEN,
        )  # fmt: skip

    out = tensor.to_torch(run(), mesh_axes=[None, sp_axis, None])
    velocity = out[:, VALID_TEXT : VALID_TEXT + IMAGE_LEN].float()

    results = []
    _record(results, f"dit_{num_layers}layers", ref, velocity, (0.9999, 0.01), True)
    logger.info(f"TIMING case=dit_{num_layers}layers ms={_time_ms(run, mesh_device):.2f}")
    failed = [c for c, ok in results if not ok]
    assert not failed, f"below bar: {failed}"
