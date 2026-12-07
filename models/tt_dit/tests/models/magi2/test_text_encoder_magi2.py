# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 text encoder (Qwen3.5-27B, MAGI's hidden_states[-3]) against HF Qwen3_5TextModel.

Real config widths, random seeded weights, 6 layers instead of 64: the encoder keeps layers 0-3 (3 DeltaNet + 1 full
attention) and skips the last 2, as MAGI keeps 0-61 of 64. Its output is compared with the reference's
hidden_states[-3]; each kept layer is also logged (not asserted).

Galaxy: opens the (4, 8) mesh with FABRIC_1D_RING and runs on a (1, 8) submesh:
  pytest models/tt_dit/tests/models/magi2/test_text_encoder_magi2.py
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt.model_config import GDN_CONV1D_L1_SMALL_SIZE
from models.tt_dit.encoders.magi2.encoder_qwen35_magi2 import Qwen35TextEncoderMagi2
from models.tt_dit.tests.models.magi2.checks_magi2 import BF16_PCC, BF16_RMSE, check
from models.tt_dit.tests.models.magi2.reference_shim_text_magi2 import build_reference, write_checkpoint_config

NUM_LAYERS = 6
SKIP_LAYER = 2
SEQ_LEN = 512
# Person-approved bar (sosborne, 2026-11-30), vs the fp32 HF reference: the error compounds through the DeltaNet
# layers, and HF's own bf16 run is 0.99974 / 2.27 % from fp32 at this test's 4 layers (run 246725).
ENCODER_PCC = 0.9995
ENCODER_RMSE = 0.03


def _capture(module, method: str, mesh_device, dim: int) -> dict:
    """Wraps module.method to keep its first argument and result on host as [1, SEQ_LEN, dim]. TP activations are
    hidden-fractured (concat gives dim) or replicated (concat gives tp * dim; the first dim columns are one copy)."""
    fn = getattr(module, method)
    io = {}

    def host(t):
        full = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=-1))
        return full.reshape(-1, full.shape[-1])[:SEQ_LEN, :dim].unsqueeze(0)

    def wrapped(x, *args, **kwargs):
        io["in"] = host(x)
        y = fn(x, *args, **kwargs)
        io["out"] = host(y)
        return y

    setattr(module, method, wrapped)
    return io


@pytest.mark.timeout(1800)
@torch.no_grad()
@pytest.mark.parametrize(
    "device_params",
    # FABRIC_1D_RING: qwen36's ring collectives on the 1x8 row need its wrap-around link (run 246602: FABRIC_1D found
    # no route from D0 to D28).
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "l1_small_size": GDN_CONV1D_L1_SMALL_SIZE}],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(4, 8)], ids=["4x8"], indirect=True)
@pytest.mark.parametrize("tp", [8])
def test_text_encoder_magi2(mesh_device, tp, tmp_path, monkeypatch, reset_seeds, ensure_gc):
    # A 1x8 fabric does not come up on the Galaxy: open the full mesh, run qwen36 TP on one row.
    if tuple(mesh_device.shape) != (1, tp):
        mesh_device = mesh_device.create_submesh(ttnn.MeshShape(1, tp))

    # Named like the checkpoint so ModelArgs derives the same model name; holds config.json only.
    ckpt = write_checkpoint_config(tmp_path / "Qwen3.5-27B", NUM_LAYERS)
    monkeypatch.setenv("HF_MODEL", str(ckpt))

    ref_model = build_reference(ckpt, seed=0)
    torch.manual_seed(1)
    ids = torch.randint(0, ref_model.config.vocab_size, (1, SEQ_LEN))
    ref = ref_model(
        input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True, return_dict=True
    ).hidden_states
    hf_state_dict = {k: v.to(torch.bfloat16) for k, v in ref_model.state_dict().items()}

    encoder = Qwen35TextEncoderMagi2(
        mesh_device,
        skip_layer=SKIP_LAYER,
        max_seq_len=2 * SEQ_LEN,
        hf_state_dict=hf_state_dict,
        cache_dir=tmp_path / "weight_cache",
    )
    del hf_state_dict
    dim = ref_model.config.hidden_size
    layer0 = encoder.model.layers[0]
    gdn_io = _capture(layer0.attention, "forward_prefill", mesh_device, dim)
    mlp_io = _capture(layer0.feed_forward, "forward", mesh_device, dim)
    out, hidden_states = encoder.encode(ids, return_layers=True)

    mesh = "x".join(str(d) for d in mesh_device.shape)
    # Layer 0 step by step, each reference step run on the device's own input to it (diagnostic only).
    bars = dict(pcc=BF16_PCC, rmse=BF16_RMSE, asserted=False)
    ref_layer0 = ref_model.layers[0]
    emb = hidden_states[0].float()
    check("text_encoder_embedding", emb, ref[0], **bars)
    check("text_encoder_layer0_input_norm_alone", gdn_io["in"].float(), ref_layer0.input_layernorm(emb), **bars)
    ref_gdn = ref_layer0.linear_attn(gdn_io["in"].float())
    ref_gdn = ref_gdn[0] if isinstance(ref_gdn, tuple) else ref_gdn
    check("text_encoder_layer0_gdn_alone", gdn_io["out"].float(), ref_gdn, **bars)
    h = emb + gdn_io["out"].float()  # first residual add, in fp32 on host
    check("text_encoder_layer0_ff_norm_alone", mlp_io["in"].float(), ref_layer0.post_attention_layernorm(h), **bars)
    check("text_encoder_layer0_mlp_alone", mlp_io["out"].float(), ref_layer0.mlp(mlp_io["in"].float()), **bars)
    check("text_encoder_layer0_residual_adds", hidden_states[1].float(), h + mlp_io["out"].float(), **bars)

    # MAGI runs the encoder in bf16 on GPU: how far bf16 HF is from fp32 HF, and the device from bf16 HF.
    try:
        ref_bf16 = ref_model.to(torch.bfloat16)(
            input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True, return_dict=True
        ).hidden_states
    except Exception as e:  # CPU bf16 kernel gaps
        logger.warning(f"bf16 HF reference skipped: {type(e).__name__}: {e}")
        ref_bf16 = None
    del ref_model
    if ref_bf16 is not None:
        for i in range(1, len(hidden_states)):
            check(f"text_encoder_hf_bf16_vs_fp32_layer{i - 1}", ref_bf16[i].float(), ref[i], **bars)
        check("text_encoder_device_vs_hf_bf16_output", out.float(), ref_bf16[-(SKIP_LAYER + 1)].float(), **bars)

    for i, h in enumerate(hidden_states[1:]):
        check(f"text_encoder_layer{i}", h.float(), ref[i + 1], pcc=BF16_PCC, rmse=BF16_RMSE, asserted=False, mesh=mesh)
    check(
        "text_encoder_hidden_states[-3]",
        out.float(),
        ref[-(SKIP_LAYER + 1)],
        pcc=ENCODER_PCC,
        rmse=ENCODER_RMSE,
        mesh=mesh,
        seq_len=SEQ_LEN,
    )
