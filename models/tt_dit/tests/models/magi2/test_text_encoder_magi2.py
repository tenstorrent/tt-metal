# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 text encoder (Qwen3.5-27B, MAGI's hidden_states[-3]) against HF Qwen3_5TextModel.

test_text_encoder_magi2: real config widths, random seeded weights, 6 layers instead of 64: the encoder keeps layers
0-3 (3 DeltaNet + 1 full attention) and skips the last 2, as MAGI keeps 0-61 of 64. Its output is compared with the
reference's hidden_states[-3].

test_text_encoder_real_weights (opt-in, MAGI2_FULL_SIZE=1: loads the 27B model on the host): the pipeline's prompt
and negative-prompt features against the reference `qwen35.Qwen35TextEncoder.encode` path run with HF on CPU in bf16.

Galaxy: opens the (4, 8) mesh with FABRIC_1D_RING and runs on a (1, 8) submesh:
  pytest models/tt_dit/tests/models/magi2/test_text_encoder_magi2.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.model_config import GDN_CONV1D_L1_SMALL_SIZE
from models.tt_dit.encoders.magi2.encoder_qwen35_magi2 import Qwen35TextEncoderMagi2
from models.tt_dit.tests.models.magi2.reference_shim_text_magi2 import build_reference, write_checkpoint_config
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH, PROMPT, checkpoint_dir
from models.tt_dit.utils.check import assert_quality

NUM_LAYERS = 6
SKIP_LAYER = 2
SEQ_LEN = 512
# Person-approved bar, vs the fp32 HF reference: the error compounds through the DeltaNet layers, and HF's own bf16
# run is 0.99974 / 2.27 % from fp32 at this test's 4 layers.
ENCODER_PCC = 0.9995
ENCODER_RMSE = 0.03


@pytest.mark.timeout(1800)
@torch.no_grad()
@pytest.mark.parametrize(
    "device_params",
    # FABRIC_1D_RING: qwen36's ring collectives on the 1x8 row need its wrap-around link.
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
    del ref_model

    encoder = Qwen35TextEncoderMagi2(
        mesh_device,
        skip_layer=SKIP_LAYER,
        max_seq_len=2 * SEQ_LEN,
        hf_state_dict=hf_state_dict,
        cache_dir=tmp_path / "weight_cache",
    )
    del hf_state_dict
    out = encoder.encode(ids)
    expected = ref[-(SKIP_LAYER + 1)]
    assert out.shape == expected.shape
    assert_quality(expected, out.float(), pcc=ENCODER_PCC, relative_rmse=ENCODER_RMSE)


@pytest.mark.skipif(os.environ.get("MAGI2_FULL_SIZE") != "1", reason="set MAGI2_FULL_SIZE=1 (27B model on the host)")
@MESH
@pytest.mark.timeout(900)
@torch.no_grad()
def test_text_encoder_real_weights(mesh_device):
    from transformers import Qwen3_5TextModel

    from models.tt_dit.pipelines.magi2.pipeline_magi2 import NEGATIVE_PROMPT, Magi2Pipeline

    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    prompts = [PROMPT, NEGATIVE_PROMPT]
    features = pipe.encode_prompts(prompts)
    tok = pipe._tokenizer()
    model = Qwen3_5TextModel.from_pretrained(pipe.text_encoder_dir, torch_dtype=torch.bfloat16).eval()
    for prompt, feat in zip(prompts, features):
        inputs = tok([prompt], return_tensors="pt", padding="longest", max_length=7000, truncation=True)
        hidden = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                       output_hidden_states=True, return_dict=True).hidden_states  # fmt: skip
        expected = hidden[-(SKIP_LAYER + 1)][0].float()
        assert_quality(expected, feat.float().reshape(expected.shape), pcc=0.99)
