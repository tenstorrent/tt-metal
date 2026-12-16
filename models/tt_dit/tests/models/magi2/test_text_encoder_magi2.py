# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 text encoder (Qwen3.5-27B, MAGI's hidden_states[-3]) against HF Qwen3_5TextModel. The real-weight test is
opt-in (MAGI2_FULL_SIZE=1).
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.model_config import GDN_CONV1D_L1_SMALL_SIZE
from models.tt_dit.encoders.magi2.encoder_qwen35_magi2 import Qwen35TextEncoderMagi2
from models.tt_dit.tests.models.magi2.common import FULL_SIZE, checkpoint_dir
from models.tt_dit.tests.models.magi2.reference_shim_text_magi2 import build_reference, write_checkpoint_config
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH, PROMPT
from models.tt_dit.utils.check import assert_quality

NUM_LAYERS = 6
SKIP_LAYER = 2
SEQ_LEN = 512
# A prompt the encoder pads to SEQ_LEN's bucket: its tokens' outputs must not see the padding.
SHORT_LEN = 300
# vs the fp32 HF reference: the error compounds through the DeltaNet layers (HF's own bf16 run is as far off).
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
@pytest.mark.parametrize("rows", [1, 4], ids=["1xtp", "4xtp"])  # one row, or rows holding replicas (the pipeline's)
def test_text_encoder_magi2(mesh_device, rows, tp, tmp_path, monkeypatch, reset_seeds, ensure_gc):
    # A 1x8 fabric does not come up on the Galaxy: open the full mesh, run qwen36 TP on one row of it.
    if tuple(mesh_device.shape) != (rows, tp):
        mesh_device = mesh_device.create_submesh(ttnn.MeshShape(rows, tp))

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

    # A shorter prompt in the same bucket: right-padded with token 0 instead of ids[SHORT_LEN:], so matching the
    # causal reference's first SHORT_LEN rows shows the padding leaves the real tokens unchanged. It must compile
    # nothing new, and nothing carries over between encodes (no state).
    entries = mesh_device.num_program_cache_entries()
    short = encoder.encode(ids[:, :SHORT_LEN])
    assert mesh_device.num_program_cache_entries() == entries, "a prompt in a compiled bucket recompiled"
    assert short.shape == expected[:, :SHORT_LEN].shape
    assert_quality(expected[:, :SHORT_LEN], short.float(), pcc=ENCODER_PCC, relative_rmse=ENCODER_RMSE)
    assert_quality(out[:, :SHORT_LEN].float(), short.float(), pcc=0.99999)
    assert torch.equal(encoder.encode(ids), out), "encoding a prompt again changed its output"


@FULL_SIZE  # the 27B model on the host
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
