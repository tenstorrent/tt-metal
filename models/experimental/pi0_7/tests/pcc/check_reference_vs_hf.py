# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU check: our pi0.7 reference backbone and vision projector against HF Gemma3-4B.

    HF_MODEL=/path/to/gemma-3-4b-it python models/experimental/pi0_7/tests/pcc/check_reference_vs_hf.py
"""
import os

import torch

from models.experimental.pi0_7.reference.torch_pi07 import Pi07Config, Pi07Reference, load_gemma3_weights


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def main():
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

    path = os.environ["HF_MODEL"]
    hf = Gemma3ForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok(
        "Task: pick up the red cup and place it on the plate. Speed: 5. Quality: 4.", return_tensors="pt"
    ).input_ids

    ref = Pi07Reference(Pi07Config(), load_gemma3_weights(path))

    # 1) text backbone, causal prompt
    with torch.no_grad():
        want = hf.model.language_model(input_ids=ids).last_hidden_state
    emb = torch.nn.functional.embedding(ids, ref.w["lm.embed_tokens.weight"]) * ref.cfg.width**0.5
    pad = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        _, x = ref.prefix_forward(emb, pad, pad)
    got = hf.model.language_model.norm(x)
    print(f"text backbone ({ids.shape[1]} tok): PCC {pcc(got, want):.6f}  max|d| {(got - want).abs().max():.3e}")

    # 2) vision + projector at native 896 px
    img = torch.rand(1, 3, 896, 896) * 2 - 1
    with torch.no_grad():
        want = hf.model.get_image_features(pixel_values=img)
        want = want.pooler_output if hasattr(want, "pooler_output") else want
        ref896 = Pi07Reference(Pi07Config(image_size=896), {})
        ref896.w = ref.w
        got = ref896.embed_images(img[:, None])
    print(f"vision+projector (896): PCC {pcc(got, want.reshape(got.shape)):.6f}")


if __name__ == "__main__":
    main()
