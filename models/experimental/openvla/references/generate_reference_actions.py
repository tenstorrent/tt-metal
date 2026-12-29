# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Reference action tokens for tests/test_openvla_accuracy.py::test_predict_action_tokens.

Runs the Hugging Face OpenVLA model greedily on the test's solid-color images in bfloat16 on CPU and writes
tests/reference_actions.json: for each case, the action tokens and, at every step, the action tokens whose logit is
within LOGIT_TOLERANCE of the best, best first. Run it in OpenVLA's pinned environment (transformers 4.40.1, timm
0.9.10, tokenizers 0.19.1, torch 2.2.2) on a snapshot of openvla/openvla-7b revision 47a0ec7f. One case takes 8 to 25
minutes.

    python generate_reference_actions.py <path to the openvla-7b snapshot>
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForVision2Seq, AutoTokenizer

OUTPUT = Path(__file__).resolve().parent.parent / "tests" / "reference_actions.json"
# The bfloat16 CPU logits depend on the thread count and the CPU, enough to change near-ties
NUM_THREADS = 6
# Proposed tolerance: above the largest gap below HF's best seen on an N150 (5.5)
LOGIT_TOLERANCE = 6.0
ACTION_TOKENS = range(31744, 32000)

# The two blue cases have the same reference tokens, so they are not next to each other: stale output would pass
CASES = {
    "blue_put_cup": {"rgb": (40, 90, 200), "instruction": "put the cup on the plate"},
    "orange_red_block": {"rgb": (255, 100, 50), "instruction": "pick up the red block"},
    # 288 positions: the prompt fills 9 KV-cache blocks exactly, so every decode step writes past them
    "blue_cup_spoon": {
        "rgb": (40, 90, 200),
        "instruction": "put the red cup on the left side of the big plate next to the spoon",
    },
    # HF clearly closes the gripper here: no other gripper token is within the tolerance
    "gray_grab_cup": {"rgb": (128, 128, 128), "instruction": "grab the cup"},
}


def accepted_tokens(logits):
    """Action tokens within LOGIT_TOLERANCE of the best logit, best first."""
    order = logits.argsort(descending=True, stable=True).tolist()
    return [t for t in order if t in ACTION_TOKENS and logits.max() - logits[t] <= LOGIT_TOLERANCE]


def normalize_image(image):
    """The test's preprocessing: DINOv2 then SigLIP normalization, stacked on channels."""
    dinov2_mean = torch.tensor([0.484375, 0.455078125, 0.40625]).view(3, 1, 1)
    dinov2_std = torch.tensor([0.228515625, 0.2236328125, 0.224609375]).view(3, 1, 1)
    return torch.cat([(image - dinov2_mean) / dinov2_std, (image - 0.5) / 0.5]).unsqueeze(0)


def main(snapshot):
    torch.set_num_threads(NUM_THREADS)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = AutoModelForVision2Seq.from_pretrained(
        snapshot, torch_dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True
    ).eval()
    references = {}
    with torch.no_grad():
        for name, case in CASES.items():
            prompt = f"In: What action should the robot take to {case['instruction']}?\nOut:"
            input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
            input_ids = torch.cat([input_ids, torch.tensor([[29871]])], dim=1)
            image = (torch.tensor(case["rgb"], dtype=torch.float32) / 255).view(3, 1, 1).expand(3, 224, 224)
            output = model.generate(
                input_ids,
                pixel_values=normalize_image(image).to(torch.bfloat16),
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=7,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
            references[name] = {
                **case,
                "tokens": output.sequences[0, -7:].tolist(),
                "accepted": [accepted_tokens(scores[0].float()) for scores in output.scores],
            }
            print(f"{name}: {references[name]}", flush=True)
    # One line per field
    cases = [
        f'  "{name}": {{\n' + ",\n".join(f'    "{k}": {json.dumps(v)}' for k, v in case.items()) + "\n  }"
        for name, case in references.items()
    ]
    OUTPUT.write_text("{\n" + ",\n".join(cases) + "\n}\n")


if __name__ == "__main__":
    main(sys.argv[1])
