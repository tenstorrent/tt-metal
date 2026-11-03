# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.parametrize("scale", [1.0, 0.01, 0.0001])
@pytest.mark.parametrize("scenario", ["separated", "near_tie", "negative"])
def test_top16_candidate_coverage_and_refinement(scale, scenario):
    torch.manual_seed(33)

    logits = torch.randn(32, 512, dtype=torch.float32) * scale

    if scenario == "separated":
        logits[:, :10] += 10.0 * scale

    elif scenario == "near_tie":
        logits[:, :16] = torch.arange(16, 0, -1, dtype=torch.float32) * scale * 0.0001

    elif scenario == "negative":
        logits = -logits.abs()

    reference = torch.topk(logits, k=10, dim=-1).indices

    bf16_logits = logits.to(torch.bfloat16).float()
    candidates = torch.topk(bf16_logits, k=16, dim=-1).indices

    candidate_scores = torch.gather(logits, -1, candidates)
    cutoff = candidate_scores[:, 9:10]

    centered = (candidate_scores - cutoff).to(torch.bfloat16).float()
    positions = torch.topk(centered, k=10, dim=-1).indices
    refined = torch.gather(candidates, -1, positions)

    coverage = torch.tensor(
        [set(reference[i].tolist()).issubset(set(candidates[i].tolist())) for i in range(logits.shape[0])]
    )

    agreement = torch.tensor([set(reference[i].tolist()) == set(refined[i].tolist()) for i in range(logits.shape[0])])

    print(
        f"scale={scale}, scenario={scenario}, "
        f"candidate_coverage={coverage.float().mean():.3f}, "
        f"refined_agreement={agreement.float().mean():.3f}"
    )

    assert coverage.float().mean() >= 0.5
    assert agreement.float().mean() >= 0.5
