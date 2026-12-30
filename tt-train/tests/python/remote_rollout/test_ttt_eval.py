# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttt_eval helpers with the mesh and the sampler replaced; no device."""

from __future__ import annotations

from types import SimpleNamespace

from ttml.trainers.grpo_trainer.remote_rollout import ttt_eval


def test_generate_on_tt_passes_sampler_kwargs(monkeypatch, tmp_path):
    seen = {}

    class _Sampler:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def generate(self, prompts):
            return SimpleNamespace(completions=[[7]] * (2 * len(prompts)))

        def close(self):
            pass

    monkeypatch.setattr(ttt_eval, "TTTRolloutSampler", _Sampler)
    monkeypatch.setattr(ttt_eval, "stop_and_pad", lambda path: ([1], 0))
    monkeypatch.setattr(ttt_eval, "get_tt_metal_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(ttt_eval.ttnn, "open_mesh_device", lambda **kwargs: object())
    monkeypatch.setattr(ttt_eval.ttnn, "close_mesh_device", lambda mesh: None)
    completions = ttt_eval.generate_on_tt(
        "model",
        [[1], [2]],
        n_samples=2,
        max_new_tokens=4,
        temperature=1.0,
        max_batch_size=2,
        max_seq_len=8,
        mesh_shape=[1, 1],
        tools=["calculator"],
    )
    assert seen["tools"] == ["calculator"] and seen["completions_per_prompt"] == 2
    assert completions == [[[7], [7]], [[7], [7]]]


def test_score_sample_counts_only_a_single_answer_pair():
    assert ttt_eval.score_sample("<think>40</think><answer>56</answer>", "56")["correct_answer"]
    assert not ttt_eval.score_sample("so 7 * 8 = 56", "56")["correct_answer"]
    assert not ttt_eval.score_sample("<answer>50</answer><answer>56</answer>", "56")["correct_answer"]
