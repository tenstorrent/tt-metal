# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.prediction_cache import ReferenceTop1, score_projections


class _Reference:
    def __init__(self):
        self.calls = 0
        self.head = torch.eye(3, dtype=torch.bfloat16)

    def head_weights(self):
        return None, None, self.head

    def logits(self, hidden):
        self.calls += 1
        return hidden.float() @ self.head.float().T


def test_reference_labels_preserve_ties_margin_and_live_device_errors(tmp_path, expect_error):
    ref = _Reference()
    # A tie, a gap of exactly one, a low-margin prediction and a wide gap.
    x = torch.tensor([[7.0, 7.0, 1.0], [5.0, 6.0, 4.0], [0.0, 0.5, 0.0], [0.0, 0.0, 4.0]])
    ids = (torch.tensor([2, 0]), torch.tensor([3, 1]))

    def score(device, cache, capture=None):
        return score_projections(ref, x, 2560, [(i, device[i]) for i in ids], labels=cache, capture=capture)

    labels = ReferenceTop1(tmp_path, ref)
    cold = score(x, labels)
    assert cold == dict(rows=4, top1_matches=4, eligible=2, matched=2, largest_flip=None)
    assert ref.calls == 2
    actual = x.roll(1, dims=1)
    warm = score(actual, ReferenceTop1(tmp_path, ref))
    assert ref.calls == 2
    assert warm == score(actual, None)
    assert warm["matched"] == 0 and warm["largest_flip"] == {"position": 2563, "gap": 4.0}
    assert len(list(tmp_path.iterdir())) == 2
    saved = tmp_path / "choices.safetensors"
    calls = ref.calls
    assert warm == score(actual, labels, capture=saved)
    assert ref.calls == calls
    result = load_file(saved)
    assert result["pred"].tolist() == actual.argmax(-1).tolist()
    assert result["ids"].tolist() == [0, 1, 1, 2]
    assert result["margins"].tolist() == [0, 1, 0.5, 4]
    with expect_error(ValueError, "Nonfinite logit"):
        score(torch.full_like(x, torch.nan), labels)
    with expect_error(ValueError, "Invalid logit"):
        score(x[:, :2], labels)
    with expect_error(ValueError, "another model"):
        score(x, ReferenceTop1(tmp_path, _Reference()))


def test_reference_labels_follow_exact_input_order_and_weights(tmp_path):
    ref = _Reference()
    x = torch.tensor([[0.0, 0.0, 3.0], [1.0, 1.0, 1.0]])
    original = ReferenceTop1(tmp_path, ref)
    assert original.labels(x)[0].tolist() == [2, 0]
    assert original.labels(x.flip(0))[0].tolist() == [0, 2]
    assert original.labels(x.clone())[0].tolist() == [2, 0]
    assert ref.calls == 2
    changed = _Reference()
    changed.head = changed.head.roll(1, dims=0)
    other = ReferenceTop1(tmp_path, changed)
    assert other.labels(x)[0].tolist() == [0, 0]
    assert changed.calls == 1
    assert original.labels(x * 2)[1].tolist() == [6.0, 0.0]
    assert ref.calls == 3


def test_reference_cache_separates_cpu_math_settings(tmp_path, monkeypatch):
    ref = _Reference()
    x = torch.eye(3)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "get_num_threads", lambda: 16)
        patch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
        original = ReferenceTop1(tmp_path, ref)
        original.labels(x)
        original.labels(x)
        assert ref.calls == 1
        patch.setattr(torch, "get_num_threads", lambda: 24)
        original.labels(x)
        assert ref.calls == 2
        patch.setattr(torch, "get_float32_matmul_precision", lambda: "high")
        original.labels(x)
        assert ref.calls == 3
        actual_cpu = torch.backends.cpu.get_cpu_capability
        patch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "different CPU")
        ReferenceTop1(tmp_path, ref).labels(x)
        assert ref.calls == 4
        original.labels(x)
        assert ref.calls == 4
        patch.setattr(torch.backends.cpu, "get_cpu_capability", actual_cpu)
        patch.setattr(torch, "get_num_threads", lambda: 16)
        patch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
        original.labels(x)
        assert ref.calls == 4


def test_reference_cache_rejects_corrupt_and_substituted_data(tmp_path, expect_error):
    cache = ReferenceTop1(tmp_path, _Reference())
    x = torch.eye(3)
    cache.labels(x)
    (path,) = list(tmp_path.iterdir())
    cache.labels(x * 2)
    (other,) = set(tmp_path.iterdir()) - {path}
    path.write_bytes(other.read_bytes())
    with expect_error(ValueError, "cached reference"):
        cache.labels(x)
    tensors = load_file(path)
    save_file({k: v.clone() for k, v in tensors.items()}, path)
    with expect_error(ValueError, "cached reference"):
        cache.labels(x)


def test_capture_rejects_a_vocabulary_change_mid_chunk(tmp_path, expect_error):
    ref = SimpleNamespace(logits=lambda x: torch.zeros(1, int(x.item())))
    target = torch.tensor([2, 3])
    parts = [(torch.tensor([i]), torch.ones(1, n)) for i, n in enumerate((2, 3))]
    output = tmp_path / "choices.safetensors"
    with expect_error(ValueError, "Changing vocabulary"):
        score_projections(ref, target, 0, parts, capture=output)
    assert not output.exists()


def test_prediction_batches_require_each_position_once(expect_error):
    ref = SimpleNamespace(logits=lambda x: x)
    logits = torch.tensor([[0.0, 3.0], [4.0, 1.0]])
    for ids in (([1], [1]), ([0, 0],), ([-1, 0],), ([2, 0],)):
        with expect_error(ValueError, "repeated prediction"):
            score_projections(ref, logits, 0, [(torch.tensor(i), logits[: len(i)]) for i in ids])
    with expect_error(ValueError, "Missing prediction"):
        score_projections(ref, logits, 0, [(torch.tensor([1]), logits[1:])])
    reversed_rows = [(torch.tensor([i]), logits[1 - i : 2 - i]) for i in (1, 0)]
    row = score_projections(ref, logits, 2560, reversed_rows)
    assert row["largest_flip"] == dict(position=2560, gap=3.0)
