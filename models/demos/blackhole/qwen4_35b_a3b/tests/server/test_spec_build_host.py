# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: the host-checkable half of ``server/spec_build.py`` (K-S F-3 / F-6): the B / K refusals, the env contract, the lm_head read, and that ``Qwen4MTPForCausalLM._build`` wires the drafter, the hook and the carry
only under the K-draft flag (its source; the device calls themselves run in the smoke window)."""

import inspect
import json

import torch
from safetensors.torch import save_file

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import serve_drafter as sd
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import spec_build as sb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide


def test_the_drafter_serves_b4_and_k_in_the_k_set(expect_error):
    for K in (3, 4, 5, 7):
        sb.check_config(4, K)
    with expect_error(ValueError, "B = 4 lanes.*B = 8"):
        sb.check_config(8, 7)
    with expect_error(ValueError, "QWEN4_DFL_K=2.*\\(3, 4, 5, 7\\)"):
        sb.check_config(4, 2)


def test_the_draft_checkpoint_dir_is_required_and_named(expect_error):
    with expect_error(ValueError, "QWEN4_DRAFT_ROOT=.*QWEN4_DFL_K"):
        sd.draft_root({})
    assert sd.draft_root({sd.ENV_ROOT: " /x/draft "}) == "/x/draft"


def test_load_head_reads_lm_head_through_the_index(tmp_path):
    head = torch.arange(12, dtype=torch.float32).reshape(6, 2).to(torch.bfloat16)
    save_file({"lm_head.weight": head, "other": torch.zeros(1)}, str(tmp_path / "shard-1.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"lm_head.weight": "shard-1.safetensors", "other": "shard-1.safetensors"}})
    )
    got = sb.load_head(str(tmp_path))
    assert got.dtype == torch.bfloat16 and torch.equal(got, head)


def test_build_wires_the_drafter_only_under_the_k_draft_flag():
    src = inspect.getsource(ad.Qwen4MTPForCausalLM._build)
    a = src.index("drafter = carry = None")
    guard = src[a:].split("\n")[1:4]
    assert "wide_on" in "".join(guard)  # the call sits right under the flag guard
    assert (
        "spec_build.attach(" in src[a : a + 700]
        and src.count("import spec_build") == src.count("spec_build.attach(") == 1
    )
    assert "draft=carry" in src and "drafter=drafter" in src
    assert "draft=None" in inspect.getsource(ad.Qwen4MTPForCausalLM._make_prefix).split(")")[0] + ")"
    assert wide.dfl_k.__name__  # the flag helper the guard reads
