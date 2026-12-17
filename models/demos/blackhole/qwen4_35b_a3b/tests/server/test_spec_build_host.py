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


def test_the_served_geometry_is_iface_served_and_the_drafters_tile(expect_error, monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface

    for K in (3, 4, 5, 7):
        sb.check_config(4, K)
    with expect_error(ValueError, "B = 4, QWEN4_DFL_K=2.*not a compiled verify geometry"):
        sb.check_config(4, 2)
    with expect_error(ValueError, "B = 8, QWEN4_DFL_K=7.*not a compiled verify geometry"):
        sb.check_config(8, 7)
    with expect_error(ValueError, "B = 16, QWEN4_DFL_K=3.*not a compiled verify geometry"):
        sb.check_config(16, 3)
    # K-E lane_rows (D-760) is in this tree (merged): B = 8 builds R = 4 rows per lane, 8 x 4 = 32 rows; the refusal is lifted
    assert (8, 3) in iface.SERVED and sb.lane_rows(8) == 4 and sb.lane_rows(16) == 2 and sb.lane_rows(4) == 8
    sb.check_config(8, 3)
    for K in (3, 4, 5, 7):
        sb.check_config(4, K)
    assert (16, 1) in iface.SERVED  # D-792: the B = 16 W = 2 geometry (drafter-fed)
    sb.check_config(16, 1)  # 16 x 2 rows fit the tile, lane_rows(16) = 2
    with expect_error(ValueError, "B = 16, QWEN4_DFL_K=2.*not a compiled verify geometry"):
        sb.check_config(16, 2)


def test_spec_k_is_the_one_predicate_of_the_drafter_fed_round():
    assert wide.spec_k({}) is None and wide.spec_k({wide.ENV: "0"}) is None
    assert wide.spec_k({wide.ENV: "1"}) is None  # K = 1 alone = today's MTP path, byte for byte
    assert wide.spec_k({wide.ENV: "1", wide.ENV_DRAFTER: "0"}) is None
    assert wide.spec_k({wide.ENV: "1", wide.ENV_DRAFTER: "1"}) == 1  # B = 16: W = 2 fed by the drafter
    assert wide.spec_k({wide.ENV: "3"}) == 3 and wide.spec_k({wide.ENV: "7", wide.ENV_DRAFTER: "1"}) == 7
    assert wide.spec_k({wide.ENV_DRAFTER: "1"}) is None  # the drafter flag alone does nothing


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
