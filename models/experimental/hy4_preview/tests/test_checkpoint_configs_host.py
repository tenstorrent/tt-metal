# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The checkpoint's eps at the host references built on real weights (hy4_specs/hy4_backbone_decode_spec.md 3.3,
row "reference configs"; work package B3): fused/sparse_mla/tests/test_attend.py ``_checkpoint_reference`` (what
the host controls host_own_rows.py and host_fp8_rows.py build on), host_own_rows.py's output path, and
fused/serve/host_model.py ``HostDecodeModel``'s configs. A default AttentionConfig() on tencent/Hy4's weights is a
1e-6 model that no PCC gate notices (about 1e-4 relative), so the eps is checked by value here.

Environment of spec 4.2 (the modules import ttnn-side test code: mock cluster, no device is opened). Reads layer 0's
attention weights from each real checkpoint directory ($HY4_DF8O_HY4 / $HY4_DF8O_PREVIEW, defaulting under
generated/hy4_preview/models/); HostDecodeModel is built without loading its layers.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from models.experimental.hy4_preview import checkpoint as C
from models.experimental.hy4_preview.reference import hf_harness

DIRS = {
    "hy4": Path(os.environ.get("HY4_DF8O_HY4") or "generated/hy4_preview/models/Hy4"),
    "preview": Path(os.environ.get("HY4_DF8O_PREVIEW") or "generated/hy4_preview/models/Hy4-preview"),
}
FAMILIES = ["hy4", "preview"]


def _dir(family: str) -> Path:
    if not (DIRS[family] / "config.json").is_file():
        env = "HY4_DF8O_HY4" if family == "hy4" else "HY4_DF8O_PREVIEW"
        pytest.skip(f"{DIRS[family]} is not on this host (set {env})")
    return DIRS[family]


@pytest.fixture
def process(monkeypatch, request):
    """This process set to the family's checkpoint directory (HY4_HF_MODEL, HY4_FAMILY), interleaved."""
    family = request.param
    monkeypatch.setenv(C.ROOT_ENV, str(_dir(family)))
    monkeypatch.setenv(C.FAMILY_ENV, family)
    monkeypatch.setenv("HY4_ROPE_PAIRING", "interleaved")
    return C.checkpoint()


@pytest.mark.parametrize("process", FAMILIES, indirect=True)
def test_checkpoint_reference_runs_the_checkpoints_eps(process):
    from models.experimental.hy4_preview.fused.sparse_mla.tests.test_attend import _checkpoint_reference
    from models.experimental.hy4_preview.reference.attention import AttentionConfig

    ck = process
    ref = _checkpoint_reference(0)
    assert ref.cfg.norm_eps == ck.latent_eps == (1e-5 if ck.family == "hy4" else 1e-6)
    # an explicit config is the caller's (the eps-site measurements)
    assert _checkpoint_reference(0, AttentionConfig(norm_eps=3e-6)).cfg.norm_eps == 3e-6


def test_own_rows_output_path(monkeypatch):
    """host_own_rows.py: tencent/Hy4's control under <HY4_GOLDEN_DIR>/control/, the preview's (and a process without
    a checkpoint) at the old path, HY4_OWN_OUT over both."""
    from models.experimental.hy4_preview.fused.model.tests import host_own_rows as own

    name = f"mf_own_rows_L{own.LAYERS}_P{own.PROMPT}.pt"
    monkeypatch.delenv("HY4_OWN_OUT", raising=False)
    hy4, preview = C.checkpoint(_dir("hy4")), C.checkpoint(_dir("preview"))
    assert own.out_path(hy4) == Path(hf_harness.GOLDEN_ROOT) / "control" / name
    assert own.out_path(preview) == Path("generated/hy4_preview/logs") / name
    assert own.out_path(None) == Path("generated/hy4_preview/logs") / name
    monkeypatch.setenv("HY4_OWN_OUT", "/somewhere/else.pt")
    assert own.out_path(hy4) == own.out_path(preview) == Path("/somewhere/else.pt")


@pytest.mark.parametrize("process", FAMILIES, indirect=True)
def test_host_decode_model_configs(process, monkeypatch):
    from models.experimental.hy4_preview.fused.serve.host_model import HostDecodeModel

    ck = process
    monkeypatch.setattr(HostDecodeModel, "_load", lambda self, expert_cache: None)  # the configs only
    model = HostDecodeModel(layers=1, rows=1, model_dir=str(DIRS[ck.family]), threads=torch.get_num_threads())
    cfg = model.cfg
    assert cfg is model.configs.decoder and cfg.attention is model.configs.attention
    assert cfg.attention.norm_eps == ck.latent_eps
    assert model.configs.indexer.norm_eps == ck.index_key_eps
    assert cfg.norm_eps == cfg.ihc.norm_eps == ck.norm_eps and cfg.ihc.eps == ck.hc_eps
