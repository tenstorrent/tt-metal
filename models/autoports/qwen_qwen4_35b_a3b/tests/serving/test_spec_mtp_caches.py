# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of tt/spec_mtp.ensure_caches: a spec ON start on a host without the MTP caches builds them
(else DeviceState KeyError 40), builds nothing when they are present and refuses under QWEN4_CACHE_NO_BUILD=1.
Run: PYTHONPATH=<tt-metal> python -m pytest -q models/autoports/qwen_qwen4_35b_a3b/tests/serving/test_spec_mtp_caches.py"""

import os
from types import SimpleNamespace

import pytest

from models.autoports.qwen_qwen4_35b_a3b.reference import weights as RW
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_weights as PW
from models.autoports.qwen_qwen4_35b_a3b.tt import spec_mtp as SM
from models.autoports.qwen_qwen4_35b_a3b.tt import weight_cache as WC


def _touch(d, *names):
    os.makedirs(d, exist_ok=True)
    for n in names:
        open(os.path.join(d, n), "w").close()


@pytest.fixture
def fake(tmp_path, monkeypatch):
    calls = []
    dec, head, pf = tmp_path / "w", tmp_path / "w_mtphead", tmp_path / "pf"
    monkeypatch.setattr(PW, "ROOT", str(pf))
    monkeypatch.setenv("QWEN4_MTP_HEAD_CACHE", str(head))
    monkeypatch.delenv("QWEN4_CACHE_NO_BUILD", raising=False)
    monkeypatch.setattr(RW, "Checkpoint", lambda: SimpleNamespace(path="ck", weight_map={}))

    def build_cache(out, layers, prec, head=True, mesh=None, ck=None, log=None):
        calls.append(("wc", out, list(layers), head, type(ck).__name__, mesh))
        sub = "head" if head else f"layer_{layers[0]:02d}"
        _touch(os.path.join(out, sub), "manifest.json", "small.pt")
        return {}

    def pw_build(layers, head, ck=None):
        calls.append(("pw", list(layers), head, type(ck).__name__))
        _touch(os.path.join(str(pf), f"layer_{layers[0]:02d}"), "manifest.json")

    monkeypatch.setattr(WC, "build_cache", build_cache)
    monkeypatch.setattr(PW, "build", pw_build)
    return calls, str(dec), str(head)


def test_builds_the_three_missing_mtp_caches_once(fake):
    calls, dec, head = fake
    built = SM.ensure_caches("mesh", dec, log=lambda *_: None)
    assert built == ["decode layer_40", "mtp head", "prefill layer_40"]
    assert calls == [("wc", dec, [40], False, "MtpCheckpoint", "mesh"),
                     ("wc", head, [], True, "MtpHeadCheckpoint", "mesh"),
                     ("pw", [40], False, "MtpCheckpoint")]  # fmt: skip
    assert SM.ensure_caches("mesh", dec, log=lambda *_: None) == []
    assert len(calls) == 3


def test_builds_only_what_is_missing(fake):
    calls, dec, head = fake
    _touch(os.path.join(dec, "layer_40"), "manifest.json", "small.pt")
    _touch(os.path.join(head, "head"), "manifest.json", "small.pt")
    assert SM.ensure_caches("mesh", dec, log=lambda *_: None) == ["prefill layer_40"]
    assert [c[0] for c in calls] == ["pw"]


def test_no_build_raises(fake, monkeypatch):
    calls, dec, _ = fake
    monkeypatch.setenv("QWEN4_CACHE_NO_BUILD", "1")
    with pytest.raises(RuntimeError, match="MTP weight caches missing"):
        SM.ensure_caches("mesh", dec, log=lambda *_: None)
    assert calls == []
