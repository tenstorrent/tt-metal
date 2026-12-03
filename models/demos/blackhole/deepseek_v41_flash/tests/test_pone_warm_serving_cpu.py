# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""G0 (pone wire, CPU, no device): ``Model.warm_serving`` under DSV41_PONE=1 skips rel7's prefill chunk (no compile_dyn, no key-export warm, no
APC warm, no prefill capture) and leaves the decode side exactly as without the flag: the same calls, in the same order, with the same arguments
(prepare_for_traces, decode buckets compile + capture, release_trace, the decode capture). Runs ``warm_serving`` unbound on a recording stand-in of
the model (needs the image's ttnn importable; nothing touches a device: synchronize_device is patched).

    PYTHONPATH=<tree> python -m pytest --noconftest -p no:cacheprovider -q tests/test_pone_warm_serving_cpu.py
"""

import torch


class _Rec:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _Rec(self.log, f"{self.name}.{k}")

    def __call__(self, *a, **kw):
        self.log.append((self.name, tuple(str(x) for x in a), tuple(sorted((k, str(v)) for k, v in kw.items()))))
        return True


class FakePM:
    def __init__(self, log):
        self.log = log
        self.pre_replay_hooks, self.post_replay_hooks, self.timing = [], [], {}
        self.dyn = self.dyn_trace = None

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _Rec(self.log, f"pm.{k}")

    def compile_dyn(self, chunk, s_pad):
        self.log.append(("pm.compile_dyn", (str(chunk), str(s_pad)), ()))
        return True


class FakeModel:
    """the attributes Model.warm_serving reads; every method records its call"""

    def __init__(self, log):
        self.__dict__["log_"] = log
        self.B, self.rows, self.Up, self.U, self.md = 8, 4, 2, 2, "md"
        self.prefill_model = FakePM(log)
        self.sink = _Rec(log, "sink")
        self.trace_id = None
        self.timing = {}

    def __getattr__(self, k):
        if k.startswith("__") or k in ("apc_paged", "_up1", "_slot_ks", "_hooks_set", "pf_bucket_of"):
            raise AttributeError(k)
        return _Rec(self.__dict__["log_"], k)

    def decode_filler(self):
        return torch.zeros(self.B, dtype=torch.long)


def _run(monkeypatch, pone):
    from models.demos.blackhole.deepseek_v41_flash.tt import dsv41_model as DM

    monkeypatch.setattr(DM.ttnn, "synchronize_device", lambda md: None)
    monkeypatch.setattr(DM.ttnn, "deallocate", lambda t: None)
    for k in (
        "DSV41_PONE",
        "DSV41_PREFILL_SLOT_BUCKETS",
        "DSV41_BUCKET_ABLATE",
        "DSV41_PF_SMALL_BUCKET",
        "DSV41_PF_EXTRA_FIRST",
    ):
        monkeypatch.delenv(k, raising=False)
    if pone:
        monkeypatch.setenv("DSV41_PONE", "1")
    log = []
    m = FakeModel(log)
    DM.Model.warm_serving(m, 512, 1048576, (), ())
    return log


def _decode_side(log):
    return [
        c
        for c in log
        if not c[0].startswith(("pm.", "warm_key_export", "warm_apc", "apc_paged_build", "log", "mem_report"))
    ]


def test_pone_skips_rel7_prefill_and_keeps_the_decode_side(monkeypatch):
    off, on = _run(monkeypatch, False), _run(monkeypatch, True)
    names_off, names_on = [c[0] for c in off], [c[0] for c in on]
    assert "pm.compile_dyn" in names_off and "pm.capture_dyn_trace" in names_off and "warm_key_export" in names_off
    assert not any(
        n.startswith("pm.compile_dyn") or n == "pm.capture_dyn_trace" or n == "warm_key_export" or n == "warm_apc"
        for n in names_on
    )
    assert _decode_side(off) == _decode_side(on)
    assert any(n == "_capture_decode" for n in names_on) and any(n == "prepare_for_traces" for n in names_on)
