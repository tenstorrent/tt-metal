# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: the V3 DEVICE tower is the DEFAULT of the image entry (D-419); ``QWEN4_VISION_TOWER=host`` / ``launch --vlm --vision-tower=host`` is the explicit opt-out and touches nothing else.

* the image entry with the variable UNSET (the TIS / vLLM catalog entry sets no tower variable: it never goes through launch.py) builds the DEVICE tower from the plugin's mesh and hands ``encode`` + ``vision.build`` to the adapter, the host
  module is never imported; ``host`` builds the host tower exactly as before (the device module is never imported); any other value is refused;
* the launch of every other entry is byte-identical; the image entry exports (as the validated W2 window did) the tower flag and the SDPA chunk lever that keeps the tower's windowed SDPA under the decode L1 floor (audit F1);
  the host opt-out is the old launch line without those two exports.
Run from the repo root (serving venv or python_env, mock cluster, ``--confcutdir=.../tests``)."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402

fk.ensure_spec_decode()
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import launch, levers  # noqa: E402

VD_NAME = "models.demos.blackhole.qwen4_35b_a3b.vision_device"
VE_NAME = "models.demos.blackhole.qwen4_35b_a3b.vision_encoder"


class Img(ad.Qwen4MTPForCausalLM):
    VISION = True


class Poison:  # importing / using a tower module that the chosen tower must not touch would be a regression
    def __init__(self, what):
        self.what = what

    def __getattr__(self, name):
        raise AssertionError(f"{self.what}.{name} touched")


def host_loader(monkeypatch, seen, host):
    monkeypatch.setattr(
        __import__(VE_NAME, fromlist=["VisionEncoder"]).VisionEncoder,
        "load",
        classmethod(lambda cls, root, **kw: seen.append((root, kw)) or host),
    )


def test_default_builds_the_device_tower_and_never_imports_the_host_one(monkeypatch):
    """D-419: no QWEN4_VISION_TOWER (the TIS catalog entry's environment: only QWEN4_VISION_ROOT) = the device tower, on the plugin's mesh."""
    from models.demos.blackhole.qwen4_35b_a3b import vision

    seen, mesh = [], object()
    fake_enc = SimpleNamespace(encode=lambda pv, g: "device features")
    fake_mod = SimpleNamespace(
        DeviceVisionEncoder=SimpleNamespace(load=lambda m, root: seen.append((m, root)) or fake_enc)
    )
    monkeypatch.setitem(sys.modules, VD_NAME, fake_mod)
    monkeypatch.setitem(sys.modules, VE_NAME, Poison("vision_encoder (host tower) with QWEN4_VISION_TOWER unset"))
    monkeypatch.setenv("QWEN4_VISION_ROOT", "snap")
    monkeypatch.delenv("QWEN4_VISION_TOWER", raising=False)
    v = Img._make_vision(mesh)
    assert seen == [(mesh, "snap")] and v.encode(None, None) == "device features" and v.build is vision.build
    monkeypatch.setenv("QWEN4_VISION_TOWER", "device")  # the explicit value is the same tower
    assert Img._make_vision(mesh).encode(None, None) == "device features" and seen == [(mesh, "snap")] * 2


def test_the_host_flag_builds_the_host_tower_and_never_imports_the_device_one(monkeypatch):
    """The explicit opt-out: QWEN4_VISION_TOWER=host = the host SDPA tower V2 exactly as before D-419 (its loader call and boot line are unchanged)."""
    host = SimpleNamespace(encode=lambda pv, g: "host features")
    seen = []
    monkeypatch.setitem(sys.modules, VD_NAME, Poison("vision_device with QWEN4_VISION_TOWER=host"))
    host_loader(monkeypatch, seen, host)
    monkeypatch.setenv("QWEN4_VISION_ROOT", "snap")
    monkeypatch.setenv("QWEN4_VISION_TOWER", "host")
    for mesh in (None, object()):  # the mesh is ignored by the host tower
        v = Img._make_vision(mesh)
        assert v.encode(None, None) == "host features"
    assert seen == [("snap", {"dtype": __import__("torch").bfloat16, "threads": 2})] * 2


def test_the_host_boot_line_keeps_the_tag_the_e0_check_reads(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, VD_NAME, Poison("vision_device with QWEN4_VISION_TOWER=host"))
    host_loader(monkeypatch, [], SimpleNamespace(encode=lambda pv, g: None))
    monkeypatch.setenv("QWEN4_VISION_ROOT", "snap")
    monkeypatch.setenv("QWEN4_VISION_TOWER", "host")
    with caplog.at_level("INFO"):
        Img._make_vision(None)
    assert any("vision tower loaded: host SDPA tower (V2), snap," in r.getMessage() for r in caplog.records)


def test_a_wrong_tower_value_is_refused_before_anything_is_built(monkeypatch, expect_error):
    monkeypatch.setitem(sys.modules, VD_NAME, Poison("vision_device"))
    monkeypatch.setitem(sys.modules, VE_NAME, Poison("vision_encoder"))
    monkeypatch.setenv("QWEN4_VISION_ROOT", "snap")
    monkeypatch.setenv("QWEN4_VISION_TOWER", "gpu")
    with expect_error(ValueError, match="'device' .* or 'host'"):
        Img._make_vision(object())


def test_a_text_entry_has_no_vision_whatever_the_flag(monkeypatch):
    monkeypatch.setenv("QWEN4_VISION_TOWER", "device")
    assert ad.Qwen4MTPForCausalLM._make_vision(object()) is None


def test_device_flag_builds_the_device_tower_from_the_plugin_mesh(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b import vision

    seen = []
    mesh = object()
    fake_enc = SimpleNamespace(encode=lambda pv, g: "device features")
    fake_mod = SimpleNamespace(
        DeviceVisionEncoder=SimpleNamespace(load=lambda m, root: seen.append((m, root)) or fake_enc)
    )
    monkeypatch.setitem(sys.modules, VD_NAME, fake_mod)
    monkeypatch.setenv("QWEN4_VISION_ROOT", "snap")
    monkeypatch.setenv("QWEN4_VISION_TOWER", "device")
    v = Img._make_vision(mesh)
    assert seen == [(mesh, "snap")] and v.encode(None, None) == "device features" and v.build is vision.build


DEVICE_EXPORTS = {"QWEN4_VISION_TOWER": "device", "QWEN4_VISION_SDPA_CHUNK": "128"}


def test_the_default_launch_is_the_device_launch_and_the_host_opt_out_differs_by_two_exports():
    base, dev, host = (
        launch.serve_env(4),
        launch.serve_env(4, vlm=True),
        launch.serve_env(4, vlm=True, vision_tower="host"),
    )
    assert launch.serve_env(4, vlm=True, vision_tower="device") == dev  # D-419: no flag = the device tower
    assert {k: dev[k] for k in DEVICE_EXPORTS} == DEVICE_EXPORTS
    assert {k for k in dev if dev[k] != host.get(k)} == set(DEVICE_EXPORTS) and not set(DEVICE_EXPORTS) & set(host)
    assert launch.VISION_DEVICE_SDPA_CHUNK == "128"
    assert (
        launch.serve_env(4, vision_tower="host") == base == launch.serve_env(4, vision_tower="device")
    )  # only the image entry has a tower
    assert levers.check_levers(4, dev) == [] and levers.check_levers(4, host) == []
    lines = launch.shell_lines(4, vlm=True)
    mine = {f"export {k}={v}" for k, v in DEVICE_EXPORTS.items()}
    assert mine <= set(lines) and lines[-1] == launch.shell_lines(4, vlm=True, vision_tower="host")[-1]
    assert [x for x in lines if x not in mine] == launch.shell_lines(4, vlm=True, vision_tower="host")
    assert launch.shell_lines(4) == launch.shell_lines(
        4, vision_tower="host"
    )  # a text entry has no tower exports at all
    assert (
        len(launch.shell_lines(4, vlm=True, vision_tower="host")) == 34 and len(lines) == 36
    )  # the W1 (host) / W2 (device) launch scripts


def test_the_cli_default_is_device_and_vision_tower_host_is_the_opt_out(monkeypatch):
    """``python -m ...launch 4 --vlm`` (the __main__ block): no --vision-tower = device, ``--vision-tower=host`` = host."""
    import contextlib
    import io
    import runpy

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["launch", "4", *args])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            runpy.run_module(launch.__name__, run_name="__main__")
        return out.getvalue().splitlines()

    assert cli("--vlm") == launch.shell_lines(4, vlm=True)
    assert cli("--vlm", "--vision-tower=device") == launch.shell_lines(4, vlm=True, vision_tower="device")
    host = cli("--vlm", "--vision-tower=host")
    assert host == launch.shell_lines(4, vlm=True, vision_tower="host") and not any(
        "QWEN4_VISION_TOWER" in x for x in host
    )


def test_a_wrong_tower_name_is_refused(expect_error):
    with expect_error(ValueError, match="'device' .* or 'host'"):
        launch.serve_env(4, vlm=True, vision_tower="gpu")


def test_the_shipped_device_chunk_keeps_the_tower_sdpa_under_the_decode_l1_floor():
    """Audit F1: PINS the windowed-SDPA (hd 96) static-CB ends per q / k chunk that the audit measured on the mock P150 (it reproduces the silicon CB numbers to the byte) against the decode persistent L1 floor (mock 872,448; silicon 873,216 B/bank): the shipped
    value must be one of the two that fit.  The stock 256 / 256 (rows >= 2048) ends at 1,239,040 B and TT_THROWs at the prewarm of bucket 2048, i.e. at boot.  This is a table, NOT a measurement (it cannot notice a change of the tower's SDPA config): the
    regression check is `v3_cell.py --mock --chunk 128` (T0 / T3 true, exit 1 by construction) and `--chunk 256` (exit 8 with the clash message), see V3_DEVICE_TOWER.md.
    """
    floor = 872_448
    ends = {"64": 305_152, "128": 550_912, "256": 1_239_040}
    assert ends[launch.serve_env(4, vlm=True)["QWEN4_VISION_SDPA_CHUNK"]] < floor <= ends["256"]
    assert ends["64"] < ends["128"] < floor  # 64 is the documented fallback
