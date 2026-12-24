# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from models.demos.deepseek_v3_d_p.utils import sub_device_trace


class _FakeMeshDevice:
    def __init__(self, events):
        self.events = events
        self.active_manager = "default"

    def load_sub_device_manager(self, manager_id):
        self.events.append(("load", manager_id))
        self.active_manager = manager_id

    def clear_loaded_sub_device_manager(self):
        self.events.append(("clear", self.active_manager))
        self.active_manager = "default"


def test_release_walks_trace_owners_without_firing_replay_acks(monkeypatch):
    events = []
    mesh_device = _FakeMeshDevice(events)
    controller = sub_device_trace.SubDeviceTraceController(mesh_device)
    controller.set_layer_ack_callback(lambda layer: events.append(("ack", layer)))
    controller._program = [
        (controller._TRACE, "default-before"),
        (controller._LOAD, "overlap"),
        (controller._TRACE, "overlap-trace"),
        (controller._ACK, (17,)),
        (controller._CLEAR, None),
        (controller._TRACE, "default-after"),
    ]

    def release_trace(actual_mesh, trace_id):
        assert actual_mesh is mesh_device
        events.append(("release", mesh_device.active_manager, trace_id))

    monkeypatch.setattr(sub_device_trace.ttnn, "release_trace", release_trace)

    controller.release()

    assert events == [
        ("release", "default", "default-before"),
        ("load", "overlap"),
        ("release", "overlap", "overlap-trace"),
        ("clear", "overlap"),
        ("release", "default", "default-after"),
    ]
    assert controller._program == []

    controller.release()
    assert len(events) == 5


def test_a_failed_capture_releases_its_segments(monkeypatch):
    """A forward that raises mid-capture leaves no trace and no capture open, also for a controller nothing else
    holds yet (_capture_into)."""
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt import tt_prefill_runtime as runtime_module

    events = []
    mesh_device = _FakeMeshDevice(events)
    tids = iter(range(10))
    monkeypatch.setattr(sub_device_trace.ttnn, "begin_trace_capture", lambda mesh, cq_id: next(tids))
    monkeypatch.setattr(
        sub_device_trace.ttnn, "end_trace_capture", lambda mesh, tid, cq_id: events.append(("end", tid))
    )
    monkeypatch.setattr(
        sub_device_trace.ttnn,
        "release_trace",
        lambda mesh, tid: events.append(("release", mesh_device.active_manager, tid)),
    )
    controller = sub_device_trace.SubDeviceTraceController(mesh_device)
    rt = object.__new__(runtime_module.TtPrefillRuntime)
    rt.model = SimpleNamespace(set_trace_controller=lambda c: None)

    def forward():
        controller.sub_device_load("overlap")
        raise ValueError("enqueue failed")

    try:
        rt._capture_into(controller, forward)
    except ValueError:
        pass
    else:
        raise AssertionError("the failure must propagate")
    assert not controller._capturing and controller._program == []
    assert events == [
        ("end", 0),
        ("load", "overlap"),
        ("end", 1),
        ("clear", "overlap"),  # left loaded by the failure
        ("release", "default", 0),
        ("load", "overlap"),
        ("release", "overlap", 1),
        ("clear", "overlap"),
    ]


def _fake_trace_api(monkeypatch, mesh_device, events, fail_begin_at=None):
    tids = iter(range(100))

    def begin(mesh, cq_id):
        tid = next(tids)
        if tid == fail_begin_at:
            raise RuntimeError("begin failed")
        return tid

    def end(mesh, tid, cq_id):
        assert ("end", tid) not in events, f"trace {tid} ended twice"
        events.append(("end", tid))

    monkeypatch.setattr(sub_device_trace.ttnn, "begin_trace_capture", begin)
    monkeypatch.setattr(sub_device_trace.ttnn, "end_trace_capture", end)
    monkeypatch.setattr(
        sub_device_trace.ttnn,
        "release_trace",
        lambda mesh, tid: events.append(("release", mesh_device.active_manager, tid)),
    )


def _released(events):
    return sorted(tid for event in events if event[0] == "release" for tid in event[2:])


def test_a_failed_variant_releases_the_outer_capture_and_earlier_variants(monkeypatch):
    events = []
    mesh_device = _FakeMeshDevice(events)
    _fake_trace_api(monkeypatch, mesh_device, events)
    controller = sub_device_trace.SubDeviceTraceController(mesh_device)

    def bad_variant():
        controller.sub_device_load("overlap")
        raise ValueError("variant failed")

    controller.begin_capture()
    try:
        controller.capture_variants({"a": lambda: None, "b": bad_variant})
    except ValueError:
        controller.abort_capture()
    assert mesh_device.active_manager == "default"
    controller.release()
    # 0: before the variants, 1: variant a, 2: variant b up to its load, 3: variant b after it
    assert _released(events) == [0, 1, 2, 3] and ("end", 3) in events
    assert ("release", "overlap", 3) in events


def test_a_failed_split_ends_each_trace_once_and_releases_it(monkeypatch):
    events = []
    mesh_device = _FakeMeshDevice(events)
    _fake_trace_api(monkeypatch, mesh_device, events, fail_begin_at=1)
    controller = sub_device_trace.SubDeviceTraceController(mesh_device)
    controller.begin_capture()
    try:
        controller.sub_device_load("overlap")
    except RuntimeError:
        controller.abort_capture()
    assert mesh_device.active_manager == "default" and not controller._capturing
    controller.release()
    assert _released(events) == [0]
