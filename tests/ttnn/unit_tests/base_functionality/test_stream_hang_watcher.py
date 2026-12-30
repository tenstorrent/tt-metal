# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""StreamHangWatcher.run's decisions without a device: a 1x2 stage whose counters and read failures each test sets."""

from __future__ import annotations

import signal
import sys
import types
from dataclasses import dataclass

import pytest

from ttnn.stream_hang_detection.watcher import (
    DeviceCounters,
    HangSettings,
    InputCounters,
    OutputCounters,
    StreamHangWatcher,
    Word,
)

RANK_PID = 4242
POLLS = 10  # then the rank exits, which ends the watch; a stage that stands still is judged on the third
LIVENESS, ARRIVED, CONSUMED, PRODUCED, PUSHED, FORWARDED = range(0, 24, 4)  # L1 addresses


class FakeTimeout(BaseException):
    """Stands in for tt-exalens's TimeoutDeviceRegisterError, a BaseException."""


@dataclass
class FakeDevice:
    """Its counters in chunks: arrived, consumed, produced, pushed, forwarded."""

    chunks: tuple[int, int, int, int, int] = (3, 3, 3, 3, 3)
    moving: bool = False
    fails_at: int | None = None  # the address whose read raises error
    error: type[BaseException] = FakeTimeout
    reads: int = 0

    def read(self, addr: int) -> int:
        if addr == self.fails_at:
            raise self.error("read failed")
        if addr == LIVENESS:
            return 0
        self.reads += self.moving
        return self.chunks[addr // 4 - 1] + self.reads


@dataclass
class Outcome:
    returned: int
    rank_killed: bool
    command_ran: bool
    printed: str


@pytest.fixture
def watch(monkeypatch, tmp_path, capsys):
    def run(dev00: FakeDevice, dev01: FakeDevice, has_command: bool = True) -> Outcome:
        devices = [dev00, dev01]
        exalens = types.SimpleNamespace(
            TimeoutDeviceRegisterError=FakeTimeout,
            tt_exalens_lib=types.SimpleNamespace(
                read_word_from_device=lambda location, addr, device_id: devices[device_id].read(addr)
            ),
        )
        monkeypatch.setitem(sys.modules, "ttexalens", exalens)

        polls = iter(range(POLLS))
        killed = []

        def kill(pid: int, sig: int) -> None:
            if sig == signal.SIGKILL:
                killed.append(pid)
            elif next(polls, None) is None:
                raise ProcessLookupError(pid)

        monkeypatch.setattr("os.kill", kill)

        def word(addr: int) -> Word:
            return Word(x=1, y=1, addr=addr, unit=1)

        command_ran = tmp_path / "command_ran"
        watcher = StreamHangWatcher(
            pid=RANK_PID,
            settings=HangSettings(
                timeout_s=0,
                first_chunk_timeout_s=0,
                poll_s=0,
                command=f"touch {command_ran}" if has_command else "",
                command_timeout_s=10,
            ),
            devices=[
                DeviceCounters(
                    uid=c,
                    r=0,
                    c=c,
                    inputs=[InputCounters("in", word(ARRIVED), word(CONSUMED))],
                    outputs=[OutputCounters("out", word(PRODUCED), word(PUSHED), word(FORWARDED))],
                    acks=None,
                )
                for c in range(len(devices))
            ],
        )
        returned = watcher.run()
        return Outcome(returned, killed == [RANK_PID], command_ran.exists(), capsys.readouterr().err)

    return run


@pytest.mark.parametrize(
    "dev00, dev01",
    [
        pytest.param(FakeDevice(moving=True), FakeDevice(fails_at=LIVENESS), id="other-device-while-0,0-moves"),
        pytest.param(FakeDevice(fails_at=ARRIVED), FakeDevice(), id="device-0,0"),
        pytest.param(FakeDevice(), FakeDevice(fails_at=ARRIVED), id="other-device-once-0,0-stopped"),
    ],
)
def test_a_device_that_times_out_is_a_hang(watch, dev00, dev01):
    outcome = watch(dev00, dev01)
    assert "is the culprit -- a device stopped responding" in outcome.printed
    assert outcome.command_ran and outcome.rank_killed and outcome.returned == 1


def test_a_hang_without_a_command_leaves_the_rank_running(watch):
    outcome = watch(FakeDevice(moving=True), FakeDevice(fails_at=LIVENESS), has_command=False)
    assert "is the culprit -- a device stopped responding" in outcome.printed
    assert not outcome.rank_killed and outcome.returned == 0


def test_a_read_that_fails_without_timing_out_is_not_a_hang(watch):
    outcome = watch(FakeDevice(moving=True), FakeDevice(fails_at=LIVENESS, error=RuntimeError))
    assert "no longer watching" in outcome.printed
    assert not outcome.command_ran and not outcome.rank_killed and outcome.returned == 1


@pytest.mark.parametrize(
    "dev00, dev01, verdict",
    [
        pytest.param(
            (3, 3, 3, 3, 3),
            (3, 3, 2, 2, 2),
            "never produced a chunk every device consumed, on devices (0,1)",
            id="other-device-never-produced",
        ),
        pytest.param(
            (3, 3, 2, 2, 2),
            (3, 3, 3, 3, 3),
            "never produced a chunk every device consumed, on devices (0,0)",
            id="device-0,0-never-produced",
        ),
        pytest.param(
            (3, 3, 2, 2, 2),
            (3, 3, 2, 2, 2),
            "never produced a chunk every device consumed, on every device",
            id="no-device-produced",
        ),
        pytest.param(
            (3, 3, 2, 2, 2),
            (3, 2, 2, 2, 2),
            "a chunk arrived and was never consumed, on devices (0,1)",
            id="0,0-waits-for-the-device-that-never-consumed",
        ),
    ],
)
def test_a_stopped_stage_blames_the_device_that_stopped_it(watch, dev00, dev01, verdict):
    outcome = watch(FakeDevice(dev00), FakeDevice(dev01))
    assert f"is the culprit -- {verdict}\n" in outcome.printed
    assert outcome.command_ran and outcome.rank_killed and outcome.returned == 1


@pytest.mark.parametrize(
    "dev00, dev01",
    [
        pytest.param(FakeDevice(), FakeDevice(), id="idle"),
        pytest.param(FakeDevice((4, 4, 3, 3, 2)), FakeDevice((4, 4, 3, 3, 2)), id="next-stage-took-nothing"),
        pytest.param(FakeDevice((3, 3, 2, 2, 2)), FakeDevice((2, 2, 2, 2, 2)), id="previous-stage-sent-one-device"),
        pytest.param(FakeDevice(moving=True), FakeDevice((3, 3, 2, 2, 2)), id="0,0-still-moves"),
    ],
)
def test_a_stage_that_is_not_to_blame_stays_silent(watch, dev00, dev01):
    outcome = watch(dev00, dev01)
    assert outcome.printed == ""
    assert not outcome.command_ran and not outcome.rank_killed and outcome.returned == 0
