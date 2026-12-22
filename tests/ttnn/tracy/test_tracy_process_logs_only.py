# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import sys


def test_process_logs_only_forwards_report_options(monkeypatch, expect_error):
    import tracy.__main__ as tracy_main

    calls = []
    monkeypatch.setattr(tracy_main, "generate_report", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tracy",
            "--process-logs-only",
            "-n",
            "tag",
            "--child-functions",
            "Foo,Bar",
            "-a",
            "analysis_one",
            "-a",
            "analysis_two",
        ],
    )

    with expect_error(SystemExit, "0") as exit_info:
        tracy_main.main()

    assert exit_info.value.code == 0

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert kwargs == {}
    assert args[2:] == ("tag", ["Foo", "Bar"], False, ["analysis_one", "analysis_two"])
