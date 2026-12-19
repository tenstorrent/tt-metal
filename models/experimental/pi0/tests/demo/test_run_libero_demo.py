# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from models.experimental.pi0.tests.demo import run_libero_demo


def test_main_reports_missing_wrist_images(tmp_path, monkeypatch, capsys, expect_error):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    images = tmp_path / "images"
    images.mkdir()
    (images / "sample_0_main.png").touch()
    monkeypatch.setattr(run_libero_demo, "CHECKPOINT_PATH", checkpoint)
    monkeypatch.setattr(run_libero_demo, "LIBERO_IMAGES_DIR", images)

    with expect_error(SystemExit, "^1$"):
        run_libero_demo.main()

    assert f"No *_wrist.png files found in {images}" in capsys.readouterr().out
