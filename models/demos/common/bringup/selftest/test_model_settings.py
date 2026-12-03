# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""A model's switches in one place: the Settings helper, and the lint that keeps environment reads out of the model's
code and out of the forks (diagnostics aside)."""

from models.demos.common.bringup.core.model_settings import Setting, Settings
from models.demos.common.bringup.selftest.test_device_side import gspec, noise  # noqa: F401 (fixtures)
from models.demos.common.bringup.testing.settings_lint import violations

MD = "models/demos/toy"


def test_settings_default_override_and_choices(monkeypatch):
    s = Settings("TOY_", {"KV": Setting("bfp8", ("bfp8", "bf16"), "owner"), "Q": Setting(64)})
    monkeypatch.delenv("TOY_KV", raising=False)
    assert s.get("KV") == "bfp8" and s.all() == {"KV": "bfp8", "Q": 64}
    monkeypatch.setenv("TOY_KV", "bf16")
    monkeypatch.setenv("TOY_Q", "32")
    assert s.get("KV") == "bf16" and s.get("Q") == 32
    monkeypatch.setenv("TOY_KV", "fp16")
    try:
        s.get("KV")
    except ValueError as e:
        assert "TOY_KV" in str(e)
    else:
        raise AssertionError("an unknown value was accepted")


def test_a_test_value_applies_only_under_pytest_and_the_environment_still_wins(monkeypatch):
    """F222: DeepSeek-V4.1 ENGRAM_TABLE: the served default builds the engram tables in RAM at start (~1 min a layer);
    tests read them from disk instead (rows bit-identical). A setting's ``test`` value is what a pytest process gets;
    a process without pytest gets the default; the environment variable overrides both."""
    import sys

    S = Settings("XT_", {"TABLE": Setting("resident", ("resident", "random"), "why", test="random"), "N": Setting(8)})
    monkeypatch.delenv("XT_TABLE", raising=False)
    assert S.get("TABLE") == "random" and S.get("N") == 8  # this process runs under pytest
    monkeypatch.delitem(sys.modules, "pytest")
    assert S.get("TABLE") == "resident"
    monkeypatch.setenv("XT_TABLE", "resident")
    import pytest as _  # noqa: F401  (back under pytest)

    assert S.get("TABLE") == "resident"


def test_lint_flags_env_reads_outside_settings(tmp_path):
    def put(rel, text):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return rel

    files = [
        put(f"{MD}/tt/settings.py", "import os\nx = os.environ.get('TOY_KV')\n"),
        put(f"{MD}/tt/attention.py", "import os\nq = int(os.environ.get('TOY_Q', '64'))\n"),
        put(f"{MD}/bringup/hooks.py", "import os\nif os.getenv('TOY_X'):\n    pass\n"),
        put(
            "ttnn/ttnn/bringup/op/op.py",
            "import os\nn = os.environ.get('OP_ITERS')\nt = os.environ.get('OP_TRACE')  # diagnostic\n",
        ),
        put("ttnn/ttnn/bringup/op/tests/test_op.py", "import os\nos.environ.get('X')\n"),
        put("models/demos/other/tt/a.py", "import os\nos.environ.get('Y')\n"),
    ]
    got = violations(tmp_path, MD, files)
    assert any("tt/attention.py:2" in v for v in got) and any("hooks.py:2" in v for v in got)
    assert any("op/op.py:2" in v for v in got) and not any("op/op.py:3" in v for v in got)
    assert not any("settings.py" in v.split(":")[0] or "tests/" in v or "other/" in v for v in got)
    assert len(got) == 3


def test_there_is_no_max_precision_setting():
    """F137 (owner): every gated device test runs the shipped defaults; no setting table names another value."""
    import ast
    from pathlib import Path

    import pytest

    with pytest.raises(TypeError):
        Settings("TOY_", {"KV": Setting("bfp8")}, max_precision={"KV": "bf16"})
    root = Path(__file__).resolve().parents[1]
    for f in ("testing/component.py", "orchestrator.py", "testing/model_precision.py", "core/model_settings.py"):
        names = {getattr(n, "attr", getattr(n, "id", None)) for n in ast.walk(ast.parse((root / f).read_text()))}
        assert not names & {"max_precision", "max_precision_env", "gate_tests_side", "switches_pinned"}, f
    from models.demos.common.bringup.core import defaults

    assert defaults.get("tests.component_max_precision", None) is None


def test_the_lint_refuses_an_emulation_default_and_an_undeclared_emulation():
    from models.demos.common.bringup.testing.settings_lint import emulation_violations

    ok = Settings("TOY_", {"Q": Setting("skip", ("skip", "qdq"), "owner", emulation=("qdq",)), "F": Setting("hifi2")})
    assert emulation_violations([ok]) == []
    bad = Settings(
        "TOY_", {"Q": Setting("qdq", ("qdq", "skip"), emulation=("qdq",)), "X": Setting("bf16", ("bf16", "round_tf32"))}
    )
    got = emulation_violations([bad])
    assert any("TOY_Q" in v and "default" in v for v in got) and any("TOY_X" in v and "round_tf32" in v for v in got)


def test_lint_flags_only_the_env_reads_a_change_adds_to_a_fork(tmp_path):
    """F106: an imported fork's own knobs (committed) are not the editing agent's violations; a knob it adds is; model
    code stays strict even when the read was committed (DeepSeek-V4.1 P.3: 173 flags on flat_routed_expert's MIMO_FL_*
    reads after an edit, attempt 2 started to convert them)."""
    import subprocess

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    fork, model = "ttnn/ttnn/bringup/op/op.py", f"{MD}/tt/attention.py"
    for rel, text in ((fork, "import os\nn = os.environ.get('OP_ITERS')\n"), (model, "import os\nos.getenv('Q')\n")):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    git("init", "-q")
    git("-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "import")
    (tmp_path / fork).write_text("import os\nn = os.environ.get('OP_ITERS')\nm = os.environ.get('OP_NEW')\n")
    got = violations(tmp_path, MD, [fork, model])
    assert sorted(v.split(": ")[0] for v in got) == sorted([f"{model}:2", f"{fork}:3"])
    assert len(violations(tmp_path, MD, [fork], base=None)) == 2  # no base: every read counts (the audit's view)


def test_a_failing_step_is_diagnosed_on_the_cpu_never_by_a_device_rerun(gspec, noise, monkeypatch):  # noqa: F811
    """F137: logic or precision is told by the step's CPU reference at the device's formats on the same inputs,
    recorded, never gated: a wrong module is 'logic'; one that is the device-format step itself is 'precision'."""
    import torch

    from models.demos.common.bringup.reference.interface import Ctx
    from models.demos.common.bringup.selftest.conftest import got
    from models.demos.common.bringup.testing import devfmt
    from models.demos.common.bringup.testing.component import run_component_test

    s = gspec()
    noise(0.5)
    assert not run_component_test(s, "mlp", 0, checks="auto")
    m = got()
    assert m["err_mlp_L00_devfmt_precision"] == 0 and m["err_mlp_L00_devfmt_dev"] > m["err_mlp_L00_devfmt_cpu"]

    class Case:
        inputs = [torch.randn(64, 32)]

        def rctx(self):
            return Ctx(0, 0, 64, None, {})

    class Ref:
        def component(self, layer, step):
            return lambda ctx, x: x * 3.0

    cpu = Case.inputs[0] * 3.0
    dev = devfmt.step_fn(s, Ref(), 0, "x")[0](Case().rctx(), Case.inputs[0])  # the device-format step's own output
    assert devfmt.diagnose(s, Ref(), 0, "x", Case(), cpu, dev, "t") == "precision"


def test_lint_counts_an_imported_branchs_knobs_as_the_forks_own(tmp_path):
    """F231 (DeepSeek-V4.1 P.17): a task taking another branch as is (tasks.yaml imports) brought new environment
    knobs in a fork; they are the branch's, not the agent's. A knob in neither HEAD nor the import is still flagged."""
    import subprocess

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    rel = "ttnn/ttnn/bringup/op/op.py"
    f = tmp_path / rel
    f.parent.mkdir(parents=True)
    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    f.write_text("import os\n")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    git("checkout", "-q", "-b", "drop")
    f.write_text("import os\nk = os.environ.get('DROP_KNOB')\n")
    git("commit", "-q", "-am", "drop")
    git("checkout", "-q", "main")
    f.write_text("import os\nk = os.environ.get('DROP_KNOB')\nm = os.environ.get('AGENT_KNOB')\n")
    assert len(violations(tmp_path, MD, [rel])) == 2  # without the import both count
    got = violations(tmp_path, MD, [rel], imports=["drop"])
    assert len(got) == 1 and "op.py:3" in got[0], got


def test_lint_skips_committed_env_reads_in_hooks_but_not_in_tt(tmp_path):
    """F289 (DeepSeek-V4.1 PB.1 attempt 2, 2026-11-19): an agent adding a name to batch_call_settings' tuple was failed
    for that function's committed read of the run's environment (hooks.py:1397); a read it adds still counts, and a
    committed read in tt/ still counts (F106's model-code rule)."""
    import subprocess

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    hooks, model = f"{MD}/bringup/hooks.py", f"{MD}/tt/attention.py"
    for rel, text in ((hooks, "import os\nenv = os.environ\n"), (model, "import os\nos.getenv('Q')\n")):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    git("init", "-q")
    git("-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "base")
    (tmp_path / hooks).write_text("import os\nenv = os.environ\nx = os.getenv('NEW')\n")
    got = violations(tmp_path, MD, [hooks, model])
    assert sorted(v.split(": ")[0] for v in got) == sorted([f"{hooks}:3", f"{model}:2"])


def test_lint_carries_a_copied_forks_old_env_reads_into_its_namespace_copy(tmp_path):
    """F329: a file copied into a model namespace folder (fork_op.py --from) keeps the original's env reads without a
    refusal; a read the copy adds is still refused."""
    import subprocess

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    src = tmp_path / "ttnn/ttnn/bringup/op_ttnn/device/plan.cpp"
    src.parent.mkdir(parents=True)
    src.write_text('if (std::getenv("OP_EMULE") != nullptr) { simple(); }\n')
    git("init", "-q")
    git("-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "legacy fork")
    dst = tmp_path / "ttnn/ttnn/bringup/ds41/op/device/plan.cpp"
    dst.parent.mkdir(parents=True)
    dst.write_text('if (std::getenv("OP_EMULE") != nullptr) { simple(); }\nint k = atoi(std::getenv("OP_NEW"));\n')
    got = violations(tmp_path, MD, ["ttnn/ttnn/bringup/ds41/op/device/plan.cpp"])
    assert len(got) == 1 and got[0].startswith("ttnn/ttnn/bringup/ds41/op/device/plan.cpp:2:"), got


def test_lint_finds_a_renamed_copys_original_through_its_recorded_origin(tmp_path):
    """F334: F329 matched a copy's original by file name only, so a renamed copy kept being flagged (DeepSeek-V4.1 DS.4:
    ds41/host/expert_upload.py, copied from flat_routed_expert_ttnn/bank_major.py). A line is also already there when it
    is verbatim in a file at base under the origin folder that the copy's README / CHANGELOG (fork_op.py's "copied
    from" line) or the file's own header records; a read the copy adds, or one in a file with no origin, still counts.
    """
    import subprocess

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    read = 'if (std::getenv("OP_EMULE") != nullptr) { simple(); }'
    pyread = "if not os.environ.get(LIMIT_ENV):"
    for rel, text in (
        ("ttnn/ttnn/bringup/op_ttnn/device/plan.cpp", read + "\n"),
        ("ttnn/ttnn/bringup/old_ttnn/bank.py", f"import os\n\ndef up():\n    {pyread}\n        pass\n"),
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    git("init", "-q")
    git("-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "legacy forks")
    ns = tmp_path / "ttnn/ttnn/bringup/ds41"
    (ns / "op/device").mkdir(parents=True)
    (ns / "namespace_nanobind.cpp").write_text("// ns\n")
    (ns / "op/README.md").write_text(
        "# op\n\n## Origin\ncopied from the legacy flat fork `ttnn/ttnn/bringup/op_ttnn` @ `abc`.\n"
    )
    (ns / "op/device/planner.cpp").write_text(read + '\nint k = atoi(std::getenv("OP_NEW"));\n')  # renamed copy
    (ns / "host").mkdir()
    upload = '"""Upload window (copied from `ttnn/ttnn/bringup/old_ttnn/bank.py`)."""\nimport os\n\n'
    (ns / "host/upload.py").write_text(upload + f"def up():\n    {pyread}\n        pass\n")
    (ns / "host/other.py").write_text(f"import os\n\ndef up():\n    {pyread}\n        pass\n")  # no origin recorded
    files = [f"ttnn/ttnn/bringup/ds41/{f}" for f in ("op/device/planner.cpp", "host/upload.py", "host/other.py")]
    got = sorted(v.split(": ")[0] for v in violations(tmp_path, MD, files))
    assert got == ["ttnn/ttnn/bringup/ds41/host/other.py:4", "ttnn/ttnn/bringup/ds41/op/device/planner.cpp:2"], got
