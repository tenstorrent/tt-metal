"""F366 (owner 2026-12-16, DeepSeek-V4.1 GL.5): the determinism unit re-runs only when the code it runs changed, never
because another test file of the gate did. Its kept-unit key counts the framework's determinism test as its only test
module (helpers, conftest and the model's code still count)."""

from models.demos.common.bringup.core import gate as G
from models.demos.common.bringup.core import stamps


def _write(repo, rel, text):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_the_determinism_unit_is_named_by_with_determinism():
    assert G.is_determinism_unit("GL.5#test_determinism")
    assert not G.is_determinism_unit("GL.5#test_long_golden_l02")
    assert not G.is_determinism_unit("GL.5")


def test_another_gate_test_changing_keeps_the_determinism_key_and_model_code_changes_it(sandbox):
    repo = sandbox.repo
    _write(repo, "src/tests/test_gate_one.py", "x = 1\n")
    _write(repo, "src/model.py", "def f():\n    return 1\n")
    det = lambda: stamps.under_test_key(repo, sandbox.spec, ["src"], tests={G.DETERMINISM_FILE})  # noqa: E731
    own = lambda: stamps.under_test_key(repo, sandbox.spec, ["src"], tests={"src/tests/test_gate_one.py"})  # noqa: E731
    d0, o0 = det(), own()
    _write(repo, "src/tests/test_gate_one.py", "x = 2\n")  # the gate's other test changed
    assert det() == d0 and own() != o0
    _write(repo, "src/model.py", "def f():\n    return 2\n")  # the code it runs changed
    assert det() != d0
