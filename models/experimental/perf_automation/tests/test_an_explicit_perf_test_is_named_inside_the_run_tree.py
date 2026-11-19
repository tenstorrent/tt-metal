"""An explicit --perf-test typed against the operator's checkout must resolve inside the run's own tree."""

from models.experimental.perf_automation.agent.before_loop import _explicit_perf_in_tree

_MODEL = "some_model"


def _roots(tmp_path):
    tree = tmp_path / "tree"
    model = tree / "models" / "demos" / _MODEL
    model.mkdir(parents=True)
    return tree, model


def test_an_absolute_path_from_another_checkout_lands_in_this_tree(tmp_path):
    tree, model = _roots(tmp_path)
    other = tmp_path / "operator" / "models" / "demos" / _MODEL / "tests" / "test_perf.py"
    got = _explicit_perf_in_tree(str(other), model, model, tree)
    assert got == f"models/demos/{_MODEL}/tests/test_perf.py"


def test_a_tt_root_relative_path_stays_in_this_tree(tmp_path):
    tree, model = _roots(tmp_path)
    got = _explicit_perf_in_tree(f"models/demos/{_MODEL}/tests/test_perf.py", model, model, tree)
    assert got == f"models/demos/{_MODEL}/tests/test_perf.py"


def test_a_path_without_the_model_dir_is_left_alone(tmp_path):
    tree, model = _roots(tmp_path)
    assert _explicit_perf_in_tree("elsewhere/test_perf.py", model, model, tree) == "elsewhere/test_perf.py"
    assert _explicit_perf_in_tree("", model, model, tree) == ""
