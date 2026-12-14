# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F327 (owner 2026-12-03): model-scoped forks. Every model has its own fork folder ttnn/ttnn/bringup/<ns>/ (the spec's
forks.namespace), registered as ttnn.bringup.<ns>.<op>; an op enters it only as a copy (fork_op.py --model <ns>, from
stock TTNN or --from a bring-up op); the orchestrator refuses a scoped model's step that names another ttnn.bringup op
or changes another fork folder. No device, no build."""

import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

from models.demos.common.bringup.core.spec import CODE_ROOT, Spec
from models.demos.common.bringup.testing import fork_cases, fork_scope, fork_suite, ops_lint

FORKS = CODE_ROOT / "ttnn" / "ttnn" / "bringup"


def git(repo: Path, *args) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def commit_all(repo: Path, msg="x"):
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", msg)


def init_repo(repo: Path):
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "-q", "-b", "main")


# ---------------------------------------------------------------- the spec field


def write_spec(path: Path, model: str, ns, model_dir=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {"model": model, "model_dir": model_dir or f"models/demos/{model}"}
    if ns is not None:
        d["forks"] = {"namespace": ns}
    path.write_text(yaml.safe_dump(d))


def test_spec_forks_namespace_is_validated(fx, tmp_path):
    def errs(**over):
        return Spec.load(fx(**over)).validate()

    assert errs() == []  # no forks key: unscoped, nothing checked
    assert errs(forks={"namespace": "ds41"}) == []
    for bad in ("DS41", "ds-41", "4ds", "", "class", "bringup", "a_very_long_namespace_name", 41):
        assert any("forks.namespace" in e for e in errs(forks={"namespace": bad})), bad
    assert any("forks must be" in e for e in errs(forks="ds41"))
    assert any("forks must be" in e for e in errs(forks={"namespace": "ds41", "extra": 1}))

    repo = tmp_path / "repo"
    # a legacy flat fork's folder name is refused; a model namespace folder of that name is fine
    (repo / "ttnn/ttnn/bringup/sdpa").mkdir(parents=True)
    assert any("legacy fork" in e for e in errs(forks={"namespace": "sdpa"}))
    (repo / "ttnn/ttnn/bringup/ds41").mkdir(parents=True)
    (repo / "ttnn/ttnn/bringup/ds41/namespace_nanobind.cpp").write_text("")
    assert errs(forks={"namespace": "ds41"}) == []

    # unique across models/demos/*/bringup specs; the model's own seeded ledger spec shares it
    write_spec(repo / "models/demos/fixture/bringup/ledgers/galaxy_8x4-full/spec.yaml", "fixture", "ds41")
    write_spec(repo / "models/demos/plain/bringup/spec.yaml", "plain", None)
    assert errs(forks={"namespace": "ds41"}) == []
    write_spec(repo / "models/demos/other/bringup/spec.yaml", "other", "ds41")
    e = errs(forks={"namespace": "ds41"})
    assert any("already other's" in x and "models/demos/other/bringup/spec.yaml" in x for x in e), e
    assert errs(forks={"namespace": "glm"}) == []


# ---------------------------------------------------------------- fork_op.py (temp tree, no build)

LEGACY_INDEX = """# Derived TTNN ops (bring-up forks)

## Model forks

One section per model namespace.

## Retired forks

- retired `ttnn.bringup.old` -> `ttnn.old`.

## Legacy flat forks

- `ttnn.bringup.legacy_op` (legacy_op): the legacy op.
  Consider instead of: ttnn.legacy_stock. -> legacy_op/README.md
- `ttnn.bringup.py_op` (py_op_ttnn): a Python op.
  Consider instead of: ttnn.py_stock. -> py_op_ttnn/README.md
"""

LEGACY_INIT = """PYTHON_OPS = {
    "py_op": ("py_op_ttnn", "py_op"),
    "other_py": ("other_ttnn", "other_py"),
}
"""

STOCK = "ttnn/cpp/ttnn/operations/experimental/toy/toy_op"


def files(root: Path, tree: dict):
    for rel, text in tree.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def fork_tree(root: Path) -> None:
    """A repo with the real registration files, one stock op, one legacy C++ fork, one legacy Python fork."""
    init_repo(root)
    reg = (FORKS / "bringup_nanobind.cpp").read_text()
    reg = reg.replace(
        "    // END FORKED OPS (fork_op.py)\n",
        "    ::ttnn::operations::bringup::legacy_op::detail::bind_legacy_op(mod);\n    // END FORKED OPS (fork_op.py)\n",
    )
    s = STOCK
    files(
        root,
        {
            "ttnn/ttnn/bringup/bringup_nanobind.cpp": reg,
            "ttnn/ttnn/bringup/INDEX.md": LEGACY_INDEX,
            "ttnn/ttnn/bringup/__init__.py": LEGACY_INIT,
            # stock op
            f"{s}/CMakeLists.txt": "add_library(ttnn_op_experimental_toy_op ${LIB_TYPE})\n"
            "add_library(TTNN::Ops::Experimental::ToyOp ALIAS ttnn_op_experimental_toy_op)\n"
            "TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_toy_op)\n"
            "target_sources(ttnn_op_experimental_toy_op PRIVATE toy_op.cpp device/toy_device_operation.cpp)\n",
            f"{s}/toy_op.hpp": "namespace ttnn::operations::experimental::toy {\nint toy_op(int x);\n}"
            "  // namespace ttnn::operations::experimental::toy\n",
            f"{s}/toy_op.cpp": f'#include "{s}/toy_op.hpp"\n'
            "namespace ttnn::operations::experimental::toy {\nint toy_op(int x) { return ttnn::prim::toy_prim(x); }\n}"
            "  // namespace ttnn::operations::experimental::toy\n",
            f"{s}/device/toy_device_operation.cpp": "namespace ttnn::prim {\nint toy_prim(int x) { return x; }\n}"
            "  // namespace ttnn::prim\n"
            f'const char* K = "{s}/device/kernels/k.cpp";\n',
            f"{s}/device/kernels/k.cpp": "void kernel_main() {}\n",
            f"{s}/toy_op_nanobind.hpp": "namespace ttnn::operations::experimental::toy::detail {\n"
            "void bind_toy_op(nb::module_& mod);\n}  // namespace ttnn::operations::experimental::toy::detail\n",
            f"{s}/toy_op_nanobind.cpp": 'ttnn::bind_function<"toy_op", "ttnn.experimental.toy.">(mod);\n',
            # legacy C++ fork
            "ttnn/ttnn/bringup/legacy_op/CMakeLists.txt": "add_library(ttnn_op_bringup_legacy_op ${LIB_TYPE})\n"
            "add_library(TTNN::Ops::Bringup::LegacyOp ALIAS ttnn_op_bringup_legacy_op)\n"
            "target_sources(ttnn_op_bringup_legacy_op PRIVATE ${TTNN_OP_BRINGUP_LEGACY_OP_SRCS})\n"
            "install(DIRECTORY x DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/ttnn/bringup/legacy_op\n)\n",
            "ttnn/ttnn/bringup/legacy_op/sources.cmake": "set(TTNN_OP_BRINGUP_LEGACY_OP_SRCS legacy_op.cpp)\n",
            "ttnn/ttnn/bringup/legacy_op/README.md": "# old readme\n",
            "ttnn/ttnn/bringup/legacy_op/legacy_op.cpp": '#include "../../../cpp/ttnn/common.hpp"\n'
            '#include "device/dev.hpp"\n'
            "namespace ttnn::operations::bringup::legacy_op {\n"
            "int legacy_op(int x) { return ttnn::prim::bringup::legacy_prim(x); }\n"
            "}  // namespace ttnn::operations::bringup::legacy_op\n"
            'const char* K = "ttnn/ttnn/bringup/legacy_op/device/kernels/k.cpp";\n'
            'auto c = import_("ttnn.bringup._contract");\n',
            "ttnn/ttnn/bringup/legacy_op/device/dev.hpp": "namespace ttnn::prim::bringup {\nint legacy_prim(int x);\n}"
            "  // namespace ttnn::prim::bringup\n",
            "ttnn/ttnn/bringup/legacy_op/legacy_op_nanobind.hpp": "namespace ttnn::operations::bringup::legacy_op::detail {\n"
            "void bind_legacy_op(nb::module_& mod);\n}  // namespace ttnn::operations::bringup::legacy_op::detail\n",
            "ttnn/ttnn/bringup/legacy_op/legacy_op_nanobind.cpp": "namespace ttnn::operations::bringup::legacy_op::detail {\n"
            "void bind_legacy_op(nb::module_& mod) {\n"
            '    ttnn::bind_function<"legacy_op", "ttnn.bringup.">(mod);\n'
            '    nb::enum_<Mode>(mod, "LegacyMode");\n}\n'
            "}  // namespace ttnn::operations::bringup::legacy_op::detail\n",
            "ttnn/ttnn/bringup/legacy_op/tests/test_legacy_op.py": "import ttnn\n"
            "y = ttnn.bringup.legacy_op(x, mode=ttnn.bringup.LegacyMode.A)\n"
            "z = ttnn.bringup.other_op(x)\n",
            "ttnn/ttnn/bringup/legacy_op/tests/source.yaml": "swap:\n  ttnn.legacy_stock: ttnn.bringup.legacy_op\n",
            # legacy Python fork
            "ttnn/ttnn/bringup/py_op_ttnn/__init__.py": "from .op import py_op\n",
            "ttnn/ttnn/bringup/py_op_ttnn/op.py": "def py_op(x):\n    return x\n",
            "ttnn/ttnn/bringup/py_op_ttnn/tests/test_py_op.py": "from ttnn.bringup.py_op_ttnn.op import py_op\n"
            "y = ttnn.bringup.py_op(x)\n",
            # the spec that declares ds41
            "models/demos/dsmodel/bringup/spec.yaml": "model: dsmodel\nforks: {namespace: ds41}\n",
        },
    )
    commit_all(root, "init")


@pytest.fixture
def fork_op():
    spec = importlib.util.spec_from_file_location("fork_op_under_test", FORKS / "fork_op.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fork_op_from_stock_writes_the_model_folder_and_its_registration(tmp_path, fork_op):
    root = tmp_path / "repo"
    fork_tree(root)
    assert fork_op.main([STOCK, "--model", "ds41", "--task", "T.1"], root=root) == 0
    b = root / "ttnn/ttnn/bringup"
    d = b / "ds41/toy_op"
    cm = (d / "CMakeLists.txt").read_text()
    assert "add_library(ttnn_op_bringup_ds41_toy_op ${LIB_TYPE})" in cm
    assert "add_library(TTNN::Ops::Bringup::Ds41::ToyOp ALIAS ttnn_op_bringup_ds41_toy_op)" in cm
    assert "namespace ttnn::operations::bringup::ds41 {" in (d / "toy_op.cpp").read_text()
    assert '#include "toy_op.hpp"' in (d / "toy_op.cpp").read_text()
    dev = (d / "device/toy_device_operation.cpp").read_text()
    assert "namespace ttnn::prim::bringup::ds41 {" in dev  # nested: no clash with the stock op at link time
    assert '"ttnn/ttnn/bringup/ds41/toy_op/device/kernels/k.cpp"' in dev
    assert "ttnn::prim::bringup::ds41::toy_prim" in (d / "toy_op.cpp").read_text()
    assert '"ttnn.bringup.ds41."' in (d / "toy_op_nanobind.cpp").read_text()
    assert "ttnn.experimental.toy.toy_op: ttnn.bringup.ds41.toy_op" in (d / "tests/source.yaml").read_text()
    readme = (d / "README.md").read_text()
    assert "## Origin" in readme and STOCK in readme and "dsmodel only" in readme
    assert all(s in readme for s in ops_lint.SECTIONS)
    # the model's namespace folder and its registration
    ns = (b / "ds41/namespace_nanobind.cpp").read_text()
    assert "namespace ttnn::operations::bringup::ds41::detail {\nvoid bind_toy_op(nb::module_& mod);" in ns
    assert "    ::ttnn::operations::bringup::ds41::detail::bind_toy_op(mod);" in ns
    assert "namespace ttnn::bringup::ds41 {" in ns
    assert "ttnn_op_bringup_ds41_${dir}" in (b / "ds41/CMakeLists.txt").read_text()
    assert "BRINGUP_NAMESPACE_TARGETS" in (b / "ds41/CMakeLists.txt").read_text()
    assert 'NAMESPACE = "ds41"' in (b / "ds41/__init__.py").read_text()
    reg = (b / "bringup_nanobind.cpp").read_text()
    assert reg.count("namespace ttnn::bringup::ds41 {\nvoid py_module(nb::module_& mod);\n}") == 1
    assert 'auto sub = mod.def_submodule("ds41"' in reg and "::ttnn::bringup::ds41::py_module(sub);" in reg
    # INDEX.md: the model's section above the retired list, read by ops_lint
    idx = (b / "INDEX.md").read_text()
    assert idx.index("### `ttnn.bringup.ds41.*` (ds41/): dsmodel") < idx.index("## Retired forks")
    parsed = ops_lint.parse_index(idx)
    assert parsed["ds41/toy_op"]["op"] == "ttnn.bringup.ds41.toy_op"
    assert parsed["legacy_op"]["op"] == "ttnn.bringup.legacy_op"  # the legacy list stays
    assert "ds41/toy_op" in ops_lint.op_folders(b) and "legacy_op" in ops_lint.op_folders(b)
    assert ops_lint.doc_problems(b, ["ds41/toy_op"]) == []
    # the source is untouched; a second fork of the same op is refused
    assert git(root, "status", "--short", STOCK) == ""
    with pytest.raises(SystemExit, match="exists"):
        fork_op.main([STOCK, "--model", "ds41", "--task", "T.1"], root=root)


def test_fork_op_from_a_legacy_fork_and_from_another_models_copy(tmp_path, fork_op):
    root = tmp_path / "repo"
    fork_tree(root)
    b = root / "ttnn/ttnn/bringup"
    assert fork_op.main(["--from", "ttnn/ttnn/bringup/legacy_op", "--model", "ds41", "--task", "T.2"], root=root) == 0
    d = b / "ds41/legacy_op"
    cpp = (d / "legacy_op.cpp").read_text()
    assert "namespace ttnn::operations::bringup::ds41::legacy_op {" in cpp
    assert "ttnn::prim::bringup::ds41::legacy_prim" in cpp
    assert '"ttnn/ttnn/bringup/ds41/legacy_op/device/kernels/k.cpp"' in cpp
    assert '#include "../../../../cpp/ttnn/common.hpp"' in cpp  # leaves the folder: one level deeper now
    assert '#include "device/dev.hpp"' in cpp  # inside the folder: unchanged
    assert '"ttnn.bringup._contract"' in cpp  # the shared helper stays
    assert "namespace ttnn::prim::bringup::ds41 {" in (d / "device/dev.hpp").read_text()
    assert '"ttnn.bringup.ds41."' in (d / "legacy_op_nanobind.cpp").read_text()
    cm = (d / "CMakeLists.txt").read_text()
    assert "add_library(ttnn_op_bringup_ds41_legacy_op ${LIB_TYPE})" in cm
    assert "TTNN::Ops::Bringup::Ds41::LegacyOp ALIAS" in cm
    assert "${TTNN_OP_BRINGUP_DS41_LEGACY_OP_SRCS}" in cm
    assert "tt-metalium/ttnn/ttnn/bringup/ds41/legacy_op\n" in cm
    assert "set(TTNN_OP_BRINGUP_DS41_LEGACY_OP_SRCS" in (d / "sources.cmake").read_text()
    test = (d / "tests/test_legacy_op.py").read_text()
    assert "ttnn.bringup.ds41.legacy_op(x, mode=ttnn.bringup.ds41.LegacyMode.A)" in test  # its own names follow
    assert "ttnn.bringup.other_op(x)" in test  # another op: left, and printed
    assert "ttnn.bringup.ds41.legacy_op" in (d / "tests/source.yaml").read_text()
    readme = (d / "README.md").read_text()
    assert "## Origin" in readme and "legacy flat fork `ttnn/ttnn/bringup/legacy_op`" in readme
    assert "a copy to extend" in readme and "old readme" not in readme
    ns = (b / "ds41/namespace_nanobind.cpp").read_text()
    assert "    ::ttnn::operations::bringup::ds41::legacy_op::detail::bind_legacy_op(mod);" in ns
    idx = ops_lint.parse_index((b / "INDEX.md").read_text())
    assert idx["ds41/legacy_op"] == {"op": "ttnn.bringup.ds41.legacy_op", "consider": ["ttnn.legacy_stock"]}
    assert git(root, "status", "--short", "ttnn/ttnn/bringup/legacy_op") == ""  # the legacy fork is untouched

    # a legacy Python op, used as-is
    assert (
        fork_op.main(
            ["--from", "ttnn/ttnn/bringup/py_op_ttnn", "--model", "ds41", "--task", "T.3", "--as-is"], root=root
        )
        == 0
    )
    assert fork_op.python_ops(b / "ds41/__init__.py") == {"py_op": ("py_op_ttnn", "py_op")}
    assert "a copy used as-is" in (b / "ds41/py_op_ttnn/README.md").read_text()
    t = (b / "ds41/py_op_ttnn/tests/test_py_op.py").read_text()
    assert "from ttnn.bringup.ds41.py_op_ttnn.op import py_op" in t and "ttnn.bringup.ds41.py_op(x)" in t
    # renamed (a package: its module path follows the folder)
    assert (
        fork_op.main(
            ["--from", "ttnn/ttnn/bringup/py_op_ttnn", "--model", "glm", "--task", "G", "--name", "py_op_pkg"],
            root=root,
        )
        == 0
    )
    assert fork_op.python_ops(b / "glm/__init__.py") == {"py_op": ("py_op_pkg", "py_op")}
    t = (b / "glm/py_op_pkg/tests/test_py_op.py").read_text()
    assert "from ttnn.bringup.glm.py_op_pkg.op import py_op" in t and "ttnn.bringup.glm.py_op(x)" in t
    assert (b / "bringup_nanobind.cpp").read_text().count("::ttnn::bringup::ds41::py_module(sub);") == 1

    # another model copies ds41's copy, under a clean name
    assert (
        fork_op.main(
            ["--from", "ttnn/ttnn/bringup/ds41/legacy_op", "--model", "glm", "--task", "G.1", "--name", "lop"],
            root=root,
        )
        == 0
    )
    g = b / "glm/lop"
    for f in ("legacy_op.cpp", "device/dev.hpp", "legacy_op_nanobind.cpp", "CMakeLists.txt", "sources.cmake"):
        text = (g / f).read_text()
        assert "ds41" not in text and "DS41" not in text and "Ds41" not in text, f
    assert "namespace ttnn::operations::bringup::glm::legacy_op {" in (g / "legacy_op.cpp").read_text()
    assert "add_library(ttnn_op_bringup_glm_lop ${LIB_TYPE})" in (g / "CMakeLists.txt").read_text()
    assert "ttnn.bringup.glm.legacy_op(" in (g / "tests/test_legacy_op.py").read_text()
    assert (
        "::ttnn::operations::bringup::glm::legacy_op::detail::bind_legacy_op(mod);"
        in (b / "glm/namespace_nanobind.cpp").read_text()
    )
    assert "ds41's copy `ttnn/ttnn/bringup/ds41/legacy_op`" in (g / "README.md").read_text()
    assert (b / "INDEX.md").read_text().count("### `ttnn.bringup.glm.*` (glm/): glm") == 1  # no spec declares glm


def test_fork_op_refusals(tmp_path, fork_op):
    root = tmp_path / "repo"
    fork_tree(root)
    run = lambda *a: fork_op.main(list(a), root=root)
    with pytest.raises(SystemExit, match="identifier"):
        run(STOCK, "--model", "DS-41", "--task", "T")
    with pytest.raises(SystemExit, match="legacy fork folder"):
        run(STOCK, "--model", "legacy_op", "--task", "T")
    with pytest.raises(SystemExit, match="one source"):
        run(STOCK, "--from", "ttnn/ttnn/bringup/legacy_op", "--model", "ds41", "--task", "T")
    with pytest.raises(SystemExit, match="not a bring-up op folder"):
        run("--from", STOCK, "--model", "ds41", "--task", "T")
    run("--from", "ttnn/ttnn/bringup/legacy_op", "--model", "ds41", "--task", "T")
    with pytest.raises(SystemExit, match="already ds41's own op"):
        run("--from", "ttnn/ttnn/bringup/ds41/legacy_op", "--model", "ds41", "--task", "T", "--name", "x")
    with pytest.raises(SystemExit, match="not a bring-up op folder"):
        run("--from", "ttnn/ttnn/bringup/ds41", "--model", "glm", "--task", "T")
    with pytest.raises(SystemExit, match="would shadow the op"):
        run("--from", "ttnn/ttnn/bringup/py_op_ttnn", "--model", "ds41", "--task", "T", "--name", "py_op")


def test_the_build_and_python_registration_know_model_namespaces():
    cm = (FORKS / "CMakeLists.txt").read_text()
    assert "namespace_nanobind.cpp" in cm and "BRINGUP_NAMESPACE_TARGETS" in cm
    reg = (FORKS / "bringup_nanobind.cpp").read_text()
    assert reg.count("// BEGIN MODEL NAMESPACES (fork_op.py)") == 2 and reg.count("// END MODEL NAMESPACES") == 2
    assert "namespace_nanobind.cpp" in (FORKS / "__init__.py").read_text()  # ttnn.bringup.<ns> imports the package
    assert "_attach_bringup_submodules" in (CODE_ROOT / "ttnn/ttnn/__init__.py").read_text()


def test_fork_cases_and_fork_suite_find_a_namespaces_forks(tmp_path, monkeypatch, fork_op):
    root = tmp_path / "repo"
    fork_tree(root)
    fork_op.main([STOCK, "--model", "ds41", "--task", "T.1"], root=root)
    fork_op.main(["--from", "ttnn/ttnn/bringup/py_op_ttnn", "--model", "ds41", "--task", "T.3"], root=root)
    b = root / "ttnn/ttnn/bringup"
    (b / "ds41/toy_op/toy_op_nanobind.cpp").write_text('ttnn::bind_function<"toy_op", "ttnn.bringup.ds41.">(mod);\n')
    monkeypatch.setattr(fork_cases, "FORKS", b)
    monkeypatch.setattr(fork_suite, "FORKS", b)
    m = fork_cases.op_to_fork()
    assert m["ttnn.bringup.ds41.toy_op"] == "ds41/toy_op" and m["ttnn.bringup.ds41.py_op"] == "ds41/py_op_ttnn"
    assert m["ttnn.bringup.py_op"] == "py_op_ttnn"
    assert "ds41/toy_op" in fork_suite.all_forks() and "legacy_op" in fork_suite.all_forks()


# ---------------------------------------------------------------- the lint


@pytest.fixture
def scoped_repo(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    files(
        repo,
        {
            "models/demos/m/tt/a.py": "import ttnn\ny = ttnn.bringup.rms_norm(x)\n",
            "ttnn/ttnn/bringup/ds41/namespace_nanobind.cpp": "",
            "ttnn/ttnn/bringup/glm/namespace_nanobind.cpp": "",
            "ttnn/ttnn/bringup/glm/op/op.cpp": "int a;\n",
            "ttnn/ttnn/bringup/sdpa/sdpa.cpp": "int b;\n",
            "ttnn/ttnn/bringup/INDEX.md": "# x\n",
        },
    )
    commit_all(repo)
    return repo


def test_lint_allows_own_namespace_and_refuses_foreign_calls(scoped_repo):
    repo = scoped_repo
    (repo / "models/demos/m/tt/a.py").write_text(
        "import ttnn\n"
        "y = ttnn.bringup.rms_norm(x)\n"  # an existing line: not this step's
        "z = ttnn.bringup.ds41.mhc_post(x, mode=ttnn.bringup.ds41.Mode.A)\n"  # own namespace: allowed
        "w = ttnn.bringup.glm.mhc_post(x)\n"  # another model's namespace
        "v = ttnn.bringup.sdpa(x)\n"  # a legacy flat fork
        "from ttnn.bringup.mhc_post_ttnn import mhc_post\n"
        "import ttnn.bringup.ds41.mhc_post\n"  # own: allowed
        "s = 'ttnn.bringup.sdpa(x) in a string'  # ttnn.bringup.sdpa in a comment\n"
        "u = ttnn.add(a, b)\n"  # stock: allowed
        "f = getattr(ttnn.bringup, name)\n"  # hides which op
    )
    (repo / "models/demos/m/tests").mkdir()
    (repo / "models/demos/m/tests/test_x.py").write_text("from ttnn.bringup import embedding\n")
    changed = ["models/demos/m/tt/a.py", "models/demos/m/tests/test_x.py"]
    bad = fork_scope.violations(repo, "models/demos/m", "ds41", changed)
    lines = sorted(b.split(": refused")[0] for b in bad)
    assert lines == [
        "models/demos/m/tests/test_x.py:1",
        "models/demos/m/tt/a.py:10",
        "models/demos/m/tt/a.py:4",
        "models/demos/m/tt/a.py:5",
        "models/demos/m/tt/a.py:6",
    ], bad
    assert all("a scoped model calls only its own forks (ttnn.bringup.ds41.*)" in b for b in bad)
    assert any("uses ttnn.bringup.glm" in b for b in bad) and any("uses ttnn.bringup.sdpa" in b for b in bad)
    # the full scan (fork_scope --spec) also lists the existing line
    full = fork_scope.full_scan(repo, "models/demos/m", "ds41")
    assert any(b.startswith("models/demos/m/tt/a.py:2:") for b in full) and len(full) == len(bad) + 1


def test_lint_refuses_edits_of_foreign_fork_folders(scoped_repo):
    repo = scoped_repo
    (repo / "ttnn/ttnn/bringup/glm/op/op.cpp").write_text("int a;\nint c;\n")
    (repo / "ttnn/ttnn/bringup/sdpa/sdpa.cpp").write_text("int z;\n")
    files(
        repo,
        {
            "ttnn/ttnn/bringup/ds41/op/op.cpp": "int own;\n",
            "ttnn/ttnn/bringup/newflat/x.cpp": "int n;\n",
            "ttnn/ttnn/bringup/INDEX.md": "# x\n- entry\n",
        },
    )
    changed = [
        "ttnn/ttnn/bringup/glm/op/op.cpp",
        "ttnn/ttnn/bringup/sdpa/sdpa.cpp",
        "ttnn/ttnn/bringup/ds41/op/op.cpp",
        "ttnn/ttnn/bringup/newflat/x.cpp",
        "ttnn/ttnn/bringup/INDEX.md",
    ]
    bad = fork_scope.violations(repo, "models/demos/m", "ds41", changed)
    assert len(bad) == 3, bad
    assert any(b.startswith("ttnn/ttnn/bringup/glm/op/op.cpp:2: refused") and "another model's" in b for b in bad)
    assert any(b.startswith("ttnn/ttnn/bringup/sdpa/sdpa.cpp:1: refused") and "legacy flat fork" in b for b in bad)
    assert any(b.startswith("ttnn/ttnn/bringup/newflat/x.cpp:1: refused") for b in bad)
    assert all("changes only its own fork folder ttnn/ttnn/bringup/ds41/" in b for b in bad)


def test_a_task_with_legacy_fork_edits_may_change_a_legacy_fork_only(scoped_repo):
    """F353 (DeepSeek-V4.1 MG.1, 2026-12-14): a merge of main renamed LLK's SrcA / SrcB; the legacy sdpa fork, compiled in
    the same build, needed the same one-word fix. legacy_fork_edits lets that task change legacy flat forks; another
    model's namespace folder stays refused, and a task without the key is refused as before."""
    repo = scoped_repo
    (repo / "ttnn/ttnn/bringup/glm/op/op.cpp").write_text("int a;\nint c;\n")
    (repo / "ttnn/ttnn/bringup/sdpa/sdpa.cpp").write_text("int z;\n")
    changed = ["ttnn/ttnn/bringup/glm/op/op.cpp", "ttnn/ttnn/bringup/sdpa/sdpa.cpp"]
    bad = fork_scope.violations(repo, "models/demos/m", "ds41", changed, legacy_edits=True)
    assert len(bad) == 1 and bad[0].startswith("ttnn/ttnn/bringup/glm/op/op.cpp:2: refused"), bad
    bad = fork_scope.violations(repo, "models/demos/m", "ds41", changed)
    assert len(bad) == 2, bad


def test_lint_lets_a_move_retire_a_legacy_fork_only_its_model_used(scoped_repo):
    """F328: a legacy flat fork deleted whole by the move into <ns>/ passes when no other model calls it; deleting
    one another model still calls, or editing a legacy fork in place, stays refused."""
    import shutil

    repo = scoped_repo
    files(
        repo,
        {
            "ttnn/ttnn/bringup/emb/emb.cpp": "int e;\n",
            "models/demos/other/tt/b.py": "import ttnn\nttnn.bringup.sdpa(x)\n",
        },
    )
    commit_all(repo)
    shutil.rmtree(repo / "ttnn/ttnn/bringup/emb")  # only models/demos/m used it (nobody here calls it)
    shutil.rmtree(repo / "ttnn/ttnn/bringup/sdpa")  # models/demos/other still calls ttnn.bringup.sdpa
    changed = ["ttnn/ttnn/bringup/emb/emb.cpp", "ttnn/ttnn/bringup/sdpa/sdpa.cpp"]
    bad = fork_scope.violations(repo, "models/demos/m", "ds41", changed)
    assert len(bad) == 1 and bad[0].startswith("ttnn/ttnn/bringup/sdpa/sdpa.cpp:1: refused"), bad


def test_op_lint_skips_a_namespaces_shared_folders(tmp_path):
    """F328: <ns>/common (shared kernel headers) and <ns>/host (host helpers) are not ops: no README / INDEX asked."""
    root = tmp_path / "ttnn" / "ttnn" / "bringup"
    files(
        tmp_path,
        {
            "ttnn/ttnn/bringup/ds41/namespace_nanobind.cpp": "",
            "ttnn/ttnn/bringup/ds41/common/kernels/h.hpp": "",
            "ttnn/ttnn/bringup/ds41/host/x.py": "",
        },
    )
    assert not [o for o in ops_lint.op_folders(root) if o.endswith(("/common", "/host"))]
    ch = ["ttnn/ttnn/bringup/ds41/common/kernels/h.hpp", "ttnn/ttnn/bringup/ds41/host/x.py"]
    assert ops_lint.changed_folders(root, ch) == []


def test_lint_leaves_an_unscoped_model_alone(scoped_repo):
    repo = scoped_repo
    (repo / "models/demos/m/tt/a.py").write_text("import ttnn\nw = ttnn.bringup.glm.mhc_post(x)\n")
    (repo / "ttnn/ttnn/bringup/sdpa/sdpa.cpp").write_text("int z;\n")
    changed = ["models/demos/m/tt/a.py", "ttnn/ttnn/bringup/sdpa/sdpa.cpp"]
    assert fork_scope.violations(repo, "models/demos/m", None, changed) == []
    assert fork_scope.violations(repo, "models/demos/m", "", changed) == []


def test_the_orchestrator_runs_the_lint_with_the_specs_namespace():
    src = (CODE_ROOT / "models/demos/common/bringup/orchestrator.py").read_text()
    i = src.index("fork_scope.violations(")
    assert 'self.spec.get("forks.namespace")' in src[i : i + 300] and 'f"fork scope: {v}"' in src[i - 200 : i]


def test_stock_lint_offers_other_models_ops_only_to_a_scoped_model(tmp_path):
    root = tmp_path / "ttnn" / "ttnn" / "bringup"
    root.mkdir(parents=True)
    (root / "INDEX.md").write_text(
        "## Model forks\n\n### `ttnn.bringup.glm.*` (glm/): g\n\n"
        "- `ttnn.bringup.glm.fast_gather` (glm/fast_gather): gather.\n"
        "  Consider instead of: ttnn.gather. -> glm/fast_gather/README.md\n"
    )
    tt = tmp_path / "models/demos/m/tt"
    tt.mkdir(parents=True)
    (tt / "g.py").write_text("y = ttnn.gather(x)\n")
    crumbs = tmp_path / "models/demos/m/bringup/BREADCRUMBS.md"
    crumbs.parent.mkdir(parents=True)
    crumbs.write_text("")
    files_ = ["models/demos/m/tt/g.py"]
    assert ops_lint.stock_problems(tmp_path, "models/demos/m", files_, crumbs, base=None) == []
    bad = ops_lint.stock_problems(tmp_path, "models/demos/m", files_, crumbs, base=None, ns="ds41")
    assert len(bad) == 1 and "ttnn.bringup.glm.fast_gather" in bad[0] and "fork_op.py --from" in bad[0]
