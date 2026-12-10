#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pydantic==2.14.4",
#     "pydantic-settings==2.15.0",
#     "tree-sitter==0.26.1",
#     "tree-sitter-cpp==0.23.4",
#     "tree-sitter-python==0.25.0",
# ]
# ///
"""Tests for check_deprecations.py: extraction, filtering, history, policy, and git integration.

Every git test builds a throwaway repository with fixed commit dates; nothing reads the real tree or loads TTNN.
"""

import contextlib
import datetime as dt
import io
import json
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import check_deprecations as cd

HEADER = "tt_metal/api/tt-metalium/widget.hpp"
OTHER_HEADER = "tt_metal/api/tt-metalium/gadget.hpp"
OPS = "ttnn/ttnn/ops.py"
BINDING = "ttnn/cpp/ttnn-nanobind/foo_nanobind.cpp"

_SAVED_ENV: dict[str, str | None] = {}
_ISOLATED_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_DIR": None,
    "GIT_INDEX_FILE": None,
    "GIT_WORK_TREE": None,
    "PRE_COMMIT_FROM_REF": None,
    "PRE_COMMIT_TO_REF": None,
}


def setUpModule():
    for key, value in _ISOLATED_ENV.items():
        _SAVED_ENV[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    for key in [k for k in os.environ if k.startswith("CHECK_DEPRECATIONS_")]:
        _SAVED_ENV[key] = os.environ.pop(key)


def tearDownModule():
    for key, value in _SAVED_ENV.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def when(date: str) -> dt.datetime:
    return dt.datetime.fromisoformat(date + "T12:00:00+00:00")


def cpp(path: str, source: str) -> cd.FileInventory:
    return cd.CppExtractor(path, textwrap.dedent(source).encode(), None, None).run()


def python(path: str, source: str) -> cd.FileInventory:
    return cd.PythonExtractor(path, textwrap.dedent(source).encode(), None, None).run()


def decls(inventory: cd.FileInventory, name: str) -> list[cd.Declaration]:
    return [d for d in inventory.declarations if d.qname.name == name]


def header(*body: str) -> str:
    return "#pragma once\nnamespace tt::tt_metal {\n" + "\n".join(body) + "\n}  // namespace tt::tt_metal\n"


class Repo:
    """A scratch repository whose commits have fixed author and committer dates."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True)
        self.git("init", "-q", "-b", "main")
        for key, value in (
            ("user.name", "Test"),
            ("user.email", "test@example.com"),
            ("commit.gpgsign", "false"),
            ("tag.gpgsign", "false"),
        ):
            self.git("config", key, value)

    def git(self, *args: str, date: str | None = None, check: bool = True) -> str:
        env = dict(os.environ)
        if date is not None:
            stamp = f"{date}T12:00:00+00:00"
            env.update(GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp)
        result = subprocess.run(["git", *args], cwd=self.root, env=env, capture_output=True, text=True, check=False)
        if check and result.returncode != 0:
            raise AssertionError(f"git {' '.join(args)} failed: {result.stderr}")
        return result.stdout.strip()

    def write(self, path: str, text: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def delete(self, path: str) -> None:
        (self.root / path).unlink()

    def commit(self, message: str, date: str, files: dict[str, str | None] | None = None) -> str:
        for path, text in (files or {}).items():
            if text is None:
                self.delete(path)
            else:
                self.write(path, text)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message, date=date)
        return self.git("rev-parse", "HEAD")

    def worktrees(self) -> list[str]:
        return [
            line for line in self.git("worktree", "list", "--porcelain").splitlines() if line.startswith("worktree ")
        ]


class RepoTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        self.repo = Repo(self.tmp / "repo")

    def evidence(self, *, pr_merges=(), uploads=()) -> Path:
        path = self.tmp / "evidence.json"
        data = {
            "version": 1,
            "pr_merges": [{"pr": pr, "merged_at": f"{date}T12:00:00Z"} for pr, date in pr_merges],
            "pypi_uploads": [{"release": release, "uploaded_at": f"{date}T12:00:00Z"} for release, date in uploads],
        }
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def check(self, **settings) -> cd.Report:
        settings.setdefault("mainline_ref", "main")
        report = cd.run_check(cd.CheckerSettings(repo=self.repo.root, **settings))
        self.assertEqual(self.repo.worktrees(), [f"worktree {self.repo.root}"], "checker worktrees must be removed")
        return report

    def rules(self, report: cd.Report, outcome: str | None = None) -> list[str]:
        self.assertEqual(report.failures, [], report.failures)
        return sorted(d.rule for d in report.diagnostics if outcome is None or d.outcome == outcome)

    def find(self, report: cd.Report, rule: str) -> cd.Diagnostic:
        matches = [d for d in report.diagnostics if d.rule == rule]
        self.assertEqual(len(matches), 1, [d.rule for d in report.diagnostics])
        return matches[0]


# --------------------------------------------------------------------------------------------------
# Models and extraction
# --------------------------------------------------------------------------------------------------


class QNameTests(unittest.TestCase):
    def test_constrained_and_specialized_identities(self):
        inventory = cpp(
            HEADER,
            """
            namespace tt::tt_metal {
            template <typename T> struct Y {};
            template <Concept T> struct S {};
            template <> struct S<int> {};
            template <typename T> requires Small<T> struct R {};
            template <typename T> struct P<T*> {};
            template struct Y<float>;
            }
            """,
        )
        rendered = sorted(d.qname.render() for d in inventory.declarations if d.kind == "struct")
        self.assertEqual(
            rendered,
            [
                "tt::tt_metal::P[T*]",
                "tt::tt_metal::R[Small]",
                "tt::tt_metal::S[Concept]",
                "tt::tt_metal::S[int]",
                "tt::tt_metal::Y",
            ],
        )
        self.assertEqual(
            [d.template for d in inventory.declarations if d.kind == "explicit_instantiation"],
            ["explicit_instantiation"],
        )

    def test_template_parameter_rename_keeps_identity(self):
        first = cpp(HEADER, "template <Concept T> struct S {}; template <typename T> struct Y {};")
        second = cpp(HEADER, "template <Concept U> struct S {}; template <typename U> struct Y {};")
        self.assertEqual({d.qname for d in first.declarations}, {d.qname for d in second.declarations})

    def test_qname_is_hashable_and_round_trips(self):
        qname = cd.QName(name="S", scope=cd.QName(name="ns"), params=(cd.QName(name="int"),))
        restored = cd.QName.model_validate_json(qname.model_dump_json())
        self.assertEqual(restored, qname)
        self.assertEqual(len({qname, restored}), 1)
        self.assertEqual(qname.render(), "ns::S[int]")
        self.assertEqual(qname.render("."), "ns.S[int]")


class CppExtractionTests(unittest.TestCase):
    def test_overloads_share_a_qname_and_differ_in_signature(self):
        inventory = cpp(HEADER, header("void f(int a);", "void f(float a, int b = 0);", "void f(int b);"))
        overloads = decls(inventory, "f")
        self.assertEqual(len({d.qname for d in overloads}), 1)
        self.assertEqual([d.signature_key() for d in overloads], ["(int)", "(float,int)", "(int)"])
        self.assertEqual(overloads[1].signature.arity(), (1, 2))

    def test_deprecated_attribute_message_and_scopes(self):
        inventory = cpp(
            HEADER,
            header(
                'class [[deprecated("Gone soon; use B.")]] A { public: void m(); private: void hidden(); };',
                "[[deprecated]] void g();",
                "namespace detail { void impl(); }",
            ),
        )
        a = decls(inventory, "A")[0]
        self.assertEqual(a.deprecations[0].message, "Gone soon; use B.")
        self.assertEqual(decls(inventory, "g")[0].deprecations[0].message, None)
        self.assertEqual(decls(inventory, "hidden")[0].access, "private")
        surface = cd.ApiFilter().build({HEADER: inventory})
        keys = {s.key.render() for s in surface.symbols}
        self.assertIn("tt::tt_metal::A::m", keys)
        self.assertNotIn("tt::tt_metal::A::hidden", keys)
        self.assertNotIn("tt::tt_metal::detail::impl", keys)
        member = next(s for s in surface.symbols if s.key.name == "m")
        self.assertEqual(member.deprecated_scope, a.qname)

    def test_enum_attributes_are_masked_without_moving_lines(self):
        source = header(
            'enum class [[deprecated("E will be removed; use F.")]] E {',
            "    A [[deprecated(",
            '        "A will be removed; use B.")]],',
            "    B,",
            "};",
            "void after();",
        )
        inventory = cpp(HEADER, source)
        self.assertFalse(inventory.has_errors(), inventory.issues)
        self.assertEqual(decls(inventory, "E")[0].deprecations[0].message, "E will be removed; use F.")
        self.assertEqual(decls(inventory, "A")[0].deprecations[0].message, "A will be removed; use B.")
        self.assertEqual(decls(inventory, "B")[0].deprecations, [])
        self.assertEqual(decls(inventory, "after")[0].name_ref.start_line, 8)

    def test_parse_errors_in_function_bodies_are_ignored_outside_bindings(self):
        body = "struct P { int& get() { return *this->operator->(); } };\nvoid after();\n"
        self.assertFalse(cpp(HEADER, header(body)).has_errors())
        self.assertTrue(cpp("ttnn/cpp/ttnn/operations/x_nanobind.cpp", body).has_errors())
        self.assertTrue(cpp(HEADER, header("void broken(int a) = = 1;", "void after();")).has_errors())

    def test_preprocessor_alternatives_are_recorded(self):
        inventory = cpp(HEADER, header("#ifdef FAST", "void h(int a);", "#else", "void h(float a);", "#endif"))
        conditions = [d.conditions for d in decls(inventory, "h")]
        self.assertEqual(conditions, [("#ifdef FAST",), ("not (#ifdef FAST)",)])

    def test_tier_assignment(self):
        self.assertEqual(cd.metalium_tier("tt_metal/api/tt-metalium/a.hpp"), "stable")
        self.assertEqual(cd.metalium_tier("tt_metal/api/tt-metalium/experimental/a.hpp"), "experimental")
        self.assertEqual(cd.metalium_tier("tt_metal/api/tt-metalium/x/legacy/a.hpp"), "legacy")
        self.assertEqual(cd.metalium_tier("tt_metal/api/tt-metalium/internal/a.hpp"), "internal")
        inventory = cpp(HEADER, header("namespace experimental { void e(); }", "namespace internal { void i(); }"))
        tiers = {s.key.name: s.tier for s in cd.ApiFilter().build({HEADER: inventory}).symbols}
        self.assertEqual(tiers, {"e": "experimental", "i": "internal"})

    def test_binding_registration(self):
        inventory = cpp(
            BINDING,
            """
            namespace ttnn::operations::foo {
            void bind_foo(nb::module_& mod) {
                ttnn::bind_function<"foo">(
                    mod,
                    R"doc(Foo.

                    .. deprecated:: 0.84
                    )doc",
                    ttnn::overload_t(
                        [](const Tensor& a, std::optional<float> alpha) {
                            if (alpha.has_value()) {
                                ttnn::warn_deprecated("the alpha argument of ttnn.foo", "omit alpha");
                            }
                            return ttnn::foo(a);
                        },
                        nb::arg("a"),
                        nb::kw_only(),
                        nb::arg("alpha") = nb::none()));
                ttnn::bind_function<"bar", "ttnn.experimental.">(mod, "doc", &ttnn::bar, nb::arg("x"));
                nb::class_<Widget>(mod, "Widget").def("size", &Widget::size).def_prop_ro("shape", &Widget::shape);
            }
            }
            """,
        )
        bindings = {d.qname.render("."): d for d in inventory.declarations if d.language == "binding"}
        self.assertEqual(
            sorted(bindings),
            [
                "ttnn._ttnn.Widget",
                "ttnn._ttnn.Widget.shape",
                "ttnn._ttnn.Widget.size",
                "ttnn.experimental.bar",
                "ttnn.foo",
            ],
        )
        foo = bindings["ttnn.foo"]
        self.assertEqual(
            [(p.name, p.kind, p.default is not None) for p in foo.signature.parameters],
            [
                ("a", "positional_or_keyword", False),
                ("alpha", "keyword_only", True),
            ],
        )
        kinds = {(s.kind, s.argument, s.version) for s in foo.deprecations}
        self.assertEqual(kinds, {("docstring_note", None, "0.84"), ("cpp_helper", "alpha", None)})
        surface = cd.ApiFilter().build({BINDING: inventory})
        tiers = {s.key.render("."): s.tier for s in surface.symbols}
        self.assertEqual(tiers["ttnn.experimental.bar"], "experimental")
        self.assertEqual(tiers["ttnn.foo"], "public")

    def test_suppression_pragma(self):
        inventory = cpp(BINDING, '#pragma GCC diagnostic ignored "-Wdeprecated-declarations"\nvoid f() {}\n')
        self.assertEqual(len(inventory.suppressions), 1)


class PythonExtractionTests(unittest.TestCase):
    def test_parameters_registration_and_signals(self):
        inventory = python(
            OPS,
            '''
            import warnings
            from ttnn._deprecation import warn_deprecated

            @ttnn.register_python_operation(name="ttnn.foo")
            def foo(x, /, y, *args, z=1, **kwargs):
                """Foo.

                .. deprecated:: 0.84
                """
                warn_deprecated("ttnn.foo", "use ttnn.bar", earliest_removal_date="2026-06-01")
                return x

            def bar(x, *, alpha=None):
                y = x + 1
                if alpha is not None:
                    warn_deprecated("the alpha argument of ttnn.bar", "omit alpha")
                warnings.warn("old", FutureWarning, stacklevel=2)
                return y

            def _private():
                pass
            ''',
        )
        foo = decls(inventory, "foo")[0]
        self.assertEqual(foo.public_names, ("ttnn.foo",))
        self.assertEqual(
            [(p.name, p.kind) for p in foo.signature.parameters],
            [
                ("x", "positional_only"),
                ("y", "positional_or_keyword"),
                ("args", "var_positional"),
                ("z", "keyword_only"),
                ("kwargs", "var_keyword"),
            ],
        )
        helper = next(s for s in foo.deprecations if s.kind == "python_helper")
        self.assertEqual(
            (helper.what, helper.instead, helper.earliest_removal_date, helper.leading),
            ("ttnn.foo", "use ttnn.bar", "2026-06-01", True),
        )
        note = next(s for s in foo.deprecations if s.kind == "docstring_note")
        self.assertEqual((note.version, note.ref.start_line), ("0.84", 9))
        bar = decls(inventory, "bar")[0]
        helper = next(s for s in bar.deprecations if s.kind == "python_helper")
        self.assertEqual((helper.argument, helper.leading), ("alpha", False))
        warning = next(s for s in bar.deprecations if s.kind == "warnings_warn")
        self.assertEqual((warning.category, warning.keywords), ("FutureWarning", ("stacklevel",)))
        surface = cd.ApiFilter().build({OPS: inventory})
        keys = {(s.key.render("."), s.confidence) for s in surface.symbols}
        self.assertIn(("ttnn.foo", "export"), keys)
        self.assertIn(("ttnn.ops.bar", "module"), keys)
        self.assertNotIn("ttnn.ops._private", {k for k, _ in keys})

    def test_package_exports_rekey_members(self):
        package = python(
            "ttnn/ttnn/__init__.py",
            """
            from ttnn.types import Shape as PublicShape
            from .ops import *
            from ttnn._ttnn.core import missing
            """,
        )
        types = python(
            "ttnn/ttnn/types.py",
            "class Shape:\n    def rank(self):\n        pass\n    def _hidden(self):\n        pass\n",
        )
        ops = python(OPS, "__all__ = ['visible']\ndef visible():\n    pass\ndef other():\n    pass\n")
        surface = cd.ApiFilter().build({"ttnn/ttnn/__init__.py": package, "ttnn/ttnn/types.py": types, OPS: ops})
        exported = {s.key.render(".") for s in surface.symbols if s.confidence == "export"}
        self.assertEqual(exported, {"ttnn.PublicShape", "ttnn.PublicShape.rank", "ttnn.visible"})
        unresolved = [s for s in surface.symbols if cd.UNRESOLVED_EXPORT in s.declaration.specifiers]
        self.assertEqual([s.key.render(".") for s in unresolved], ["ttnn.missing"])


class SignalModelTests(unittest.TestCase):
    def test_promised_date_parsing(self):
        ref = cd.SourceRef(path="a", start_byte=0, end_byte=0, start_line=1, end_line=1)
        signal = cd.DeprecationSignal(
            kind="cpp_attribute", ref=ref, message="X will be removed after 2026-03-01; use Y."
        )
        self.assertEqual(cd.promised_date(signal), (dt.date(2026, 3, 1), True))
        helper = cd.DeprecationSignal(kind="python_helper", ref=ref, earliest_removal_date="2026-04-01")
        self.assertEqual(cd.promised_date(helper), (dt.date(2026, 4, 1), False))
        self.assertEqual(cd.parse_grace("6w"), dt.timedelta(weeks=6))
        self.assertIsNone(cd.parse_grace("soon"))

    def test_report_json_and_text_agree(self):
        ref = cd.SourceRef(path="a.hpp", start_byte=0, end_byte=1, start_line=3, end_line=3)
        report = cd.Report(
            diagnostics=[
                cd.Diagnostic(
                    id="r#2", rule="r", outcome="unverified", explanation="maybe", after=ref, limitations=["why"]
                ),
                cd.Diagnostic(id="r#1", rule="r", outcome="blocking", explanation="bad", before=ref),
            ]
        ).finalize()
        self.assertEqual(report.exit_code, 1)
        self.assertEqual([d.outcome for d in report.diagnostics], ["blocking", "unverified"])
        restored = cd.Report.model_validate_json(cd.render_json(report))
        self.assertEqual(restored, report)
        text = cd.render_text(report)
        for diagnostic in report.diagnostics:
            self.assertIn(diagnostic.id, text)
        self.assertIn("1 blocking, 1 unverified", text)
        self.assertEqual(cd.Report(failures=[cd.ExecutionFailure(stage="git", message="x")]).finalize().exit_code, 2)


# --------------------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------------------


class SettingsTests(unittest.TestCase):
    def test_cli_overrides_environment(self):
        with patch.dict(
            os.environ, {"CHECK_DEPRECATIONS_TARGET_COMMIT": "envsha", "CHECK_DEPRECATIONS_OUTPUT_FORMAT": "json"}
        ):
            settings = cd.CheckerSettings(_cli_parse_args=["--target-commit", "clisha", "--no-history"])
            self.assertEqual(settings.target_commit, "clisha")
            self.assertEqual(settings.output_format, "json")
            self.assertFalse(settings.history)
            self.assertEqual(cd.CheckerSettings(target_commit="initsha").target_commit, "initsha")

    def test_naive_clock_is_utc(self):
        settings = cd.CheckerSettings(_cli_parse_args=["--clock", "2026-03-01T00:00:00"])
        self.assertEqual(settings.clock, dt.datetime(2026, 3, 1, tzinfo=dt.timezone.utc))

    def test_invalid_settings_exit_2(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cd.main(["--target-commit", "a b"]), 2)
            self.assertEqual(cd.main(["--source-commit=-x"]), 2)
        self.assertIn("invalid settings", stderr.getvalue())


# --------------------------------------------------------------------------------------------------
# Git integration
# --------------------------------------------------------------------------------------------------


class SnapshotTests(RepoTestCase):
    def test_target_only_compares_first_parent(self):
        self.repo.commit("base", "2026-01-01", {HEADER: header("void LegacyCall(int a);", "void ModernCall(int a);")})
        target = self.repo.commit("remove", "2026-01-02", {HEADER: header("void ModernCall(int a);")})
        report = self.check(target_commit=target)
        self.assertEqual(self.rules(report, "blocking"), ["metal.removal-without-deprecation"])
        self.assertEqual(report.exit_code, 1)
        self.assertEqual(report.comparison.clock, when("2026-01-02"))
        self.assertEqual(report.comparison.mainline.status, "target")

    def test_source_only_compares_with_head(self):
        source = self.repo.commit("base", "2026-01-01", {HEADER: header("void LegacyCall(int a);")})
        self.repo.commit("unrelated", "2026-01-02", {"docs/readme.md": "x"})
        self.repo.commit("remove", "2026-01-03", {HEADER: header()})
        report = self.check(source_commit=source)
        self.assertEqual(report.comparison.source.revision, source)
        self.assertEqual(self.rules(report, "blocking"), ["metal.removal-without-deprecation"])

    def test_staged_index_not_working_tree(self):
        self.repo.commit("base", "2026-01-01", {HEADER: header("void LegacyCall(int a);")})
        self.repo.write(HEADER, header())
        self.repo.git("add", HEADER)
        self.repo.write(HEADER, header("void LegacyCall(int a);"))
        report = self.check(clock="2026-01-02T00:00:00Z")
        self.assertEqual(report.comparison.target.origin, "index")
        self.assertEqual(self.rules(report, "blocking"), ["metal.removal-without-deprecation"])

    def test_pre_commit_range_environment(self):
        base = self.repo.commit("base", "2026-01-01", {HEADER: header("void LegacyCall(int a);")})
        target = self.repo.commit("remove", "2026-01-02", {HEADER: header()})
        self.repo.commit("readd", "2026-01-03", {HEADER: header("void LegacyCall(int a);")})
        with patch.dict(os.environ, {"PRE_COMMIT_FROM_REF": base, "PRE_COMMIT_TO_REF": target}):
            report = self.check()
        self.assertEqual(report.comparison.target.revision, target)
        self.assertEqual(self.rules(report, "blocking"), ["metal.removal-without-deprecation"])

    def test_initial_commit(self):
        target = self.repo.commit("init", "2026-01-01", {HEADER: header("void ModernCall(int a);")})
        report = self.check(target_commit=target)
        self.assertEqual(report.comparison.source.origin, "empty")
        self.assertEqual(self.rules(report), [])
        self.assertEqual(report.exit_code, 0)

    def test_unrelated_change_skips(self):
        self.repo.commit("base", "2026-01-01", {"docs/a.md": "a"})
        target = self.repo.commit("doc", "2026-01-02", {"docs/a.md": "b"})
        report = self.check(target_commit=target)
        self.assertIsNotNone(report.skipped)
        self.assertEqual(report.exit_code, 0)

    def test_absent_ref_is_execution_failure(self):
        self.repo.commit("base", "2026-01-01", {HEADER: header()})
        report = self.check(target_commit="0123456789abcdef0123")
        self.assertEqual(report.exit_code, 2)
        self.assertEqual(report.failures[0].stage, "snapshot")

    def test_unresolved_index_entries_are_execution_failure(self):
        self.repo.commit("base", "2026-01-01", {HEADER: header("void A();")})
        self.repo.git("checkout", "-q", "-b", "side")
        self.repo.commit("side", "2026-01-02", {HEADER: header("void B();")})
        self.repo.git("checkout", "-q", "main")
        self.repo.commit("main", "2026-01-03", {HEADER: header("void C();")})
        self.repo.git("merge", "-q", "side", check=False)
        report = self.check()
        self.assertEqual(report.exit_code, 2)
        self.assertIn("unresolved index entries", report.failures[0].message)

    def test_worktrees_removed_after_failure(self):
        self.repo.commit("base", "2026-01-01", {HEADER: header("void A();")})
        target = self.repo.commit("change", "2026-01-02", {HEADER: header("void B();")})
        with patch.object(cd.Checker, "run", side_effect=cd.CheckError("policy", "boom")):
            report = self.check(target_commit=target)
        self.assertEqual(report.exit_code, 2)
        config = (self.repo.root / ".git" / "config").read_text()
        self.assertNotIn("worktreeConfig", config)

    def test_rename_and_move_are_not_removals(self):
        self.repo.commit(
            "base", "2026-01-01", {HEADER: header("void LegacyCall(int a);"), OTHER_HEADER: header("void Other();")}
        )
        renamed = self.repo.commit(
            "rename",
            "2026-01-02",
            {HEADER: None, "tt_metal/api/tt-metalium/renamed.hpp": header("void LegacyCall(int a);")},
        )
        self.assertEqual(self.rules(self.check(target_commit=renamed)), [])
        moved = self.repo.commit(
            "move",
            "2026-01-03",
            {
                "tt_metal/api/tt-metalium/renamed.hpp": header(),
                OTHER_HEADER: header("void Other();", "void LegacyCall(int a);"),
            },
        )
        self.assertEqual(self.rules(self.check(target_commit=moved)), [])

    def test_duplicate_declaration_in_unchanged_file_is_found(self):
        self.repo.commit(
            "base",
            "2026-01-01",
            {HEADER: header("void LegacyCall(int a);"), OTHER_HEADER: header("void LegacyCall(int a);")},
        )
        target = self.repo.commit("dedupe", "2026-01-02", {HEADER: header()})
        self.assertEqual(self.rules(self.check(target_commit=target)), [])

    def test_header_deletion_is_removal(self):
        self.repo.commit("base", "2026-01-01", {HEADER: header("void LegacyCall(int a);"), OTHER_HEADER: header()})
        target = self.repo.commit("delete", "2026-01-02", {HEADER: None})
        self.assertEqual(
            self.rules(self.check(target_commit=target), "blocking"), ["metal.removal-without-deprecation"]
        )


# --------------------------------------------------------------------------------------------------
# Metalium policy
# --------------------------------------------------------------------------------------------------

DEPRECATED_LEGACY = '[[deprecated("LegacyCall will be removed; use ModernCall instead.")]] void LegacyCall(int a);'


class MetaliumPolicyTests(RepoTestCase):
    def deprecate_then_remove(self, removal_date: str, message: str = DEPRECATED_LEGACY) -> str:
        self.repo.commit(
            "add (#1)", "2025-12-01", {HEADER: header("void LegacyCall(int a);", "void ModernCall(int a);")}
        )
        self.repo.commit("deprecate (#10)", "2026-01-01", {HEADER: header(message, "void ModernCall(int a);")})
        return self.repo.commit("remove (#20)", removal_date, {HEADER: header("void ModernCall(int a);")})

    def test_removal_too_soon_by_author_time_blocks(self):
        target = self.deprecate_then_remove("2026-01-10")
        diagnostic = self.find(self.check(target_commit=target), "metal.removal-window")
        self.assertEqual(diagnostic.outcome, "blocking")
        self.assertEqual(diagnostic.timeline[-1].commit.pr, 10)

    def test_removal_after_window_without_merge_evidence_is_unverified(self):
        target = self.deprecate_then_remove("2026-03-01")
        diagnostic = self.find(self.check(target_commit=target), "metal.removal-window")
        self.assertEqual(diagnostic.outcome, "unverified")
        self.assertTrue(any("authoritative" in note for note in diagnostic.limitations))

    def test_removal_with_merge_evidence(self):
        target = self.deprecate_then_remove("2026-03-01")
        clean = self.check(target_commit=target, evidence_path=self.evidence(pr_merges=[(10, "2026-01-01")]))
        self.assertEqual(self.rules(clean), [])
        late = self.check(target_commit=target, evidence_path=self.evidence(pr_merges=[(10, "2026-02-20")]))
        self.assertEqual(self.rules(late, "blocking"), ["metal.removal-window"])

    def test_future_evidence_is_excluded(self):
        target = self.deprecate_then_remove("2026-03-01")
        report = self.check(target_commit=target, evidence_path=self.evidence(pr_merges=[(10, "2026-03-05")]))
        diagnostic = self.find(report, "metal.removal-window")
        self.assertEqual(diagnostic.outcome, "unverified")
        self.assertEqual(diagnostic.evidence[0].status, "unavailable")

    def test_promised_date_boundary(self):
        message = '[[deprecated("LegacyCall will be removed after 2026-03-01; use ModernCall instead.")]] void LegacyCall(int a);'
        target = self.deprecate_then_remove("2026-03-01", message)
        evidence = self.evidence(pr_merges=[(10, "2026-01-01")])
        on_date = self.check(target_commit=target, evidence_path=evidence)
        self.assertEqual(self.rules(on_date, "blocking"), ["metal.removal-window"])
        after = self.check(target_commit=target, evidence_path=evidence, clock="2026-03-02T00:00:00Z")
        self.assertEqual(self.rules(after), [])

    def test_four_week_boundary_from_merge_evidence(self):
        target = self.deprecate_then_remove("2026-01-29")
        evidence = self.evidence(pr_merges=[(10, "2026-01-01")])
        just_before = self.check(target_commit=target, evidence_path=evidence, clock="2026-01-29T11:59:59Z")
        self.assertEqual(self.rules(just_before, "blocking"), ["metal.removal-window"])
        exactly = self.check(target_commit=target, evidence_path=evidence, clock="2026-01-29T12:00:00Z")
        self.assertEqual(self.rules(exactly), [])

    def test_revert_restarts_the_clock(self):
        self.repo.commit(
            "add (#1)", "2025-10-01", {HEADER: header("void LegacyCall(int a);", "void ModernCall(int a);")}
        )
        self.repo.commit(
            "deprecate (#10)", "2025-11-01", {HEADER: header(DEPRECATED_LEGACY, "void ModernCall(int a);")}
        )
        self.repo.commit(
            "revert (#11)", "2025-12-01", {HEADER: header("void LegacyCall(int a);", "void ModernCall(int a);")}
        )
        self.repo.commit(
            "deprecate again (#12)", "2026-02-20", {HEADER: header(DEPRECATED_LEGACY, "void ModernCall(int a);")}
        )
        target = self.repo.commit("remove (#20)", "2026-03-01", {HEADER: header("void ModernCall(int a);")})
        diagnostic = self.find(self.check(target_commit=target), "metal.removal-window")
        self.assertEqual(diagnostic.outcome, "blocking")
        self.assertEqual(diagnostic.timeline[-1].commit.pr, 12)

    def test_message_rewording_does_not_restart_the_clock(self):
        self.repo.commit(
            "add (#1)", "2025-10-01", {HEADER: header("void LegacyCall(int a);", "void ModernCall(int a);")}
        )
        self.repo.commit(
            "deprecate (#10)", "2025-11-01", {HEADER: header(DEPRECATED_LEGACY, "void ModernCall(int a);")}
        )
        reworded = DEPRECATED_LEGACY.replace("instead.", "instead; see docs.")
        self.repo.commit("reword (#11)", "2026-02-25", {HEADER: header(reworded, "void ModernCall(int a);")})
        target = self.repo.commit("remove (#20)", "2026-03-01", {HEADER: header("void ModernCall(int a);")})
        report = self.check(target_commit=target, evidence_path=self.evidence(pr_merges=[(10, "2025-11-01")]))
        self.assertEqual(self.rules(report), [])

    def test_experimental_and_internal_removals_are_ignored(self):
        experimental = "tt_metal/api/tt-metalium/experimental/x.hpp"
        self.repo.commit(
            "base",
            "2026-01-01",
            {experimental: header("void Try();"), HEADER: header("namespace detail { void D(); }")},
        )
        target = self.repo.commit("remove", "2026-01-02", {experimental: header(), HEADER: header()})
        self.assertEqual(self.rules(self.check(target_commit=target)), [])

    def test_new_deprecation_message_rules(self):
        self.repo.commit("base", "2026-01-01", {HEADER: header("void LegacyCall(int a);", "void ModernCall(int a);")})
        bare = self.repo.commit(
            "bare", "2026-01-02", {HEADER: header("[[deprecated]] void LegacyCall(int a);", "void ModernCall(int a);")}
        )
        self.assertEqual(self.rules(self.check(target_commit=bare), "blocking"), ["metal.deprecation-message"])
        self.repo.git("reset", "-q", "--hard", "HEAD~1")
        good = self.repo.commit("good", "2026-01-02", {HEADER: header(DEPRECATED_LEGACY, "void ModernCall(int a);")})
        self.assertEqual(self.rules(self.check(target_commit=good)), [])

    def test_callers_of_deprecated_symbols_are_not_reported(self):
        caller = "tt_metal/impl/caller.cpp"
        self.repo.commit(
            "base", "2026-01-01", {HEADER: header("void LegacyCall(int a);"), caller: "void f() { LegacyCall(1); }\n"}
        )
        deprecated = self.repo.commit("deprecate", "2026-01-02", {HEADER: header(DEPRECATED_LEGACY)})
        self.assertEqual(self.rules(self.check(target_commit=deprecated)), [])
        usage = self.repo.commit("use", "2026-01-03", {"tests/new_test.cpp": "void g() {\n  LegacyCall(2);\n}\n"})
        self.assertEqual(self.rules(self.check(target_commit=usage)), [])

    def test_device_kernels_are_not_parsed(self):
        kernel = "ttnn/cpp/ttnn/operations/foo/device/kernels/compute/k.cpp"
        self.repo.commit("base", "2026-01-01", {kernel: "void MAIN { }\n"})
        target = self.repo.commit("kernel", "2026-01-02", {kernel: "void MAIN { if constexpr (A or) { } }\n"})
        skipped = self.check(target_commit=target)
        self.assertIsNotNone(skipped.skipped)
        self.assertEqual(self.rules(skipped), [])
        report = self.check(target_commit=target, always_run=True)
        self.assertEqual(self.rules(report), [])
        self.assertEqual(report.stats["parsed_target_files"], 0)

    def test_overload_changes(self):
        self.repo.commit("base", "2026-01-01", {HEADER: header("void Resize(int a);", "void Resize(int a, int b);")})
        dropped = self.repo.commit("drop", "2026-01-02", {HEADER: header("void Resize(int a, int b);")})
        self.assertEqual(self.rules(self.check(target_commit=dropped), "blocking"), ["metal.breaking-signature-change"])
        self.repo.git("reset", "-q", "--hard", "HEAD~1")
        widened = self.repo.commit(
            "widen", "2026-01-02", {HEADER: header("void Resize(long a);", "void Resize(int a, int b);")}
        )
        self.assertEqual(self.rules(self.check(target_commit=widened)), ["metal.signature-change"])

    def test_specialization_change_is_unverified(self):
        self.repo.commit("base", "2026-01-01", {HEADER: header("template <Small T> struct Box {};")})
        target = self.repo.commit("constraint", "2026-01-02", {HEADER: header("template <Large T> struct Box {};")})
        self.assertEqual(self.rules(self.check(target_commit=target)), ["metal.specialization-change"])


# --------------------------------------------------------------------------------------------------
# TTNN policy
# --------------------------------------------------------------------------------------------------


def ops(*functions: str) -> str:
    return "from ttnn._deprecation import warn_deprecated\nimport warnings\n\n" + "\n\n".join(
        textwrap.dedent(f).strip() + "\n" for f in functions
    )


FOO = '''
@ttnn.register_python_operation(name="ttnn.foo")
def foo(x, *, alpha=None):
    """Foo."""
    return x
'''

FOO_DEPRECATED = '''
@ttnn.register_python_operation(name="ttnn.foo")
def foo(x, *, alpha=None):
    """Foo.

    .. deprecated:: 0.84
    """
    warn_deprecated("ttnn.foo", "use ttnn.bar")
    return x
'''

FOO_WARNINGS = '''
@ttnn.register_python_operation(name="ttnn.foo")
def foo(x, *, alpha=None):
    """Foo.

    .. deprecated:: 0.80
    """
    warnings.warn("ttnn.foo is deprecated", FutureWarning)
    return x
'''

BAR = '''
@ttnn.register_python_operation(name="ttnn.bar")
def bar(x):
    """Bar."""
    return x
'''


class TtnnPolicyTests(RepoTestCase):
    def test_removal_without_deprecation_blocks_once(self):
        self.repo.commit("base", "2026-01-01", {OPS: ops(FOO, BAR)})
        target = self.repo.commit("remove", "2026-01-02", {OPS: ops(BAR)})
        report = self.check(target_commit=target)
        self.assertEqual(self.rules(report), ["ttnn.removal-without-deprecation"])
        self.assertEqual(report.diagnostics[0].symbol, "ttnn.foo")

    def test_removal_through_package_export(self):
        package = "ttnn/ttnn/__init__.py"
        self.repo.commit(
            "base",
            "2026-01-01",
            {package: "from ttnn.helpers import baz\n", "ttnn/ttnn/helpers.py": "def baz():\n    pass\n"},
        )
        target = self.repo.commit("remove", "2026-01-02", {"ttnn/ttnn/helpers.py": "def other():\n    pass\n"})
        report = self.check(target_commit=target)
        self.assertEqual(self.rules(report, "blocking"), ["ttnn.removal-without-deprecation"])
        self.assertEqual(report.diagnostics[0].symbol, "ttnn.baz")

    def test_argument_removal_and_required_argument(self):
        self.repo.commit("base", "2026-01-01", {OPS: ops(FOO)})
        target = self.repo.commit("remove", "2026-01-02", {OPS: ops(FOO.replace(", *, alpha=None", ", beta"))})
        self.assertEqual(
            self.rules(self.check(target_commit=target)), ["ttnn.argument-removed", "ttnn.signature-change"]
        )

    def test_new_deprecation_requirements(self):
        self.repo.commit("base", "2026-01-01", {OPS: ops(FOO, BAR)})
        good = self.repo.commit("deprecate", "2026-01-02", {OPS: ops(FOO_DEPRECATED, BAR)})
        self.assertEqual(self.rules(self.check(target_commit=good)), [])
        self.repo.git("reset", "-q", "--hard", "HEAD~1")
        no_note = FOO_DEPRECATED.replace("\n    .. deprecated:: 0.84\n", "")
        bad = self.repo.commit(
            "deprecate",
            "2026-01-02",
            {OPS: ops(no_note.replace('"use ttnn.bar"', '"use ttnn.bar", stacklevel=2'), BAR)},
        )
        self.assertEqual(
            self.rules(self.check(target_commit=bad), "blocking"), ["ttnn.docstring-note", "ttnn.helper-arguments"]
        )

    def test_manifest_entry_and_fields(self):
        manifest = {"_comment": "x", "deprecations": []}
        self.repo.commit("base", "2026-01-01", {OPS: ops(FOO, BAR), cd.MANIFEST_PATH: json.dumps(manifest)})
        missing = self.repo.commit("deprecate", "2026-01-02", {OPS: ops(FOO_DEPRECATED, BAR)})
        self.assertEqual(self.rules(self.check(target_commit=missing), "blocking"), ["ttnn.manifest-entry"])
        self.repo.git("reset", "-q", "--hard", "HEAD~1")
        manifest["deprecations"].append(
            {"id": "foo", "description": "ttnn.foo", "files": [OPS], "grace": "2w", "removal_date": "x"}
        )
        bad = self.repo.commit(
            "deprecate", "2026-01-02", {OPS: ops(FOO_DEPRECATED, BAR), cd.MANIFEST_PATH: json.dumps(manifest)}
        )
        diagnostic = self.find(self.check(target_commit=bad), "ttnn.manifest-fields")
        self.assertEqual(diagnostic.outcome, "blocking")
        self.assertIn("grace must be at least 4w", diagnostic.explanation)
        self.assertIn("removal date", diagnostic.explanation)

    def test_new_manifest_entry_naming_the_symbol_covers_it(self):
        manifest = {"deprecations": []}
        self.repo.commit("base", "2026-01-01", {OPS: ops(FOO, BAR), cd.MANIFEST_PATH: json.dumps(manifest)})
        entry = {"id": "foo", "description": "ttnn.foo", "files": ["ttnn/cpp/ttnn/operations/foo.hpp"]}
        manifest["deprecations"].append(entry)
        target = self.repo.commit(
            "deprecate", "2026-01-02", {OPS: ops(FOO_DEPRECATED, BAR), cd.MANIFEST_PATH: json.dumps(manifest)}
        )
        self.assertNotIn("ttnn.manifest-entry", self.rules(self.check(target_commit=target)))

    def test_hand_written_warning_and_log(self):
        self.repo.commit("base", "2026-01-01", {OPS: ops(FOO, BAR)})
        target = self.repo.commit(
            "warn",
            "2026-01-02",
            {OPS: ops(FOO_WARNINGS, BAR.replace("return x", 'logger.warning("bar is deprecated")\n    return x'))},
        )
        self.assertEqual(
            self.rules(self.check(target_commit=target), "blocking"),
            ["ttnn.hand-written-warning", "ttnn.log-deprecation"],
        )

    def test_helper_outside_binding_and_suppression(self):
        self.repo.commit(
            "base", "2026-01-01", {"ttnn/cpp/ttnn/operations/x.cpp": "void f() {}\n", BINDING: "void g() {}\n"}
        )
        target = self.repo.commit(
            "bad",
            "2026-01-02",
            {
                "ttnn/cpp/ttnn/operations/x.cpp": 'void f() { ttnn::warn_deprecated("ttnn.f", "use ttnn.g"); }\n',
                BINDING: '#pragma GCC diagnostic ignored "-Wdeprecated-declarations"\nvoid g() {}\n',
            },
        )
        self.assertEqual(
            self.rules(self.check(target_commit=target), "blocking"),
            ["ttnn.deprecation-warning-suppression", "ttnn.helper-outside-binding"],
        )

    def test_pytest_ini_future_warning_error(self):
        self.repo.commit("base", "2026-01-01", {"pytest.ini": "[pytest]\n"})
        target = self.repo.commit(
            "ini", "2026-01-02", {"pytest.ini": "[pytest]\nfilterwarnings =\n    error::FutureWarning\n"}
        )
        self.assertEqual(self.rules(self.check(target_commit=target), "blocking"), ["ttnn.pytest-ini-future-warning"])

    def test_removal_too_soon_blocks(self):
        self.repo.commit("base (#1)", "2025-12-01", {OPS: ops(FOO, BAR)})
        self.repo.commit("deprecate (#10)", "2026-02-20", {OPS: ops(FOO_DEPRECATED, BAR)})
        target = self.repo.commit("remove (#20)", "2026-03-01", {OPS: ops(BAR)})
        self.assertEqual(self.rules(self.check(target_commit=target), "blocking"), ["ttnn.removal-window"])

    def test_helper_migration_keeps_the_earlier_warning_clock(self):
        self.repo.commit("base (#1)", "2025-10-01", {OPS: ops(FOO, BAR)})
        warned = self.repo.commit("warn (#2)", "2025-11-01", {OPS: ops(FOO_WARNINGS, BAR)})
        self.repo.git("tag", "v0.1.0", warned)
        self.repo.commit("migrate (#3)", "2026-02-20", {OPS: ops(FOO_DEPRECATED, BAR)})
        target = self.repo.commit("remove (#20)", "2026-03-01", {OPS: ops(BAR)})
        without = self.find(self.check(target_commit=target), "ttnn.removal-window")
        self.assertEqual(without.outcome, "unverified")
        self.assertEqual(without.timeline[-1].commit.pr, 2)
        evidence = self.evidence(pr_merges=[(2, "2025-11-01")], uploads=[("0.1.0", "2025-11-05")])
        self.assertEqual(self.rules(self.check(target_commit=target, evidence_path=evidence)), [])

    def test_docstring_only_deprecation_removal_is_unverified(self):
        legacy = FOO.replace('"""Foo."""', '"""Foo.\n\n    .. deprecated:: 0.70\n    """')
        self.repo.commit("base (#1)", "2025-10-01", {OPS: ops(legacy, BAR)})
        target = self.repo.commit("remove (#20)", "2026-03-01", {OPS: ops(BAR)})
        self.assertEqual(self.rules(self.check(target_commit=target)), ["ttnn.removal-legacy-deprecation"])

    def test_deprecated_argument_removal(self):
        deprecated_alpha = FOO.replace(
            "return x",
            'if alpha is not None:\n        warn_deprecated("the alpha argument of ttnn.foo", "omit alpha")\n    return x',
        )
        self.repo.commit("base (#1)", "2025-10-01", {OPS: ops(FOO, BAR)})
        self.repo.commit("deprecate alpha (#10)", "2026-02-20", {OPS: ops(deprecated_alpha, BAR)})
        target = self.repo.commit(
            "remove alpha (#20)", "2026-03-01", {OPS: ops(FOO.replace(", *, alpha=None", ""), BAR)}
        )
        diagnostic = self.find(self.check(target_commit=target), "ttnn.removal-window")
        self.assertEqual(diagnostic.outcome, "blocking")
        self.assertIn("alpha", diagnostic.explanation)

    def test_new_usage_is_not_reported(self):
        self.repo.commit("base", "2026-01-01", {OPS: ops(FOO_DEPRECATED, BAR)})
        target = self.repo.commit(
            "test", "2026-01-02", {"tests/ttnn/test_foo.py": "def test_foo():\n    ttnn.foo(2)\n"}
        )
        self.assertEqual(self.rules(self.check(target_commit=target)), [])

    def test_pyerr_deprecation_requires_docstring_note(self):
        binding = (
            "void bind(nb::module_& mod) {\n"
            '    ttnn::bind_function<"moreh_norm">(mod, "Norm.", [](int x) {{BODY}return x; }, nb::arg("x"));\n'
            "}\n"
        )
        self.repo.commit("base", "2026-01-01", {BINDING: binding.replace("{BODY}", "")})
        warn = 'PyErr_WarnEx(PyExc_FutureWarning, "moreh_norm is deprecated; use ttnn.norm", 1); '
        target = self.repo.commit("warn", "2026-01-02", {BINDING: binding.replace("{BODY}", warn)})
        report = self.check(target_commit=target)
        self.assertEqual(self.rules(report, "blocking"), ["ttnn.pyerr-warning"])
        self.assertEqual(self.find(report, "ttnn.docstring-note").outcome, "unverified")

    def test_binding_docstring_prose_deprecation_is_legacy(self):
        binding = (
            "void bind(nb::module_& mod) {\n"
            '    ttnn::bind_function<"moreh_bmm">(mod, "Deprecated in favor of ttnn.matmul.", &ttnn::moreh_bmm, nb::arg("input"));\n'
            '    ttnn::bind_function<"matmul">(mod, "Matmul.", &ttnn::matmul, nb::arg("input"));\n'
            "}\n"
        )
        self.repo.commit("base (#1)", "2025-10-01", {BINDING: binding})
        kept = 'void bind(nb::module_& mod) {\n    ttnn::bind_function<"matmul">(mod, "Matmul.", &ttnn::matmul, nb::arg("input"));\n}\n'
        target = self.repo.commit("remove (#20)", "2026-03-01", {BINDING: kept})
        report = self.check(target_commit=target)
        self.assertEqual(self.rules(report), ["ttnn.removal-legacy-deprecation"])
        self.assertEqual(report.diagnostics[0].symbol, "ttnn.moreh_bmm")

    def test_binding_docstring_variable_deprecation_is_legacy(self):
        binding = (
            "void bind(nb::module_& mod) {\n"
            '    const auto* doc = "Deprecated in favor of ttnn.matmul.";\n'
            '    ttnn::bind_function<"moreh_dot">(mod, doc, &ttnn::moreh_dot, nb::arg("input"));\n'
            "}\n"
        )
        self.repo.commit("base (#1)", "2025-10-01", {BINDING: binding})
        target = self.repo.commit("remove (#20)", "2026-03-01", {BINDING: "void bind(nb::module_& mod) {}\n"})
        self.assertEqual(self.rules(self.check(target_commit=target)), ["ttnn.removal-legacy-deprecation"])

    def test_experimental_removal_is_ignored(self):
        experimental = FOO.replace("ttnn.foo", "ttnn.experimental.foo")
        self.repo.commit("base", "2026-01-01", {OPS: ops(experimental, BAR)})
        target = self.repo.commit("remove", "2026-01-02", {OPS: ops(BAR)})
        self.assertEqual(self.rules(self.check(target_commit=target)), [])


if __name__ == "__main__":
    unittest.main()
