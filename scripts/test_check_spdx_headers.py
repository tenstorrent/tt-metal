# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free regression tests for the local SPDX hook."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import yaml

import check_spdx_headers as checker


def header(prefix="//", holder="Tenstorrent USA, Inc.", year="2023", license="Apache-2.0"):
    return (
        f"{prefix} SPDX-FileCopyrightText: © {year} {holder}\n{prefix}\n{prefix} SPDX-License-Identifier: {license}\n"
    )


class HeaderTests(unittest.TestCase):
    def test_reported_incorrect_company_name_is_rejected(self):
        errors = checker.check_header(header(holder="Tenstorrent Inc."), Path("attributes.hpp"))
        self.assertEqual(len(errors), 1)
        self.assertIn("Tenstorrent USA, Inc.", errors[0])

    def test_incorrect_holder_with_punctuation_or_trailing_text_is_rejected(self):
        for holder in ("Tenstorrent, Inc.", "Tenstorrent Inc", "Tenstorrent Inc. All rights reserved."):
            with self.subTest(holder=holder):
                self.assertTrue(checker.check_header(header(holder=holder), Path("a.cpp")))

    def test_valid_old_years_and_other_holders_are_preserved(self):
        for holder in ("Tenstorrent USA, Inc.", "Tenstorrent AI ULC", "Example Contributor"):
            with self.subTest(holder=holder):
                self.assertEqual(checker.check_header(header(holder=holder, year="2020-2023"), Path("a.cpp")), [])

    def test_python_shell_and_cmake_headers(self):
        for name in ("a.py", "a.sh", "a.bash", "a.cmake", "CMakeLists.txt"):
            with self.subTest(name=name):
                text = "#!/usr/bin/env python3\n# coding: utf-8\n\n" + header("#") + "print('hello')\n"
                self.assertEqual(checker.check_header(text, Path(name)), [])

    def test_block_comments_bom_and_crlf(self):
        text = "\ufeff/*\r\n * SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.\r\n *\r\n * SPDX-License-Identifier: Apache-2.0\r\n */\r\nint x;"
        self.assertEqual(checker.check_header(text, Path("a.h")), [])

    def test_python_module_docstring_notice(self):
        notice = header("").strip()
        for prefix in ("", "#!/usr/bin/env python3\n# coding: utf-8\n"):
            with self.subTest(prefix=prefix):
                self.assertEqual(checker.check_header(prefix + '"""\n' + notice + '\n"""\n', Path("a.py")), [])

    def test_python_string_expression_is_not_a_notice(self):
        text = '"""\n' + header("") + '""" + "suffix"\n'
        self.assertEqual(len(checker.check_header(text, Path("a.py"))), 2)

    def test_missing_or_empty_tags_fail(self):
        for text in ("", "// no header\n", "// SPDX-License-Identifier: Apache-2.0\n", "// SPDX-FileCopyrightText: \n"):
            with self.subTest(text=text):
                self.assertTrue(checker.check_header(text, Path("a.cpp")))
        self.assertTrue(checker.check_header(header(license=""), Path("a.cpp")))

    def test_tags_in_strings_or_after_code_do_not_count(self):
        for name, text in (
            ("a.cpp", 'const char* text = R"(' + header() + ')";'),
            ("a.cpp", "int x;\n" + header()),
            ("a.py", 'text = """\n' + header("#") + '"""'),
            ("a.py", "print('hello')\n" + header("#")),
        ):
            with self.subTest(name=name, text=text):
                self.assertEqual(len(checker.check_header(text, Path(name))), 2)

    def test_secondary_incorrect_notice_is_rejected(self):
        self.assertTrue(checker.check_header(header() + header(holder="Tenstorrent Inc."), Path("a.cpp")))

    def test_other_license_expressions_are_left_to_ci(self):
        self.assertEqual(checker.check_header(header(license="Apache-2.0 WITH LLVM-exception"), Path("a.cpp")), [])


class IgnoreTests(unittest.TestCase):
    def test_repository_directory_file_and_glob_patterns(self):
        patterns = [
            ".github/",
            "third_party/",
            "build/",
            "__pycache__",
            "/tests/end_to_end_tests/env/",
            "*.S",
            "models/common/reference_rope.py",
        ]
        for path in (
            ".github/a.py",
            "tt_metal/third_party/a.cpp",
            "build/a.cpp",
            "a/__pycache__/a.py",
            "tests/end_to_end_tests/env/a.py",
            "a/b.S",
            "models/common/reference_rope.py",
            "tt_metal\\third_party\\a.cpp",
        ):
            with self.subTest(path=path):
                self.assertTrue(checker.is_ignored(path, patterns))
        for path in (
            "scripts/build.py",
            "third_party_extra/a.cpp",
            "a/tests/end_to_end_tests/env/a.py",
            "models/common/reference_rope.py.bak",
        ):
            with self.subTest(path=path):
                self.assertFalse(checker.is_ignored(path, patterns))


class MainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        (self.root / ".github").mkdir()
        self.config = self.root / ".github/spdx_ignore.yaml"
        self.config.write_text("ignore:\n  perform_check: no\n  include:\n    - third_party/\n", encoding="utf-8")

    def run_check(self, *paths):
        output = io.StringIO()
        with redirect_stderr(output):
            result = checker.main(paths, root=self.root)
        return result, output.getvalue()

    def test_wrong_header_fails_then_corrected_header_passes_without_rewriting(self):
        path = self.root / "attributes.hpp"
        wrong = header(holder="Tenstorrent Inc.")
        path.write_text(wrong, encoding="utf-8")
        result, output = self.run_check("attributes.hpp")
        self.assertEqual(result, 1)
        self.assertIn("attributes.hpp", output)
        self.assertEqual(path.read_text(encoding="utf-8"), wrong)
        correct = header()
        path.write_text(correct, encoding="utf-8")
        self.assertEqual(self.run_check("attributes.hpp"), (0, ""))
        self.assertEqual(path.read_text(encoding="utf-8"), correct)

    def test_ignored_and_non_source_files(self):
        (self.root / "third_party").mkdir()
        (self.root / "third_party/a.cpp").write_text("no header", encoding="utf-8")
        (self.root / "README.md").write_text("no header", encoding="utf-8")
        self.assertEqual(self.run_check("third_party/a.cpp", "README.md"), (0, ""))

    def test_missing_unreadable_and_invalid_utf8_sources_fail(self):
        (self.root / "bad.py").write_bytes(b"\xff")
        self.assertEqual(self.run_check("missing.py")[0], 1)
        self.assertEqual(self.run_check("bad.py")[0], 1)
        path = self.root / "a.py"
        path.write_text(header("#"), encoding="utf-8")
        config = self.config.read_text(encoding="utf-8")
        with patch.object(Path, "read_text", side_effect=[config, PermissionError("denied")]):
            result, output = self.run_check("a.py")
            self.assertEqual(result, 1)
            self.assertIn("a.py: denied", output)

    def test_spaces_and_absolute_paths(self):
        path = self.root / "my source.hpp"
        path.write_text(header(), encoding="utf-8")
        self.assertEqual(self.run_check("my source.hpp", str(path)), (0, ""))

    def test_outside_path_is_rejected(self):
        result, _ = self.run_check("../outside.py")
        self.assertEqual(result, 1)

    def test_missing_or_invalid_configuration_fails(self):
        for config in ("ignore: []", "ignore:\n  include: [7]\n", "ignore: ["):
            with self.subTest(config=config):
                self.config.write_text(config, encoding="utf-8")
                self.assertEqual(self.run_check("a.py")[0], 1)
        self.config.unlink()
        self.assertEqual(self.run_check("a.py")[0], 1)

    def test_no_paths_reports_usage(self):
        result, output = self.run_check()
        self.assertEqual(result, 2)
        self.assertIn("usage:", output)


class HookConfigTests(unittest.TestCase):
    def test_hooks_cover_source_suffixes_and_config_changes(self):
        config = yaml.safe_load((checker.REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
        hooks = {hook["id"]: hook for repo in config["repos"] if repo["repo"] == "local" for hook in repo["hooks"]}
        for suffix in checker.SOURCE_SUFFIXES:
            with self.subTest(suffix=suffix):
                self.assertRegex("source" + suffix, hooks["check-spdx-headers"]["files"])
        self.assertRegex("src/CMakeLists.txt", hooks["check-spdx-headers"]["files"])
        self.assertIsNone(re.search(hooks["check-spdx-headers"]["files"], "README.md"))
        for name in (
            "scripts/check_spdx_headers.py",
            "scripts/test_check_spdx_headers.py",
            ".github/spdx_ignore.yaml",
            ".pre-commit-config.yaml",
        ):
            with self.subTest(name=name):
                self.assertRegex(name, hooks["test-spdx-headers"]["files"])


if __name__ == "__main__":
    unittest.main()
