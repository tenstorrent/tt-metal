# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detect_legacy_device_op import check_file_for_legacy_class  # noqa: E402


def _is_legacy(tmp_path, source):
    header = tmp_path / "op.hpp"
    header.write_text(source)
    return check_file_for_legacy_class(str(header))


@pytest.mark.parametrize(
    "source",
    [
        "struct Op {\n    void validate(const Args& args) const;\n};\n",
        # A static member declared just above must not hide a non-static method.
        "struct Op {\n    static constexpr bool enabled = true;\n    void validate(const Args& args) const;\n};\n",
        "struct Op {\n    static void helper();\n    Program create_program(const Args& args) const;\n};\n",
        "struct Op {\n    static int id() { return 0; }\n    Spec compute_output_specs(const Args& args) const;\n};\n",
        "struct Op {\n    // not static like the factories\n    void validate(const Args& args) const;\n};\n",
    ],
)
def test_non_static_method_is_reported(tmp_path, source):
    assert _is_legacy(tmp_path, source)


@pytest.mark.parametrize(
    "source",
    [
        "struct Op {\n    static void validate(const Args& args);\n};\n",
        "struct Op {\n    [[nodiscard]] static std::vector<Spec>\n    compute_output_specs(const Args& args);\n};\n",
        "struct Op {\n    template <typename T>\n    static Program create_program_at(const T& args);\n};\n",
        "struct Op {\n    static ProgramFactory<A, B> create_program(\n        const Args& args);\n};\n",
    ],
)
def test_static_method_is_accepted(tmp_path, source):
    assert not _is_legacy(tmp_path, source)


@pytest.mark.parametrize(
    "body",
    [
        "validate(args);",
        "if (enabled) {\n            validate(args);\n        }",
        "return Base::compute_output_specs(args);",
        "return create_program(args);",
        "auto program = factory.create_program(args);",
        "return enabled && validate(args);",
    ],
)
def test_call_is_not_a_declaration(tmp_path, body):
    assert not _is_legacy(
        tmp_path, f"struct Op {{\n    static Spec run(const Args& args) {{\n        {body}\n    }}\n}};\n"
    )
