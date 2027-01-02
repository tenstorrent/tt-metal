# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Check source-file SPDX headers without changing files or copyright years.

The centralized CI checker still validates license expressions. This local hook
checks for missing tags and the incorrect company name reported in #37352.
Existing third-party notices and other Tenstorrent legal entities are preserved.
"""

import ast
import fnmatch
import io
from pathlib import Path
import re
import sys
import tokenize

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".inl",
    ".cu",
    ".cuh",
    ".py",
    ".sh",
    ".bash",
    ".cmake",
}
HASH_SUFFIXES = {".py", ".sh", ".bash", ".cmake"}
INCORRECT_HOLDER = re.compile(r"\bTenstorrent\s*,?\s+Inc\b\.?", re.IGNORECASE)


def load_ignore_patterns(root):
    """Use the same repository-specific exclusions as the centralized checker."""
    config = yaml.safe_load((root / ".github/spdx_ignore.yaml").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("ignore"), dict):
        raise ValueError("expected an ignore mapping in .github/spdx_ignore.yaml")
    patterns = config["ignore"].get("include", [])
    if not isinstance(patterns, list) or not all(isinstance(pattern, str) and pattern for pattern in patterns):
        raise ValueError("ignore.include must be a list of nonempty path patterns")
    return patterns if config["ignore"].get("perform_check", False) is False else []


def is_ignored(path, patterns):
    """Match root-relative paths, directory exclusions and basename globs."""
    path = path.replace("\\", "/").removeprefix("./")
    for pattern in patterns:
        pattern = pattern.replace("\\", "/")
        anchored = pattern.startswith("/")
        pattern = pattern.strip("/")
        if fnmatch.fnmatchcase(path, pattern) or (not anchored and fnmatch.fnmatchcase(Path(path).name, pattern)):
            return True
        if path.startswith(pattern + "/"):
            return True
        if not anchored and "/" not in pattern and pattern in path.split("/"):
            return True
    return False


def check_header(text, path):
    """Validate leading comments or a Python module docstring, never tags after code."""
    hash_comments = path.suffix in HASH_SUFFIXES or path.name == "CMakeLists.txt"
    comment = re.compile(r"\s+|\#[^\n]*" if hash_comments else r"\s+|//[^\n]*|/\*.*?\*/", re.DOTALL)
    text = text.removeprefix("\ufeff")
    comments = []
    offset = 0
    while match := comment.match(text, offset):
        token = match.group()
        if token.startswith("#"):
            comments.append(token[1:])
        elif token.startswith("//"):
            comments.append(token[2:])
        elif token.startswith("/*"):
            comments.extend(re.sub(r"^\s*\* ?", "", line) for line in token[2:-2].splitlines())
        offset = match.end()
    if path.suffix == ".py":
        # The centralized checker's Python notice template is a module docstring.
        # A string assigned to a variable or used in an expression is not a header.
        try:
            tokens = tokenize.generate_tokens(io.StringIO(text[offset:]).readline)
            first = next(tokens)
            following = next(tokens)
            while following.type == tokenize.COMMENT:
                following = next(tokens)
            if first.type == tokenize.STRING and following.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
                value = ast.literal_eval(first.string)
                if isinstance(value, str):
                    comments.extend(value.splitlines())
        except (StopIteration, SyntaxError, ValueError, tokenize.TokenError):
            # An absent or invalid docstring contributes no SPDX tags.
            pass
    header = "\n".join(comments)
    notices = re.findall(r"^[ \t]*SPDX-FileCopyrightText:[ \t]*(.*)$", header, re.MULTILINE)
    licenses = re.findall(r"^[ \t]*SPDX-License-Identifier:[ \t]*(.*)$", header, re.MULTILINE)
    errors = []
    if not notices or any(not notice.strip() for notice in notices):
        errors.append("missing or empty SPDX-FileCopyrightText in the file header")
    if not licenses or any(not license.strip() for license in licenses):
        errors.append("missing or empty SPDX-License-Identifier in the file header")
    if any(INCORRECT_HOLDER.search(notice) for notice in notices):
        errors.append("use 'Tenstorrent USA, Inc.' instead of 'Tenstorrent Inc.' (see CONTRIBUTING.md)")
    return errors


def main(paths, root=REPO_ROOT):
    if not paths:
        print("usage: check_spdx_headers.py FILE ...", file=sys.stderr)
        return 2
    try:
        patterns = load_ignore_patterns(root)
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"SPDX configuration: {error}", file=sys.stderr)
        return 1
    failed = False
    for name in paths:
        path = root / name
        if path.suffix not in SOURCE_SUFFIXES and path.name != "CMakeLists.txt":
            continue
        try:
            relative = path.absolute().relative_to(root).as_posix()
            if is_ignored(relative, patterns):
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("source path must be a regular file within the repository")
            errors = check_header(path.read_text(encoding="utf-8"), path)
        except (OSError, UnicodeError, ValueError) as error:
            errors = [str(error)]
        for error in errors:
            print(f"{name}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
