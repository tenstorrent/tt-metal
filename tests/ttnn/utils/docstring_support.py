# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Read a ttnn op's supported dtypes, layouts and interleaved buffer types from its docstring, so a test can run the
op on exactly those.

The helpers read the dtype/layout table and the interleaved and sharded Memory Support items.
A test parametrized with them follows the docstring: a dtype, layout or buffer type added to the docstring must work,
and one the op stops supporting fails until the docstring drops it.

The helpers run while pytest collects. If a docstring can't be read, they return a single case that fails with the
reason, so the rest of the test module still collects and runs.
"""

import re

import pytest
import ttnn

_LAYOUTS = {"TILE": ttnn.TILE_LAYOUT, "ROW_MAJOR": ttnn.ROW_MAJOR_LAYOUT}


def _list_table_rows(doc, caption):
    """Cells of each row of the ``.. list-table::`` that directly follows ``caption``, header row included.

    The first non-blank line after the caption must be the directive, so a caption without its own table is never
    matched to a later one. Blank lines between rows are skipped. The table ends at the first non-blank line that is
    not indented under the directive, or that is neither one of its rows nor indented under one, so text after the
    table is never read as part of it, even when the table has no rows.
    """
    lines = [line for line in doc[doc.index(caption) :].splitlines()[1:] if line.strip()]
    assert lines and lines[0].strip().startswith(".. list-table::"), f"no list-table directly after '{caption}'"
    directive_indent = len(lines[0]) - len(lines[0].lstrip())
    rows = []
    row_indent = None
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= directive_indent:
            break
        if stripped.startswith("* -") and row_indent in (None, indent):
            row_indent = indent
            rows.append([stripped[len("* -") :].strip()])
        elif rows and indent > row_indent and stripped.startswith("- "):
            rows[-1].append(stripped[len("- ") :].strip())
        elif rows and indent > row_indent:
            rows[-1][-1] += " " + stripped
        elif rows:
            break
    return rows


def _memory_support_items(doc):
    """The items of the docstring's Memory Support list, each with its wrapped continuation lines joined into it.

    The list ends at the first non-blank line that is neither one of its items nor indented under one.
    """
    items = []
    item_indent = None
    for line in doc.split("Memory Support:", 1)[1].splitlines()[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        if stripped.startswith("- ") and item_indent in (None, indent):
            item_indent = indent
            items.append(stripped[len("- ") :].strip())
        elif items and indent > item_indent:
            items[-1] += " " + stripped
        else:
            break
    return items


class UnreadableDocstring(str):
    """Stands in for a parameter when the docstring can't be read; using it fails the test with the reason."""


def _unreadable_params(op, what, error, arity):
    reason = UnreadableDocstring(f"could not read the {what} from the {op} docstring: {error}")
    return [pytest.param(*([reason] * arity), id="docstring-unreadable")]


def check_readable(*values):
    """Fail the test if any value stands in for an unreadable docstring."""
    for value in values:
        if isinstance(value, UnreadableDocstring):
            pytest.fail(value)


def docstring_dtype_layout_params(op, caption="Supported dtypes and layouts"):
    """One ``pytest.param(dtype, layout)`` per combination in the docstring table that follows ``caption``.

    The table must start with a ``Dtypes`` / ``Layouts`` header row, so a table without that header fails the test
    instead of losing its first row.
    """
    try:
        doc = op.__doc__
        params = []
        rows = _list_table_rows(doc, caption)
        assert all(len(row) == 2 for row in rows), f"expected two cells per row after '{caption}', got {rows}"
        assert rows[:1] == [["Dtypes", "Layouts"]], f"no Dtypes/Layouts header row after '{caption}', got {rows[:1]}"
        for dtypes, layouts in rows[1:]:
            for dtype_name in dtypes.split(","):
                for layout_name in layouts.split(","):
                    dtype = getattr(ttnn.DataType, dtype_name.strip())
                    layout = _LAYOUTS[layout_name.strip()]
                    params.append(pytest.param(dtype, layout, id=f"{dtype_name.strip()}-{layout_name.strip()}"))
        assert params, f"no dtype/layout table after '{caption}'"
        return params
    except Exception as error:
        return _unreadable_params(op, "dtype/layout table", error, arity=2)


def docstring_chip_dtype_layout_params(op, chip):
    """One ``pytest.param(dtype, layout)`` per dtype that the docstring adds for one chip only, in a sentence of the
    form "On <chip>, ... ``<DTYPE>``, ``<DTYPE>`` or ``<DTYPE>`` tensor(s) in <LAYOUT> layout", such as
    ``chip="Blackhole"`` or ``chip="Quasar"``. A test that uses them must skip on other chips.

    Each dtype must name a ``ttnn.DataType`` and the layout a ``ttnn.Layout``; any other name fails the test.
    """
    try:
        text = " ".join(op.__doc__.split())
        names = r"``\w+``(?:(?:, | or )``\w+``)*"
        found = re.findall(rf"On {re.escape(chip)}, [^.]*?({names}) tensors? in (\w+) layout", text)
        assert found, f"no 'On {chip}, ... ``<DTYPE>`` tensor in <LAYOUT> layout' sentence"
        params = []
        for dtype_names, layout_name in found:
            layout = getattr(ttnn.Layout, layout_name, None)
            assert isinstance(layout, ttnn.Layout), f"not a ttnn.Layout: {layout_name}"
            for dtype_name in re.findall(r"``(\w+)``", dtype_names):
                dtype = getattr(ttnn.DataType, dtype_name, None)
                assert isinstance(dtype, ttnn.DataType), f"not a ttnn.DataType: {dtype_name}"
                params.append(pytest.param(dtype, layout, id=f"{dtype_name}-{layout_name}"))
        return params
    except Exception as error:
        return _unreadable_params(op, f"{chip} dtypes", error, arity=2)


def docstring_blackhole_dtype_layout_params(op):
    """The dtypes the docstring adds for Blackhole only; see ``docstring_chip_dtype_layout_params``."""
    return docstring_chip_dtype_layout_params(op, "Blackhole")


def docstring_dtype_conversion_params(op, source, target):
    """One ``pytest.param(source_dtype, target_dtype)`` per dtype change the docstring lists, in clauses of the form
    "a ``<DTYPE>`` or ``<DTYPE>`` <source> can give a ``<DTYPE>`` or ``<DTYPE>`` <target>". ``can give`` may also read
    ``can be copied into`` or ``into``, or be left out. ``source`` and ``target`` are the words the docstring uses for
    the two tensors, such as ``"input"`` and ``"output"``. A pair of the same dtype is left out.

    Every name must be a ``ttnn.DataType``, and at least one clause must be found; anything else fails the test.
    """
    try:
        names = r"``\w+``(?:(?:, | or )``\w+``)*"
        verb = r"(?:can give |can be copied into |into )?"
        clause = rf"\b[Aa]n? ({names}) {re.escape(source)} {verb}an? ({names}) {re.escape(target)}(?!\w)"
        found = re.findall(clause, " ".join(op.__doc__.split()))
        assert found, f"no 'a ``<DTYPE>`` {source} can give a ``<DTYPE>`` {target}' clause"
        pairs = {}
        for sources, targets in found:
            source_names, target_names = re.findall(r"``(\w+)``", sources), re.findall(r"``(\w+)``", targets)
            unknown = [
                n for n in source_names + target_names if not isinstance(getattr(ttnn.DataType, n, None), ttnn.DataType)
            ]
            assert not unknown, f"not a ttnn.DataType: {unknown}"
            for source_name in source_names:
                for target_name in target_names:
                    if source_name != target_name:
                        pairs[(source_name, target_name)] = None
        assert pairs, "the dtype-change clauses name no change of dtype"
        return [pytest.param(getattr(ttnn.DataType, s), getattr(ttnn.DataType, t), id=f"{s}-to-{t}") for s, t in pairs]
    except Exception as error:
        return _unreadable_params(op, "dtype changes", error, arity=2)


def docstring_quasar_dtypes(op, tensor):
    """The dtypes the docstring's Quasar sentence allows for ``tensor``, ``"input"`` or ``"output"``: "On Quasar, the
    input must be a ``<DTYPE>``, ``<DTYPE>`` or ``<DTYPE>`` tensor, and the output must be ``<DTYPE>``, ``<DTYPE>`` or
    ``<DTYPE>``.".

    Every name must be a ``ttnn.DataType``, and the sentence must be found; anything else fails the test.
    """
    text = " ".join(op.__doc__.split())
    match = re.search(r"On Quasar, the input must be an? (.+?) tensor, and the output must be (.+?)\.(?:\s|$)", text)
    assert match, "no 'On Quasar, the input must be ... tensor, and the output must be ...' sentence"
    names = re.findall(r"``(\w+)``", match.group({"input": 1, "output": 2}[tensor]))
    assert names, f"no dtype names for the {tensor} in the Quasar sentence"
    unknown = [n for n in names if not isinstance(getattr(ttnn.DataType, n, None), ttnn.DataType)]
    assert not unknown, f"not a ttnn.DataType: {unknown}"
    return [getattr(ttnn.DataType, n) for n in names]


def docstring_interleaved_buffer_type_params(op, label=None):
    """One ``pytest.param(buffer_type)`` per buffer type on the docstring's interleaved Memory Support item.

    ``label`` picks the item that starts with it, such as ``"Output"`` when the docstring lists input and output
    placement in separate items. By default the first item that mentions interleaved placement is used. An item
    wrapped over several lines is read as one line.

    Every word in the interleaved clause other than ``and`` and ``or`` must name a ``ttnn.BufferType``. Any other
    word fails the test, so no buffer type the docstring lists is left untested.
    """
    try:
        items = [item for item in _memory_support_items(op.__doc__) if re.search(r"\binterleaved\b", item, re.I)]
        if label is not None:
            items = [item for item in items if item.startswith(label)]
        line = items[0]
        clause = re.split(r";|\.(?:\s|$)", line.split("nterleaved", 1)[1])[0]
        names = [word for word in re.findall(r"[^\s,:]+", clause) if word not in ("and", "or")]
        assert names, f"no buffer type on the interleaved line: {line!r}"
        unknown = [name for name in names if not isinstance(getattr(ttnn.BufferType, name, None), ttnn.BufferType)]
        assert not unknown, f"not a ttnn.BufferType: {unknown} on the interleaved line: {line!r}"
        return [pytest.param(getattr(ttnn.BufferType, name), id=name) for name in dict.fromkeys(names)]
    except Exception as error:
        return _unreadable_params(op, "interleaved Memory Support line", error, arity=1)


def docstring_sharded_params(op, label):
    """One ``pytest.param(memory_layout, buffer_type)`` per shard layout and buffer type on the docstring's Memory
    Support item that starts with ``label``, such as ``"Input"`` or ``"Output"``. The item reads like
    ``- Output: HEIGHT_SHARDED and BLOCK_SHARDED in L1; HEIGHT_SHARDED in DRAM``, and an item wrapped over several lines
    is read as one line.

    In each clause, every word before ``in`` other than ``and`` must name a ``ttnn.TensorMemoryLayout``, and the word
    after it a ``ttnn.BufferType``. Anything else fails the test.
    """
    try:
        items = [item for item in _memory_support_items(op.__doc__) if item.startswith(f"{label}:")]
        assert items, f"no '- {label}:' Memory Support item"
        params = []
        for clause in items[0][len(label) + 1 :].split(";"):
            match = re.fullmatch(r"\s*(.+?)\s+in\s+(\w+)\s*", clause)
            assert match, f"no '<shard layouts> in <buffer type>' in {clause!r}"
            layout_names, buffer_name = match.groups()
            buffer_type = getattr(ttnn.BufferType, buffer_name, None)
            assert isinstance(buffer_type, ttnn.BufferType), f"not a ttnn.BufferType: {buffer_name}"
            names = [name for name in re.findall(r"[^\s,]+", layout_names) if name != "and"]
            assert names, f"no shard layouts in {clause!r}"
            for name in names:
                memory_layout = getattr(ttnn.TensorMemoryLayout, name, None)
                assert isinstance(memory_layout, ttnn.TensorMemoryLayout), f"not a ttnn.TensorMemoryLayout: {name}"
                params.append(pytest.param(memory_layout, buffer_type, id=f"{name}-{buffer_name}"))
        return params
    except Exception as error:
        return _unreadable_params(op, f"{label} Memory Support item", error, arity=2)


def interleaved_memory_config(buffer_type):
    check_readable(buffer_type)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)
