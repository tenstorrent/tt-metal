import ast
from pathlib import Path

MODEL = Path("models/demos/qwen38_flash_next/tt/model.py")


def test_active_guard_precedes_slot_mutation():
    tree = ast.parse(MODEL.read_text())

    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(isinstance(child, ast.FunctionDef) and child.name == "_prefill_slots_cached" for child in node.body)
    )

    method = next(
        child for child in cls.body if isinstance(child, ast.FunctionDef) and child.name == "_prefill_slots_cached"
    )

    source = ast.get_source_segment(MODEL.read_text(), method)

    assert "other_live = table.live.clone()" in source
    assert "return self._prefill_slots_eager(" in source

    assert source.index("other_live = table.live.clone()") < (source.index("table.start(prompts)"))
    assert source.index("other_live = table.live.clone()") < (source.index("layer.restart_users(new)"))
