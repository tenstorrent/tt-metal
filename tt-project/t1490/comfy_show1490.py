#!/usr/bin/env python3
"""comfy_show1490.py COMFY_DIR FILE:FUNC...: print the source of the named top-level functions of the staged
ComfyUI as text. Run with python3 -I -B from outside COMFY_DIR: nothing of ComfyUI is imported or run here."""
import ast, hashlib, pathlib, sys

root = pathlib.Path(sys.argv[1])
for item in sys.argv[2:]:
    rel, name = item.split(":")
    text = (root / rel).read_text()
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            src = ast.get_source_segment(text, node)
            print(f"== {rel}:{node.lineno} {name} sha256 {hashlib.sha256(src.encode()).hexdigest()[:16]}")
            print(src)
