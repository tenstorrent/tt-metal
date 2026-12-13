#!/usr/bin/env python3
"""probe1745.py: which model names TT Console lists (GET only; the key is read as in console1745.py, never printed)."""
import json, sys
import importlib.util
spec = importlib.util.spec_from_file_location("c", "/home/smarton/fasth3/tt-metal/tt-project/t1745/console1745.py")
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
for p in sys.argv[1:] or ("/v1/models",):
    code, body = c.call("GET", p)
    print("GET", p, code, len(body))
    try:
        j = json.loads(body)
        items = j.get("data") or j.get("models") if isinstance(j, dict) else j
        if isinstance(j, dict): print("  keys", list(j.keys())[:12])
        for it in items or []:
            if isinstance(it, dict):
                print("  ", c.clean(json.dumps({k: v for k, v in it.items() if k in ("id", "name", "type", "task", "object", "owned_by", "modalities", "status", "capabilities")})[:300]))
            else:
                print("  ", c.clean(str(it)[:200]))
        if not items: print("  ", c.clean(body[:600]))
    except Exception:
        print("  ", c.clean(body[:600]))
