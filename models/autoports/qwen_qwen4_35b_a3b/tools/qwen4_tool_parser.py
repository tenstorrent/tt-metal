# v2 (C, 12-10, R21 for A): + root anyOf/oneOf/allOf objects, Python-literal fallback (True/False/None, [True], {..True}),
# bare None -> null whenever null is allowed, required+nullable keys left out -> null (final parse only). Base: A ba18b99.
# Tool-call parser plugin for Qwen4 serving: vLLM's qwen3_coder parser, plus local JSON-schema $ref normalization of
# the request's tool parameters (and response_format json_schema) before vLLM builds the structured-output grammar.
# Why: a strict tool whose schema refs "#/$defs/registry~1Model~0v1%20name" (JSON-pointer ~0/~1 and %-escapes) is
# rejected by XGrammar ("Cannot find field"), and the Guidance fallback refuses this (non-fast) tokenizer: HTTP 400
# (C, OpenRouter TCF, 12-10). Normalized schemas accept the same JSON. Loaded by tools/serve_run.sh with
#   --tool-parser-plugin tools/qwen4_tool_parser.py --tool-call-parser qwen4_coder
import copy
from urllib.parse import unquote


def _resolve(root, ref):
    if not isinstance(ref, str) or not ref.startswith("#"):
        return None
    ptr = unquote(ref[1:])
    if ptr == "":
        return root
    if not ptr.startswith("/"):
        return None
    node = root
    for tok in ptr[1:].split("/"):
        tok = tok.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and tok in node:
            node = node[tok]
        elif isinstance(node, list) and tok.isdigit() and int(tok) < len(node):
            node = node[int(tok)]
        else:
            return None
    return node


def _plain(ref):
    """already a one-level ref with a plain name: leave it"""
    for p in ("#/$defs/", "#/definitions/"):
        if ref.startswith(p):
            name = ref[len(p) :]
            return name and all(c.isalnum() or c in "_-." for c in name)
    return False


def normalize(schema):
    if not isinstance(schema, dict):
        return schema
    root = copy.deepcopy(schema)
    names = {}  # original ref string -> new name
    new_defs = {}
    todo = []

    def walk(node):
        if isinstance(node, dict):
            r = node.get("$ref")
            if isinstance(r, str) and r.startswith("#") and not _plain(r):
                if r not in names:
                    tgt = _resolve(schema, r)
                    if tgt is None:
                        return [walk(v) for k, v in node.items() if k != "$ref"]
                    names[r] = f"ref{len(names)}"
                    new_defs[names[r]] = copy.deepcopy(tgt)
                    todo.append(names[r])
                node["$ref"] = "#/$defs/" + names[r]
            for k, v in node.items():
                if k != "$ref":
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(root)
    while todo:  # refs inside copied targets
        walk(new_defs[todo.pop()])
    if new_defs:
        root.setdefault("$defs", {}).update(new_defs)
    return _inline(root, root, ())


def _inline(node, root, stack):
    """Replace local refs by a copy of their target (siblings kept) except on a cycle, so that properties carry their own
    "type": vLLM's tool-argument coercion reads properties[k]["type"] and does not follow $ref (an object behind a ref
    came back as a JSON string). Recursive refs stay refs (their $defs are kept)."""
    if isinstance(node, list):
        return [_inline(v, root, stack) for v in node]
    if not isinstance(node, dict):
        return node
    r = node.get("$ref")
    if isinstance(r, str) and r not in stack and len(stack) < 32:
        tgt = _resolve(root, r)
        if isinstance(tgt, dict):
            merged = {**copy.deepcopy(tgt), **{k: v for k, v in node.items() if k != "$ref"}}
            return _inline(merged, root, stack + (r,))
    return {k: (v if k in ("$defs", "definitions") else _inline(v, root, stack)) for k, v in node.items()}


def _fix_request(request):
    for t in getattr(request, "tools", None) or []:
        f = getattr(t, "function", None)
        p = getattr(f, "parameters", None)
        if isinstance(p, dict) and "$ref" in str(p):
            f.parameters = normalize(p)
    rf = getattr(request, "response_format", None)
    js = getattr(rf, "json_schema", None)
    s = getattr(js, "json_schema", None)
    if isinstance(s, dict) and "$ref" in str(s):
        js.json_schema = normalize(s)
    return request


import ast  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

from vllm.parser.qwen3 import Qwen3Parser  # noqa: E402
from vllm.tool_parsers.abstract_tool_parser import ToolParserManager  # noqa: E402
from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser  # noqa: E402
from vllm.tool_parsers.utils import coerce_to_schema_type, find_tool_properties  # noqa: E402

# ---- argument type coercion (C's R16: TCF on release 0.859; 353 of 376 failures were right values with the wrong JSON
# type). The Qwen XML tool format carries every parameter as text; vLLM types it from the schema but
#   const            -> string   (types are inferred from enum, not from const)
#   $ref             -> string   (refs are not followed; normalize() above inlines them)
#   {} / description -> string   (no type: we try json.loads, else keep the string)
#   "None", type null -> "None"  (only "null" was recognised)
# These change only how returned arguments are typed (serving), never the grammar or the model.
_TYPE_KEYS = ("type", "enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref", "not")
_PY2JSON = ((bool, "boolean"), (int, "integer"), (float, "number"), (str, "string"), (list, "array"), (dict, "object"))


def _jtype(v):
    if v is None:
        return "null"
    for t, n in _PY2JSON:
        if isinstance(v, t):
            return n
    return "string"


def _types(schema):
    """set of JSON types a schema allows, or None if it gives no type information (typeless)."""
    if not isinstance(schema, dict):
        return None
    out = set()
    t = schema.get("type")
    if isinstance(t, str):
        out.add(t)
    elif isinstance(t, list):
        out.update(x for x in t if isinstance(x, str))
    if "const" in schema:
        out.add(_jtype(schema["const"]))
    if isinstance(schema.get("enum"), list):
        out.update(_jtype(v) for v in schema["enum"])
    for k in ("anyOf", "oneOf", "allOf"):
        for sub in schema.get(k) or []:
            st = _types(sub)
            if st is None:
                return None  # a typeless branch allows anything
            out |= st
    if not out:
        if "properties" in schema:
            out.add("object")
        elif "items" in schema:
            out.add("array")
    if not out and not any(k in schema for k in _TYPE_KEYS):
        return None
    return out or None


def _finite(v):
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, list):
        return all(_finite(x) for x in v)
    if isinstance(v, dict):
        return all(_finite(x) for x in v.values())
    return True


_NONE = ("None", "none", "NULL", "Null", "null")


def _pyjson(v):
    """a Python literal as a JSON value (tuple -> list), or raise ValueError"""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError
        return v
    if isinstance(v, (list, tuple)):
        return [_pyjson(x) for x in v]
    if isinstance(v, dict) and all(isinstance(k, str) for k in v):
        return {k: _pyjson(x) for k, x in v.items()}
    raise ValueError


def _literal(text):
    """parse text as JSON, else as a Python literal (True/False/None, [True], {"k": True}); raise ValueError if neither"""
    s = text.strip()
    try:
        v = json.loads(s)
        if _finite(v):
            return v
    except (ValueError, TypeError):
        pass
    try:
        return _pyjson(ast.literal_eval(s))
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        raise ValueError(text) from None


def _fits(v, types):
    t = _jtype(v)
    return t in types or (t == "integer" and "number" in types)


def _branches(schema):
    for k in ("allOf", "anyOf", "oneOf"):
        for sub in schema.get(k) or []:
            if isinstance(sub, dict):
                yield k, sub


def _object_view(schema, value):
    """(properties, required) of an object schema, looking through root-level allOf/anyOf/oneOf: allOf branches are
    merged; for anyOf/oneOf the branch whose properties cover most of the given keys is used (ties: first)."""
    props = dict(schema.get("properties") or {}) if isinstance(schema.get("properties"), dict) else {}
    req = list(schema.get("required") or []) if isinstance(schema.get("required"), list) else []
    keys = set(value) if isinstance(value, dict) else set()
    best = None
    for k, sub in _branches(schema):
        p, r = _object_view(sub, value)
        if k == "allOf":
            props.update({n: s for n, s in p.items() if n not in props})
            req += [x for x in r if x not in req]
        else:
            score = (len(keys & set(p)), -len(set(r) - keys))
            if p and (best is None or score > best[0]):
                best = (score, p, r)
    if best is not None:
        props.update({n: s for n, s in best[1].items() if n not in props})
        req += [x for x in best[2] if x not in req]
    return props, req


def _coerce(value, schema, final=False):
    if isinstance(value, str):
        types = _types(schema)
        if types is None:  # typeless: JSON or a bare Python literal if it parses, else the text
            try:
                return _literal(value)
            except ValueError:
                return value
        if "null" in types and value.strip() in _NONE:
            return None  # also when a string is allowed: a bare None/null there means null (TCF expects null)
        v = coerce_to_schema_type(value, sorted(types))
        if isinstance(v, str) and "string" not in types:
            try:
                lv = _literal(v)
                if _fits(lv, types):
                    v = lv
            except ValueError:
                pass
        return _coerce(v, schema, final) if isinstance(v, (dict, list)) else v
    if isinstance(value, dict) and isinstance(schema, dict):
        props, req = _object_view(schema, value)
        for k in list(value):
            if isinstance(props.get(k), dict):
                value[k] = _coerce(value[k], props[k], final)
        if final:  # a required key the model left out whose schema allows null: null (what a constrained stack emits)
            for k in req:
                if k not in value and isinstance(props.get(k), dict) and "null" in (_types(props[k]) or ()):
                    value[k] = None
        return value
    if isinstance(value, list) and isinstance(schema, dict) and isinstance(schema.get("items"), dict):
        return [_coerce(x, schema["items"], final) for x in value]
    return value


def _tool_params(tools, name):
    for t in tools or []:
        f = getattr(t, "function", None)
        n, p = (getattr(f, "name", None), getattr(f, "parameters", None)) if f is not None else \
            (getattr(t, "name", None), getattr(t, "parameters", None))
        if n == name and isinstance(p, dict):
            return p
    return None


class Qwen4Parser(Qwen3Parser):
    @staticmethod
    def _streamable_string_keys(properties):
        if not properties:  # no top-level properties (e.g. root anyOf/oneOf/allOf): stream no open string, so values
            return set()    # can still be retyped at the end (None = "stream every string" broke root-combinator calls)
        return {k for k, sch in properties.items() if _types(sch) == {"string"}}

    _final = False

    def _flush_arg_converter(self, idx):
        self._final = True
        try:
            return super()._flush_arg_converter(idx)
        finally:
            self._final = False

    def _build_extracted_result(self, *a, **kw):
        self._final = True
        try:
            return super()._build_extracted_result(*a, **kw)
        finally:
            self._final = False

    def _fix_arg_types(self, args_json, func_name):
        if not self._tools or not func_name:
            return args_json
        try:
            args = json.loads(args_json)
        except (json.JSONDecodeError, ValueError):
            return args_json
        if not isinstance(args, dict):
            return args_json
        params = _tool_params(self._tools, func_name)
        if params is None:
            props = find_tool_properties(self._tools, func_name)
            if not props:
                return args_json
            params = {"properties": props}
        if "$ref" in str(params):
            params = normalize(params)
        new = _coerce(args, params, self._final)
        out = json.dumps(new, ensure_ascii=False)
        return out if out != json.dumps(json.loads(args_json), ensure_ascii=False) else args_json


class Qwen4CoderToolParser(Qwen3EngineToolParser):  # type: ignore[valid-type, misc]
    _parser_engine_cls = Qwen4Parser

    def get_structural_tag(self, request, **kw):
        return super().get_structural_tag(_fix_request(request), **kw)

    def adjust_request(self, request):
        return super().adjust_request(_fix_request(request))


ToolParserManager.register_module(name="qwen4_coder", module=Qwen4CoderToolParser)
