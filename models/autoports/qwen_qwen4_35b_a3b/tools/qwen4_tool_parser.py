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


def _function_holder(tool):
    """the object that carries a function tool's name / parameters: tool.function for chat completions tools
    ({"type": "function", "function": {...}}), the tool itself for Responses API tools ({"type": "function", "name",
    "parameters"}, flat). None for anything else (Responses file_search / web_search / mcp tools, unknown shapes):
    those are never touched."""
    if getattr(tool, "type", "function") != "function":
        return None
    f = getattr(tool, "function", None)
    holder = f if f is not None else tool
    if not hasattr(holder, "parameters") or not hasattr(holder, "model_copy"):
        return None
    return holder


def _with_parameters(tool, holder, params):
    """a copy of tool whose function parameters are params (tool itself is not modified)"""
    new = holder.model_copy(update={"parameters": params})
    return new if holder is tool else tool.model_copy(update={"function": new})


def _fix_request(request):
    for t in getattr(request, "tools", None) or []:
        h = _function_holder(t)
        p = getattr(h, "parameters", None)
        if isinstance(p, dict) and "$ref" in str(p):
            h.parameters = normalize(p)
    rf = getattr(request, "response_format", None)
    js = getattr(rf, "json_schema", None)
    s = getattr(js, "json_schema", None)
    if isinstance(s, dict) and "$ref" in str(s):
        js.json_schema = normalize(s)
    return request


# JSON-schema keywords this vLLM's XGrammar (0.2.8) compiles into a grammar that rejects valid values: patternProperties
# (the regex becomes a literal key: {"x_": 340} instead of {"x_signups": -12}) and propertyNames with a pattern (rejects
# matching keys). Strict tool calling (--tool-strict-level parameter, RC1.5) then forces a wrong answer (STRICT-TC
# 13:58Z: 8/2855 value_mismatch, all patternProperties). The grammar gets a relaxed copy of such a parameter: its type
# only (unconstrained inside); keywords on the parameters object itself are dropped. contains / minContains /
# maxContains are rewritten instead (rewrite_contains), and every array is given items (open_bare_arrays): in the
# qwen_xml grammar an array schema without items accepts only [] (cand-1b: search_orders {"terms": []}). The prompt and
# the argument typing keep the client's schema (request.tools is untouched).
UNSUPPORTED_KEYWORDS = ("patternProperties", "propertyNames")
_CONTAINS = ("contains", "minContains", "maxContains")
_NAME_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SUBSCHEMA = ("items", "additionalProperties", "contains", "not", "if", "then", "else", "propertyNames",
              "unevaluatedItems", "unevaluatedProperties", "additionalItems")  # fmt: skip
_SUBSCHEMA_LISTS = ("allOf", "anyOf", "oneOf", "prefixItems")


def _map_schema(node, fn):
    """fn applied bottom-up to every (sub)schema dict of node; copy-on-write, so node itself is returned when nothing
    changes. Name maps (properties, $defs, ...) are walked by value: a property named "contains" is not a keyword."""
    if not isinstance(node, dict):
        return node
    out = None
    for k, v in node.items():
        if k in _NAME_MAPS and isinstance(v, dict):
            nv = {n: _map_schema(sub, fn) for n, sub in v.items()}
            nv = v if all(nv[n] is v[n] for n in v) else nv
        elif k in _SUBSCHEMA:
            nv = _map_schema(v, fn)
        elif k in _SUBSCHEMA_LISTS and isinstance(v, list):
            nv = [_map_schema(sub, fn) for sub in v]
            nv = v if all(a is b for a, b in zip(nv, v)) else nv
        else:
            continue
        if nv is not v:
            out = dict(out if out is not None else node)
            out[k] = nv
    node = out if out is not None else node
    return fn(node)


def _rewrite_contains_node(node):
    if not any(k in node for k in _CONTAINS):
        return node
    out = {k: v for k, v in node.items() if k not in _CONTAINS}
    m = node.get("minContains", 1)
    if "contains" in node and isinstance(m, int) and m > 0:
        out["minItems"] = max(m, node["minItems"]) if isinstance(node.get("minItems"), int) else m
    return out


def rewrite_contains(schema):
    """contains / minContains / maxContains dropped, minItems raised to minContains (default 1). Sound: an array valid
    under the original has at least minContains items. XGrammar 0.2.8 cannot be given contains: without items it
    accepts only [], with minContains and no items it fails to compile."""
    return _map_schema(schema, _rewrite_contains_node)


def _open_array_node(node):
    t = node.get("type")
    is_array = t == "array" or (isinstance(t, list) and "array" in t)
    if is_array and "items" not in node and "prefixItems" not in node:
        return {**node, "items": {}}
    return node


def open_bare_arrays(schema):
    """items: {} on every array schema that has none (same meaning in JSON schema). In XGrammar 0.2.8's qwen_xml
    grammar an array without items accepts only []: a strict tool parameter {"type": "array"} forced an empty list."""
    return _map_schema(schema, _open_array_node)


def _uses_unsupported(node, root, seen=()):
    """the unsupported keywords node uses, also through local $refs into root (cycles stop)"""
    found = set()
    if isinstance(node, dict):
        found |= {k for k in UNSUPPORTED_KEYWORDS if k in node}
        r = node.get("$ref")
        if isinstance(r, str) and r not in seen:
            found |= _uses_unsupported(_resolve(root, r), root, seen + (r,))
        for k, v in node.items():
            if k not in ("$defs", "definitions", "const", "enum", "default", "examples"):
                found |= _uses_unsupported(v, root, seen)
    elif isinstance(node, list):
        for v in node:
            found |= _uses_unsupported(v, root, seen)
    return found


def relax_schema(params):
    """(schema for the grammar, {parameter: keywords}) for a tool's parameters schema; the input is not modified and
    is returned as is when nothing needs relaxing"""
    if not isinstance(params, dict):
        return params, {}
    changed, out = {}, None
    top = {k for k in UNSUPPORTED_KEYWORDS if k in params}
    if top:
        out = {k: v for k, v in params.items() if k not in top and k != "additionalProperties"}
        changed["(parameters)"] = top
    props = params.get("properties")
    if isinstance(props, dict):
        new_props = dict(props)
        for name, sch in props.items():
            kw = _uses_unsupported(sch, params)
            if kw:
                new_props[name] = {k: sch[k] for k in ("type", "description") if isinstance(sch, dict) and k in sch}
                changed[name] = kw
        if len(changed) > bool(top):
            out = dict(out if out is not None else params)
            out["properties"] = new_props
    return (out if out is not None else params), changed


_SCHEMA_SHAPE_KEYS = ("properties", "additionalProperties", "patternProperties", "$ref", "anyOf", "oneOf", "allOf")


def close_empty_parameters(params):
    """{"type": "object", "properties": {}} for a tool that declares no parameters: parameters missing, {} or
    {"type": "object"} (OpenAI: an omitted parameters schema is an empty parameter list). As JSON schema those are
    free-form objects, so the strict grammar let the model invent arguments for a no-argument tool (Q's J1). Other
    schemas are returned as is."""
    if params is None:
        return {"type": "object", "properties": {}}
    if isinstance(params, dict) and params.get("type", "object") == "object":
        if not any(k in params for k in _SCHEMA_SHAPE_KEYS):
            return {**params, "type": "object", "properties": {}}
    return params


def _relaxed_tools_request(request):
    """request itself, or a copy whose tools carry close_empty_parameters'd / rewrite_contains'd / relax_schema'd /
    open_bare_arrays'd parameters (for the grammar only)"""
    tools = getattr(request, "tools", None) or []
    new_tools, notes, changed_any = [], [], False
    for t in tools:
        h = _function_holder(t)
        if h is None:  # not a function tool (or an unknown shape): passed on as is
            new_tools.append(t)
            continue
        p = getattr(h, "parameters", None)
        c = close_empty_parameters(p)
        r = rewrite_contains(c)
        q, changed = relax_schema(r)
        q = open_bare_arrays(q)
        if r is not c:
            changed = {"(contains -> minItems)": {"contains"}, **changed}
        if q is not p:
            t = _with_parameters(t, h, q)
            changed_any = True
        if changed:
            kws = ", ".join(f"{k} ({'/'.join(sorted(v))})" for k, v in changed.items())
            notes.append(f"{getattr(h, 'name', '?')}: {kws}")
        new_tools.append(t)
    if not changed_any:
        return request
    if not notes:
        return request.model_copy(update={"tools": new_tools})
    _log.info("strict tool grammar: schema keywords XGrammar mis-compiles, rewritten or left unconstrained: %s",
              "; ".join(notes))  # fmt: skip
    return request.model_copy(update={"tools": new_tools})


import ast  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402

_log = logging.getLogger("vllm.qwen4_tool_parser")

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


ENVELOPE_MAX_WHITESPACE = 2
"""Most consecutive whitespace characters the tool-call grammar admits between and around parameters (JSON-typed
values included). String values are free text and are not limited."""


def fix_tool_call_envelope(tag):
    """Make xgrammar's qwen_3_coder tool-call tags accept every call the chat template renders, and nothing endless.

    xgrammar 0.2.8 begins each call with "<tool_call>\n<function=NAME>\n" and ends it with
    "\n</function>\n</tool_call>".
    The template renders a call without arguments as "<function=NAME>\n</function>": one newline, where the grammar
    wants two. The model's natural "</function>" is then masked, the stop token stays masked inside the call, and the
    unbounded whitespace the JSON grammar allows absorbs the probability until max_tokens (C rc2_probe: 3/64 at the cap,
    all on a no-argument tool). Arguments in another order than the schema's are rejected the same way. Per call tag:
    the begin tag drops its trailing newline (the content's whitespace takes it), parameters are accepted in any order,
    and whitespace runs are capped at ENVELOPE_MAX_WHITESPACE. Mutates ``tag`` in place and returns it (None passes)."""
    from xgrammar.structural_tag import JSONSchemaFormat, TagFormat

    def visit(node):
        content = getattr(node, "content", None)
        if isinstance(node, TagFormat) and isinstance(content, JSONSchemaFormat) and content.style == "qwen_xml":
            if node.begin.startswith("<tool_call>") and node.begin.endswith(">\n"):
                node.begin = node.begin[:-1]
            node.content.any_order = True
            node.content.max_whitespace_cnt = ENVELOPE_MAX_WHITESPACE
        if isinstance(node, (list, tuple)):
            for x in node:
                visit(x)
        elif hasattr(type(node), "model_fields"):
            for name in type(node).model_fields:
                visit(getattr(node, name))

    if tag is not None:
        visit(tag.format)
    return tag


class Qwen4CoderToolParser(Qwen3EngineToolParser):  # type: ignore[valid-type, misc]
    _parser_engine_cls = Qwen4Parser

    def get_structural_tag(self, request, **kw):
        tag = super().get_structural_tag(_relaxed_tools_request(_fix_request(request)), **kw)
        return fix_tool_call_envelope(tag)

    def adjust_request(self, request):
        return super().adjust_request(_fix_request(request))


ToolParserManager.register_module(name="qwen4_coder", module=Qwen4CoderToolParser)


# ---- stop strings apply to the answer, not to the reasoning (Q's J1 F5). vLLM 0.33 matches `stop` against the whole
# detokenized output, so a stop string the model writes while thinking ends the request inside <think>: content null,
# finish_reason "stop". OpenAI/OpenRouter apply stop to the visible output. When the prompt ends with <think> (thinking
# on; off renders <think></think>), stop strings are checked only from the first token after </think>. Token ids and
# texts are unchanged; only where a stop string may match moves. This module is the --tool-parser-plugin, so it is
# imported in the API server process, which runs the detokenizer (AsyncLLM output processor).


def _install_reasoning_stop():
    from vllm.v1.engine import detokenizer as _dt

    base = _dt.BaseIncrementalDetokenizer
    if getattr(base, "_qwen4_reasoning_stop", False):
        return
    orig_init, orig_update = base.__init__, base.update
    ids = {}  # id(tokenizer) -> (<think> id, </think> id) or None

    def think_ids(tok):
        key = id(tok)
        if key not in ids:
            try:
                a, b = tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")
                unk = getattr(tok, "unk_token_id", None)
                ids[key] = (a, b) if isinstance(a, int) and isinstance(b, int) and unk not in (a, b) else None
            except Exception:  # a tokenizer without these tokens: plain vLLM behaviour
                ids[key] = None
        return ids[key]

    def __init__(self, request, *a, **kw):
        orig_init(self, request, *a, **kw)
        p = getattr(request, "prompt_token_ids", None)
        self._q4_last_prompt = p[-1] if p else None
        self._q4_end = None  # </think> id while the output is reasoning; None once it is not (or never was)
        self._q4_undecided = bool(self.stop)

    def update(self, new_token_ids, stop_terminated):
        if self._q4_undecided:
            self._q4_undecided = False
            t = think_ids(getattr(self, "tokenizer", None))
            if t is not None and self._q4_last_prompt == t[0]:
                self._q4_end = t[1]
        if self._q4_end is None or not new_token_ids:
            return orig_update(self, new_token_ids, stop_terminated)
        end = self._q4_end
        i = new_token_ids.index(end) + 1 if end in new_token_ids else len(new_token_ids)
        head, rest = new_token_ids[:i], new_token_ids[i:]
        stop, self.stop = self.stop, []
        try:
            orig_update(self, head, stop_terminated and not rest)
        finally:
            self.stop = stop
        if head[-1] == end:
            self._q4_end = None
        return orig_update(self, rest, stop_terminated) if rest else None

    base.__init__, base.update, base._qwen4_reasoning_stop = __init__, update, True


_install_reasoning_stop()
