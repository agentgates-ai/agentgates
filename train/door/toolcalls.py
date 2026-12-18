"""A chat with a served model, in the shape OpenAI's chat API gives it: the
request checked before any GPU time, the messages put the way the model's own
chat template reads them, and the model's written answer read back into its
words, its thinking and its calls to the tools it was offered.

The base models write a call in one of two forms, as their chat templates
say (read at their pinned revisions, 2026-12-13):

  Qwen3 4B, 30B-A3B, 32B      <tool_call>
                              {"name": "open_position", "arguments": {"market": "BTC", "margin_usd": 20}}
                              </tool_call>

  Qwen3.6 35B-A3B, Qwen3.8    <tool_call>
                              <function=open_position>
                              <parameter=market>
                              BTC
                              </parameter>
                              <parameter=margin_usd>
                              20
                              </parameter>
                              </function>
                              </tool_call>

In the second form every value is written as text; it is read back by the
type the tool's own parameters name (a number, a whole number, true or
false, an object or a list), else as JSON when it reads as JSON, else as
text. A model that thinks writes <think>...</think> before its answer: that
part is its thinking, never its answer. A call cut off by the answer's length
is no call.

Python's standard library only: the door checks requests with it, and the
serving process reads answers with it.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets

CALL_OPEN = "<tool_call>"
CALL_CLOSE = "</tool_call>"
FUNCTION_OPEN = "<function="
FUNCTION_CLOSE = "</function>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

MAX_MESSAGES = 512
MAX_TOOLS = 128
MAX_TOKENS = 16384
DEFAULT_MAX_TOKENS = 1024
TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
PARAMETER_OPEN = "<parameter="
PARAMETER_CLOSE = "</parameter>"
GROUPED = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")


class ChatError(Exception):
    def __init__(self, words: str, code: str = "bad_chat", status: int = 400):
        super().__init__(words)
        self.code = code
        self.status = status


# ── the request ─────────────────────────────────────────────────────────────


def _text_of(content, i: int) -> str | None:
    """A message's content as text: a string, or a list of text parts."""
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if not isinstance(p, dict) or p.get("type") != "text" or not isinstance(p.get("text"), str):
                raise ChatError(f"message {i}: only text is served here (parts of type text)", "text_only")
            parts.append(p["text"])
        return "".join(parts)
    raise ChatError(f"message {i}: its content is text")


def check_chat(body, served: dict) -> dict:
    """The chat as the serving process takes it, or ChatError with what is
    wrong. `served` is the door's serving state: the model served, its method
    and its base. A model trained as an adapter also answers as its base
    model, with its adapter off: name the base in "model"."""
    if not isinstance(body, dict):
        raise ChatError('a chat is a JSON object: {"messages": [{"role": "user", "content": "..."}]}')
    if body.get("stream"):
        raise ChatError('answers come whole here: send "stream": false', "no_stream")
    if body.get("n", 1) != 1:
        raise ChatError('"n" is 1: one answer a call')
    model = body.get("model")
    adapter = True
    if model is not None and model != served.get("model"):
        if served.get("method") == "lora" and model == served.get("base"):
            adapter = False
        else:
            also = f" or its base {served['base']}" if served.get("method") == "lora" else ""
            raise ChatError(f'this machine serves {served.get("model")}{also}, not "{str(model)[:60]}"', "not_served", 409)
    messages = body.get("messages")
    if not isinstance(messages, list) or not 0 < len(messages) <= MAX_MESSAGES:
        raise ChatError(f'"messages" is a list of 1 to {MAX_MESSAGES} messages')
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "tool"):
            raise ChatError(f"message {i}: its role is system, user, assistant or tool")
        if m["role"] == "system" and i != 0:
            raise ChatError(f"message {i}: a system message comes first")
        item = {"role": m["role"], "content": _text_of(m.get("content"), i)}
        calls = m.get("tool_calls")
        if calls is not None:
            if m["role"] != "assistant" or not isinstance(calls, list):
                raise ChatError(f"message {i}: tool_calls are an assistant's list of calls")
            kept = []
            for c in calls:
                f = c.get("function") if isinstance(c, dict) else None
                if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not isinstance(f.get("arguments", "{}"), (str, dict)):
                    raise ChatError(f'message {i}: a tool call is {{"id": "...", "type": "function", "function": {{"name": "...", "arguments": "{{...}}"}}}}')
                kept.append({"id": c.get("id") if isinstance(c.get("id"), str) else None, "type": "function", "function": {"name": f["name"], "arguments": f.get("arguments", "{}")}})
            item["tool_calls"] = kept
        if m["role"] == "assistant" and isinstance(m.get("reasoning_content"), str):
            item["reasoning_content"] = m["reasoning_content"]
        if m["role"] == "tool":
            item["content"] = item["content"] or ""
            if isinstance(m.get("tool_call_id"), str):
                item["tool_call_id"] = m["tool_call_id"]
        out.append(item)
    if not any(m["role"] == "user" for m in out):
        raise ChatError("a chat has at least one user message")
    tools = body.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or len(tools) > MAX_TOOLS:
            raise ChatError(f'"tools" is a list of at most {MAX_TOOLS} functions')
        for t in tools:
            f = t.get("function") if isinstance(t, dict) else None
            if not isinstance(t, dict) or t.get("type", "function") != "function" or not isinstance(f, dict) or not isinstance(f.get("name"), str) or not TOOL_NAME.fullmatch(f["name"]):
                raise ChatError('a tool is {"type": "function", "function": {"name": "<letters, digits, _ . ->", "description": "...", "parameters": {...}}}', "bad_tool")
            if f.get("parameters") is not None and not isinstance(f["parameters"], dict):
                raise ChatError(f'tool {f["name"]}: its parameters are a JSON schema object', "bad_tool")
    choice = body.get("tool_choice", "auto")
    if choice not in ("auto", "none", "required") and not isinstance(choice, dict):
        raise ChatError('"tool_choice" is auto, none or required')
    limit = body.get("max_tokens", body.get("max_completion_tokens", DEFAULT_MAX_TOKENS))
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_TOKENS:
        raise ChatError(f'"max_tokens" is a whole number from 1 to {MAX_TOKENS}')
    req = {"messages": out, "tools": tools if tools and choice != "none" else None, "max_tokens": limit, "adapter": adapter,
           "model": served.get("model") if adapter else served.get("base")}
    for key, low, high in (("temperature", 0.0, 2.0), ("top_p", 0.0, 1.0)):
        v = body.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high or (key == "top_p" and v == 0):
            raise ChatError(f'"{key}" is a number from {low} to {high}' + (" (above 0)" if key == "top_p" else ""))
        req[key] = float(v)
    limit_s = body.get("max_seconds")
    if limit_s is not None:
        if isinstance(limit_s, bool) or not isinstance(limit_s, (int, float)) or not 1 <= limit_s <= 900:
            raise ChatError('"max_seconds" is a number from 1 to 900: how long the answer may take')
        req["max_seconds"] = float(limit_s)
    seed = body.get("seed")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ChatError('"seed" is a whole number')
        req["seed"] = seed
    thinking = body.get("thinking")
    if thinking is not None:
        if not isinstance(thinking, bool):
            raise ChatError('"thinking" is true or false')
        req["thinking"] = thinking
    return req


def call_id9(value: str) -> str:
    """A tool call's id as a chat template reads it: nine letters and digits,
    an id of that shape as it is, any other the first nine of its hash."""
    if len(value) == 9 and value.isascii() and value.isalnum():
        return value
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:9]


def template_messages(messages: list[dict]) -> list[dict]:
    """The messages as the models' chat templates read them: an assistant's
    call arguments as an object (Qwen3.6 and Qwen3.8 walk them as one), each
    call's id and each tool answer's as nine letters and digits, the same id
    always the same nine (call_id9: Mistral's templates refuse any other
    length, and the door's own ids and OpenAI's are longer; GLM-5's puts
    tools' answers in their calls' order by them), no content as empty
    text."""
    out = []
    for m in messages:
        item = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = c.get("function") or {}
                args = f.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {"arguments": args}
                if not isinstance(args, dict):
                    args = {"value": args}
                call = {"type": "function", "function": {"name": f.get("name", ""), "arguments": args}}
                if isinstance(c.get("id"), str) and c["id"]:
                    call["id"] = call_id9(c["id"])
                calls.append(call)
            item["tool_calls"] = calls
        if isinstance(m.get("reasoning_content"), str):
            item["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_call_id"):
            item["tool_call_id"] = call_id9(str(m["tool_call_id"]))
        out.append(item)
    return out


# ── the answer ──────────────────────────────────────────────────────────────


def _first_call(text: str) -> int:
    """Where the first call begins in a text, or -1."""
    at = [i for i in (text.find(CALL_OPEN), text.find(FUNCTION_OPEN)) if i >= 0]
    return min(at) if at else -1


def split_thinking(text: str, opened: bool) -> tuple[str | None, str]:
    """(its thinking, the rest). `opened`: the chat template began the
    answer with <think>, so the model's text starts inside its thinking. A
    model may go from its thinking straight to a call, with no </think>:
    the call ends the thinking, as these models' own templates read it."""
    if THINK_CLOSE in text:
        head, _, rest = text.partition(THINK_CLOSE)
        head = head.split(THINK_OPEN, 1)[-1]
        return head.strip() or None, rest.lstrip("\n")
    stripped = text.lstrip()
    if opened or stripped.startswith(THINK_OPEN):
        inner = stripped[len(THINK_OPEN):] if stripped.startswith(THINK_OPEN) else text
        cut = _first_call(inner)
        if cut >= 0:
            return inner[:cut].strip() or None, inner[cut:]
        return inner.strip() or None, ""
    return None, text


def _schema_of(tools: list, name: str, parameter: str) -> dict | None:
    for t in tools or []:
        f = t.get("function") if isinstance(t, dict) else None
        if isinstance(f, dict) and f.get("name") == name:
            props = (f.get("parameters") or {}).get("properties") or {}
            s = props.get(parameter)
            return s if isinstance(s, dict) else None
    return None


def typed(raw: str, schema: dict | None):
    """A parameter written as text, read by the type its schema names."""
    kind = (schema or {}).get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    t = raw.strip()
    if kind == "string":
        return raw
    if kind in ("number", "integer"):
        # "50%", "$20" and "1,000" are the number they write.
        n = t[:-1].strip() if t.endswith("%") else t
        n = n[1:].strip() if n.startswith("$") else n
        if GROUPED.fullmatch(n):
            n = n.replace(",", "")
        try:
            v = float(n)
        except ValueError:
            return raw
        if v != v or v in (float("inf"), float("-inf")):
            return raw
        return int(v) if v.is_integer() else v
    if kind == "boolean":
        return True if t.lower() == "true" else False if t.lower() == "false" else raw
    if kind in ("object", "array"):
        try:
            return json.loads(t)
        except ValueError:
            return raw
    try:
        return json.loads(t)
    except ValueError:
        return raw


def _call(name: str, args) -> dict:
    return {"id": "call_" + secrets.token_hex(12), "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}}


def read_call(body: str, tools: list) -> dict | None:
    """One call's text (inside <tool_call>), in either form, or None when it
    names no function."""
    b = body.strip()
    if b.startswith("{"):
        try:
            obj = json.loads(b)
        except ValueError:
            obj = None
        if not isinstance(obj, dict):
            return None
        name = obj.get("name")
        if not isinstance(name, str) or not name:
            return None
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                pass
        return _call(name, args)
    m = re.match(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", b, re.S)
    if not m:
        return None
    name = m.group(1).strip()
    params = {}
    for key, raw in _parameters(m.group(2)):
        if raw.startswith("\n"):
            raw = raw[1:]
        if raw.endswith("\n"):
            raw = raw[:-1]
        params[key] = typed(raw, _schema_of(tools, name, key))
    return _call(name, params)


def _parameters(body: str) -> list[tuple[str, str]]:
    """Each <parameter=name>value</parameter> of a call, in order. A value
    left unclosed ends where the next parameter begins, never swallowing it."""
    out = []
    pos = 0
    while True:
        i = body.find(PARAMETER_OPEN, pos)
        if i < 0:
            return out
        j = body.find(">", i)
        if j < 0 or "\n" in body[i:j]:
            return out
        start = j + 1
        ends = [k for k in (body.find(PARAMETER_CLOSE, start), body.find(PARAMETER_OPEN, start)) if k >= 0]
        end = min(ends) if ends else len(body)
        out.append((body[i + len(PARAMETER_OPEN):j].strip(), body[start:end]))
        pos = end + (len(PARAMETER_CLOSE) if body.startswith(PARAMETER_CLOSE, end) else 0)


def read_calls(text: str, tools: list) -> tuple[str, list[dict], bool]:
    """(the words outside the calls, the calls, whether a call was cut off).
    A call's text that names no function stays in the words."""
    words, calls = [], []
    unfinished = False
    pos = 0
    wrapped = CALL_OPEN in text
    opener, closer = (CALL_OPEN, CALL_CLOSE) if wrapped else (FUNCTION_OPEN, FUNCTION_CLOSE)
    while True:
        i = text.find(opener, pos)
        if i < 0:
            words.append(text[pos:])
            break
        words.append(text[pos:i])
        j = text.find(closer, i + len(opener))
        if j < 0:
            unfinished = True
            break
        inner = text[i + len(opener):j] if wrapped else text[i:j + len(closer)]
        call = read_call(inner, tools)
        if call is None:
            words.append(text[i:j + len(closer)])
        else:
            calls.append(call)
        pos = j + len(closer)
    return "".join(words).strip(), calls, unfinished


def read_answer(text: str, tools: list, opened: bool = False) -> dict:
    """The model's written answer as an assistant message's parts."""
    thinking, rest = split_thinking(text, opened)
    content, calls, unfinished = read_calls(rest, tools) if tools else (rest.strip(), [], False)
    return {"content": content, "tool_calls": calls, "reasoning": thinking, "unfinished": unfinished,
            "cut_in_thinking": opened and THINK_CLOSE not in text and _first_call(text) < 0}
