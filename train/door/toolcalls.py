"""A chat with a served model, in the shape OpenAI's chat API gives it: the
request checked before any GPU time, the messages put the way the model's own
chat template reads them, and the model's written answer read back into its
words, its thinking and its calls to the tools it was offered.

A model writes a call the way its own chat template writes one, and a model
trained here learns that form (door/rows.py). The forms read back (each
family's template read at its revision, 2026-12-13 and 2026-12-18):

  qwen      Qwen3 4B, 30B-A3B, 32B, QwQ; Granite 4.1; Hermes-style models
              <tool_call>
              {"name": "open_position", "arguments": {"market": "BTC", "margin_usd": 20}}
              </tool_call>
            Qwen3.5 and on (Qwen3.6, Qwen3.8), Qwen3 Coder, Nemotron 3
              <tool_call>
              <function=open_position>
              <parameter=market>
              BTC
              </parameter>
              </function>
              </tool_call>
  glm       GLM-4.5 (a line each), GLM-4.7, GLM-5 to GLM-5.3 Flash (none)
              <tool_call>open_position<arg_key>market</arg_key><arg_value>BTC</arg_value></tool_call>
  llama3    Llama 3.1 to 3.3 and the models built on them, one call a turn
              {"name": "open_position", "parameters": {"market": "BTC"}}
  mistral   Mistral 7B v0.3: [TOOL_CALLS] [{"name": "open_position", "arguments": {...}, "id": "..."}]
            Ministral 3, Mistral Small 4, Mistral Large 4: [TOOL_CALLS]open_position[ARGS]{...}
  gemma4    Gemma 4: <|tool_call>call:open_position{market:<|"|>BTC<|"|>,margin_usd:20}<tool_call|>
  harmony   gpt-oss: <|channel|>analysis<|message|>...<|end|><|start|>assistant
              to=functions.open_position<|channel|>commentary json<|message|>{...}
  pythonic  Llama 4: [open_position(market="BTC")]; LFM2.5:
              <|tool_call_start|>[open_position(market='BTC')]<|tool_call_end|>
  minimax   MiniMax M2: <minimax:tool_call><invoke name="open_position">
              <parameter name="market">BTC</parameter></invoke></minimax:tool_call>
  minicpm   MiniCPM5: <function name="open_position"><param name="market">BTC</param></function>

Which form a served model writes is found from its own chat template when it
is loaded (reader_for): the template writes a call, the answer is tokenized
and turned back into text as an answer is, and the form whose reader reads
that text back as the same call is the model's. Several forms mark a call
with special tokens (Mistral's [TOOL_CALLS], Gemma 4's <|tool_call>,
gpt-oss's channels), which turning tokens into text drops unless they are
kept: the form names the ones it keeps.

A value written as text (the XML forms, GLM's, Llama 4's) is read back by
the type the tool's own parameters name (a number, a whole number, true or
false, an object or a list), else as JSON when it reads as JSON, else as
text. A model that thinks writes its thinking before its answer
(<think>...</think>; Gemma 4's thought channel, Mistral's [THINK], gpt-oss's
analysis channel): that part is its thinking, never its answer. A call cut
off by the answer's length is no call.

Python's standard library only: the door checks requests with it, and the
serving process reads answers with it.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import secrets

from . import rows as R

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
    text. A call that names no id gets one by its place in the chat, and
    the tool answers after it that name none take their calls' ids in
    order: Mistral's templates refuse a call without one, and Gemma 4's
    names a tool's answer by its call's id."""
    out = []
    given: list[str] = []
    for n, m in enumerate(messages):
        item = {"role": m["role"], "content": m.get("content") or ""}
        if m["role"] != "tool":
            given = []
        if m.get("tool_calls"):
            calls = []
            for k, c in enumerate(m["tool_calls"]):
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
                call["id"] = call_id9(c["id"]) if isinstance(c.get("id"), str) and c["id"] else f"c{n % 10000:04d}{k % 10000:04d}"
                calls.append(call)
            item["tool_calls"] = calls
            given = [c["id"] for c in calls]
        if isinstance(m.get("reasoning_content"), str):
            item["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_call_id"):
            item["tool_call_id"] = call_id9(str(m["tool_call_id"]))
            if item["tool_call_id"] in given:
                given.remove(item["tool_call_id"])
        elif m["role"] == "tool" and given:
            item["tool_call_id"] = given.pop(0)
        out.append(item)
    return out


# ── the answer ──────────────────────────────────────────────────────────────


def _first_call(text: str, opens: tuple = (CALL_OPEN, FUNCTION_OPEN)) -> int:
    """Where the first call begins in a text, or -1."""
    at = [i for i in (text.find(o) for o in opens) if i >= 0]
    return min(at) if at else -1


def split_thinking(text: str, opened: bool, think: tuple = (THINK_OPEN, THINK_CLOSE),
                   opens: tuple = (CALL_OPEN, FUNCTION_OPEN)) -> tuple[str | None, str]:
    """(its thinking, the rest). `opened`: the chat template began the
    answer with the thinking's opening (<think>), so the model's text starts
    inside its thinking. A model may go from its thinking straight to a
    call, with no close: the call ends the thinking, as these models' own
    templates read it. `think` is the form's opening and close of the
    thinking, `opens` where its calls begin."""
    start, close = think
    if close in text:
        head, _, rest = text.partition(close)
        head = head.split(start, 1)[-1]
        return head.strip() or None, rest.lstrip("\n")
    stripped = text.lstrip()
    if opened or stripped.startswith(start):
        inner = stripped[len(start):] if stripped.startswith(start) else text
        cut = _first_call(inner, opens)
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


def _known(name, tools: list) -> bool:
    """A name of a tool the chat offered."""
    return any(isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name") == name for t in tools or [])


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


def _args_of(value):
    """A call's arguments as written: an object, or JSON text of one."""
    if isinstance(value, str):
        try:
            return json.loads(value) if value.strip() else {}
        except ValueError:
            return value
    return {} if value is None else value


def read_call(body: str, tools: list) -> dict | None:
    """One call's text (inside <tool_call>), in either of Qwen's forms, or
    None when it names no function."""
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
        return _call(name, _args_of(obj.get("arguments", obj.get("parameters", {}))))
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
    """Qwen's forms: (the words outside the calls, the calls, whether a call
    was cut off). A call's text that names no function stays in the words."""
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


def _blocks(text: str, opener: str, closer: str, parse) -> tuple[str, list[dict], bool]:
    """(the words outside the calls, the calls, whether a call was cut off)
    for a form that writes each call, or a group of them, between `opener`
    and `closer`. `parse(what is between)` gives its calls, or None when it
    names none: that text then stays in the words."""
    words, calls = [], []
    pos = 0
    while True:
        i = text.find(opener, pos)
        if i < 0:
            words.append(text[pos:])
            return "".join(words).strip(), calls, False
        words.append(text[pos:i])
        j = text.find(closer, i + len(opener))
        if j < 0:
            return "".join(words).strip(), calls, True
        got = parse(text[i + len(opener):j])
        if got:
            calls.extend(got)
        else:
            words.append(text[i:j + len(closer)])
        pos = j + len(closer)


# GLM-4.5 and on: the name, then each argument's key and value (a string as
# it is, any other value as JSON), with a line between each or none.
GLM_PAIR = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)


def _glm_calls(body: str, tools: list) -> list[dict] | None:
    k = body.find("<arg_key>")
    name = (body if k < 0 else body[:k]).strip()
    if not TOOL_NAME.fullmatch(name):
        # Qwen's JSON inside <tool_call>, which some GLM models also write.
        call = read_call(body, tools)
        return [call] if call else None
    params = {}
    for m in GLM_PAIR.finditer(body[k:] if k >= 0 else ""):
        key = m.group(1).strip()
        params[key] = typed(m.group(2), _schema_of(tools, name, key))
    return [_call(name, params)]


def read_glm(text: str, tools: list) -> tuple[str, list[dict], bool]:
    return _blocks(text, CALL_OPEN, CALL_CLOSE, lambda b: _glm_calls(b, tools))


PYTHON_TAG = "<|python_tag|>"


def read_llama3(text: str, tools: list) -> tuple[str, list[dict], bool]:
    """Llama 3's form: the whole answer is a call as JSON, {"name": ...,
    "parameters": {...}} (several joined by ";" are read too). Read only when
    every part is a call to a tool the chat offered: an answer of JSON that
    calls nothing stays words."""
    s = text.strip()
    if s.startswith(PYTHON_TAG):
        s = s[len(PYTHON_TAG):].lstrip()
    if not s.startswith("{"):
        return text.strip(), [], False
    dec = json.JSONDecoder()
    calls, pos = [], 0
    while pos < len(s):
        try:
            obj, end = dec.raw_decode(s, pos)
        except ValueError:
            # A call cut off where the answer stopped, or words.
            cut = s[pos:].lstrip().startswith("{") and '"name"' in s[pos:pos + 200]
            return ("", calls, True) if cut else (text.strip(), [], False)
        args = _args_of(obj.get("parameters", obj.get("arguments", {}))) if isinstance(obj, dict) else None
        if not isinstance(obj, dict) or not _known(obj.get("name"), tools) or not isinstance(args, dict):
            return text.strip(), [], False
        calls.append(_call(obj["name"], args))
        pos = end
        while pos < len(s) and s[pos] in " \t\r\n;":
            pos += 1
    return "", calls, False


# Mistral: [TOOL_CALLS] and a JSON list of calls (7B v0.3), or each call as
# [TOOL_CALLS]name[ARGS]{...} (Ministral 3, Mistral Small 4, Large 4; an id
# after [CALL_ID] in some). All three marks are special tokens.
TOOL_CALLS, ARGS, CALL_ID = "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"
MISTRAL_THINK = ("[THINK]", "[/THINK]")


def read_mistral(text: str, tools: list) -> tuple[str, list[dict], bool]:
    i = text.find(TOOL_CALLS)
    if i < 0:
        return text.strip(), [], False
    words, calls = [text[:i]], []
    dec = json.JSONDecoder()
    parts = text[i + len(TOOL_CALLS):].split(TOOL_CALLS)
    for n, part in enumerate(parts):
        last = n == len(parts) - 1
        p = part.lstrip()
        if p.startswith("["):
            try:
                listed, end = dec.raw_decode(p)
            except ValueError:
                if last:
                    return "".join(words).strip(), calls, True
                words.append(TOOL_CALLS + part)
                continue
            if not isinstance(listed, list) or not listed or not all(
                    isinstance(c, dict) and isinstance(c.get("name"), str) and TOOL_NAME.fullmatch(c["name"]) for c in listed):
                words.append(TOOL_CALLS + part)
                continue
            calls += [_call(c["name"], _args_of(c.get("arguments", c.get("parameters", {})))) for c in listed]
            words.append(p[end:])
            continue
        a = p.find(ARGS)
        if a < 0:
            if last:
                return "".join(words).strip(), calls, True
            words.append(TOOL_CALLS + part)
            continue
        name = p[:a].split(CALL_ID)[0].strip()
        rest = p[a + len(ARGS):]
        start = len(rest) - len(rest.lstrip())
        try:
            args, end = dec.raw_decode(rest, start)
        except ValueError:
            if last:
                return "".join(words).strip(), calls, True
            words.append(TOOL_CALLS + part)
            continue
        if not TOOL_NAME.fullmatch(name) or not isinstance(args, dict):
            words.append(TOOL_CALLS + part)
            continue
        calls.append(_call(name, args))
        words.append(rest[end:])
    return "".join(words).strip(), calls, False


# Gemma 4: <|tool_call>call:name{key:value,...}<tool_call|>, a string between
# <|"|> marks, other values as written (numbers, true, false, null, {...},
# [...]), keys bare. Its thinking: <|channel>thought ... <channel|>. All its
# marks are special tokens.
GEMMA_CALL_OPEN, GEMMA_CALL_CLOSE, GEMMA_QUOTE = "<|tool_call>", "<tool_call|>", '<|"|>'
GEMMA_THINK = ("<|channel>thought", "<channel|>")
_GEMMA_WORD = re.compile(r"[^,}\]\s]+")


def _gemma_value(s: str, i: int):
    """The value Gemma 4 writes at s[i]: (it, where it ends). ValueError
    when it is not one."""
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    if s.startswith(GEMMA_QUOTE, i):
        j = s.find(GEMMA_QUOTE, i + len(GEMMA_QUOTE))
        if j < 0:
            raise ValueError("a string never closed")
        return s[i + len(GEMMA_QUOTE):j], j + len(GEMMA_QUOTE)
    if i < n and s[i] in "{[":
        whole, closer = s[i] == "{", "}" if s[i] == "{" else "]"
        out = {} if whole else []
        i += 1
        while True:
            while i < n and s[i].isspace():
                i += 1
            if i < n and s[i] == closer:
                return out, i + 1
            if whole:
                if s.startswith(GEMMA_QUOTE, i):
                    key, i = _gemma_value(s, i)
                else:
                    j = s.find(":", i)
                    if j < 0:
                        raise ValueError("a key with no value")
                    key, i = s[i:j].strip(), j
                while i < n and s[i].isspace():
                    i += 1
                if i >= n or s[i] != ":":
                    raise ValueError("a key with no value")
                out[key], i = _gemma_value(s, i + 1)
            else:
                value, i = _gemma_value(s, i)
                out.append(value)
            while i < n and s[i].isspace():
                i += 1
            if i < n and s[i] == ",":
                i += 1
            elif i >= n or s[i] != closer:
                raise ValueError("an object or a list never closed")
    m = _GEMMA_WORD.match(s, i)
    if not m:
        raise ValueError("no value")
    try:
        return json.loads(m.group(0)), m.end()
    except ValueError:
        return m.group(0), m.end()


def _gemma_calls(body: str, tools: list) -> list[dict] | None:
    b = body.strip()
    if not b.startswith("call:"):
        return None
    k = b.find("{")
    name = (b[5:] if k < 0 else b[5:k]).strip()
    if not TOOL_NAME.fullmatch(name):
        return None
    if k < 0:
        return [_call(name, {})]
    try:
        args, end = _gemma_value(b, k)
    except (ValueError, RecursionError):
        return None
    if not isinstance(args, dict) or b[end:].strip():
        return None
    return [_call(name, args)]


def read_gemma4(text: str, tools: list) -> tuple[str, list[dict], bool]:
    return _blocks(text, GEMMA_CALL_OPEN, GEMMA_CALL_CLOSE, lambda b: _gemma_calls(b, tools))


# MiniMax M2: <minimax:tool_call>, then each call as <invoke name="...">
# with <parameter name="...">value</parameter> (a string as it is, any other
# value as JSON).
MINIMAX_OPEN, MINIMAX_CLOSE = "<minimax:tool_call>", "</minimax:tool_call>"
_INVOKE = re.compile(r'<invoke name="([^"]+)">(.*?)</invoke>', re.S)
_NAMED_PARAMETER = re.compile(r'<parameter name="([^"]+)">(.*?)</parameter>', re.S)


def _minimax_calls(body: str, tools: list) -> list[dict] | None:
    calls = []
    for m in _INVOKE.finditer(body):
        name = m.group(1).strip()
        if not TOOL_NAME.fullmatch(name):
            return None
        params = {p.group(1): typed(p.group(2), _schema_of(tools, name, p.group(1))) for p in _NAMED_PARAMETER.finditer(m.group(2))}
        calls.append(_call(name, params))
    return calls or None


def read_minimax(text: str, tools: list) -> tuple[str, list[dict], bool]:
    return _blocks(text, MINIMAX_OPEN, MINIMAX_CLOSE, lambda b: _minimax_calls(b, tools))


# MiniCPM5: <function name="...">, each argument <param name="...">value
# </param> (a string with <, & or a line in <![CDATA[...]]>; other values as
# Python writes them), </function>. Its "<function", "</function>", "<param"
# and "</param>" are special tokens; the space after a mark is read whether
# or not the tokenizer gives it back.
MINICPM_OPEN = "<function"
_MINICPM_NAME = re.compile(r'\s*name="([^"]+)">')
_PARAM = re.compile(r'<param\s*name="([^"]+)">(.*?)</param>', re.S)
_CDATA = ("<![CDATA[", "]]>")


def _minicpm_value(raw: str, schema: dict | None):
    if raw.startswith(_CDATA[0]) and raw.endswith(_CDATA[1]):
        return raw[len(_CDATA[0]):-len(_CDATA[1])]
    v = typed(raw, schema)
    if isinstance(v, str) and (schema or {}).get("type") != "string" and len(v) <= 20_000:
        try:
            # Python's own way of writing a value ({'a': 1}, True): read as
            # a literal, never run.
            lit = ast.literal_eval(v.strip())
        except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
            return v
        if lit is None or isinstance(lit, (dict, list, bool, int, float)):
            return lit
    return v


def _minicpm_calls(body: str, tools: list) -> list[dict] | None:
    m = _MINICPM_NAME.match(body)
    if not m or not TOOL_NAME.fullmatch(m.group(1).strip()):
        return None
    name = m.group(1).strip()
    params = {p.group(1): _minicpm_value(p.group(2), _schema_of(tools, name, p.group(1))) for p in _PARAM.finditer(body[m.end():])}
    return [_call(name, params)]


def read_minicpm(text: str, tools: list) -> tuple[str, list[dict], bool]:
    return _blocks(text, MINICPM_OPEN, FUNCTION_CLOSE, lambda b: _minicpm_calls(b, tools))


# Python's call syntax: [name(key=value, ...), ...], inside
# <|tool_call_start|> and <|tool_call_end|> (LFM2.5) or as the whole answer
# (Llama 4, whose template writes every value as a string).
PY_OPEN, PY_CLOSE = "<|tool_call_start|>", "<|tool_call_end|>"
_PY_NAMES = {"true": True, "True": True, "false": False, "False": False, "null": None, "None": None}


def _py_value(node):
    """A value written in Python's or JSON's syntax, read from its parsed
    form (never run)."""
    if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (str, int, float, bool))):
        return node.value
    if isinstance(node, ast.Name) and node.id in _PY_NAMES:
        return _PY_NAMES[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant) \
            and isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_py_value(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            key = _py_value(k) if k is not None else None
            if not isinstance(key, str):
                raise ValueError("a key that is not text")
            out[key] = _py_value(v)
        return out
    raise ValueError("not a value")


def _py_calls(source: str, tools: list) -> list[dict] | None:
    if len(source) > 200_000:
        return None
    try:
        node = ast.parse(source.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    if not isinstance(node, ast.List) or not node.elts:
        return None
    calls = []
    for c in node.elts:
        if not isinstance(c, ast.Call) or not isinstance(c.func, ast.Name) or c.args:
            return None
        name, params = c.func.id, {}
        for kw in c.keywords:
            if kw.arg is None:
                return None
            try:
                v = _py_value(kw.value)
            except (ValueError, RecursionError):
                return None
            params[kw.arg] = typed(v, _schema_of(tools, name, kw.arg)) if isinstance(v, str) else v
        calls.append(_call(name, params))
    return calls


def read_pythonic(text: str, tools: list) -> tuple[str, list[dict], bool]:
    if PY_OPEN in text:
        return _blocks(text, PY_OPEN, PY_CLOSE, lambda b: _py_calls(b, tools))
    s = text.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return text.strip(), [], False
    calls = _py_calls(s, tools)
    # The whole answer as a list of calls, each to a tool the chat offered:
    # a list in Python's syntax that calls nothing stays words.
    if not calls or not all(_known(c["function"]["name"], tools) for c in calls):
        return text.strip(), [], False
    return "", calls, False


# gpt-oss (OpenAI's harmony format): the answer is messages, each a header
# and <|message|> its text, ended by <|end|> and the next begun by
# <|start|>: the analysis channel is its thinking, the final channel (or
# commentary to no one) its words, a message to=functions.<name> a call with
# its arguments as JSON. Every mark is a special token; the call's own end
# (<|call|>) and the answer's (<|return|>) stop the model.
H_START, H_END, H_MESSAGE, H_CHANNEL, H_CONSTRAIN = "<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|constrain|>"
_H_TO = re.compile(r"to=([^\s<]+)")
_H_CHANNEL = re.compile(re.escape(H_CHANNEL) + r"\s*(\w+)")


def _harmony_answer(text: str, tools: list, opened: bool) -> dict:
    thinking, words, calls, unfinished = [], [], [], False
    for part in text.split(H_START):
        if not part.strip():
            continue
        head, said, body = part.partition(H_MESSAGE)
        if not said:
            unfinished = True  # a header cut off before its message
            continue
        body = body.split(H_END, 1)[0]
        to = _H_TO.search(head)
        channel = _H_CHANNEL.search(head)
        if to and to.group(1).startswith("functions.") and tools:
            name = to.group(1)[len("functions."):]
            try:
                args = json.loads(body) if body.strip() else {}
            except ValueError:
                unfinished = True  # its arguments cut off where the answer stopped
                continue
            if TOOL_NAME.fullmatch(name) and isinstance(args, dict):
                calls.append(_call(name, args))
            else:
                words.append(body.strip())
        elif channel and channel.group(1) == "analysis":
            thinking.append(body.strip())
        else:
            words.append(body.strip())
    reasoning = "\n\n".join(t for t in thinking if t) or None
    return {"content": "\n\n".join(w for w in words if w), "tool_calls": calls, "reasoning": reasoning, "unfinished": unfinished,
            "cut_in_thinking": bool(thinking) and not any(words) and not calls}


class Form:
    """One way models write their calls: its reader, the marks to keep when
    the model's tokens are turned into text (special tokens, which that
    otherwise drops), its thinking's opening and close (None: the form reads
    its own), and where its calls begin (a call ends a thinking left open)."""

    def __init__(self, name: str, read, markers: tuple = (), think: tuple | None = (THINK_OPEN, THINK_CLOSE), opens: tuple = (), answer=None):
        self.name, self.read, self.markers, self.think, self.opens, self.answer = name, read, markers, think, opens, answer


_THINK_MARKS = (THINK_OPEN, THINK_CLOSE)
# In the order a model's call is tried: Qwen's first (the forms read before
# every other), the forms with their own marks, the bare ones last.
FORMS = {f.name: f for f in (
    Form("qwen", read_calls, (CALL_OPEN, CALL_CLOSE) + _THINK_MARKS, opens=(CALL_OPEN, FUNCTION_OPEN)),
    Form("glm", read_glm, (CALL_OPEN, CALL_CLOSE, "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>") + _THINK_MARKS, opens=(CALL_OPEN,)),
    Form("mistral", read_mistral, (TOOL_CALLS, ARGS, CALL_ID) + MISTRAL_THINK, think=MISTRAL_THINK, opens=(TOOL_CALLS,)),
    Form("gemma4", read_gemma4, (GEMMA_CALL_OPEN, GEMMA_CALL_CLOSE, GEMMA_QUOTE, "<|channel>", "<channel|>"), think=GEMMA_THINK, opens=(GEMMA_CALL_OPEN,)),
    Form("harmony", None, (H_START, H_END, H_MESSAGE, H_CHANNEL, H_CONSTRAIN), think=None, answer=_harmony_answer),
    Form("minimax", read_minimax, (MINIMAX_OPEN, MINIMAX_CLOSE) + _THINK_MARKS, opens=(MINIMAX_OPEN,)),
    Form("minicpm", read_minicpm, ("<function", FUNCTION_CLOSE, "<param", "</param>") + _THINK_MARKS, opens=(MINICPM_OPEN,)),
    Form("pythonic", read_pythonic, (PY_OPEN, PY_CLOSE) + _THINK_MARKS, opens=(PY_OPEN,)),
    Form("llama3", read_llama3, _THINK_MARKS),
)}


def read_answer(text: str, tools: list, opened: bool = False, form: str = "qwen") -> dict:
    """The model's written answer as an assistant message's parts, read in
    the form its chat template writes (reader_for finds it; Qwen's by
    default)."""
    f = FORMS.get(form) or FORMS["qwen"]
    if f.answer is not None:
        return f.answer(text, tools, opened)
    thinking, rest = split_thinking(text, opened, f.think, f.opens)
    content, calls, unfinished = f.read(rest, tools) if tools else (rest.strip(), [], False)
    return {"content": content, "tool_calls": calls, "reasoning": thinking, "unfinished": unfinished,
            "cut_in_thinking": opened and f.think[1] not in text and _first_call(text, f.opens) < 0}


# ── which form a model writes ───────────────────────────────────────────────

# The call a model's chat template is asked to write when the model is
# loaded: a text with a comma in it, a number with a fraction, a false.
PROBE_ARGS = {"market": "BTC", "note": "wait for the close, then size half", "margin_usd": 20.5, "reduce_only": False}
PROBE_TOOLS = [{"type": "function", "function": {"name": "open_position", "description": "Open a position.", "parameters": {
    "type": "object", "properties": {"market": {"type": "string"}, "note": {"type": "string"}, "margin_usd": {"type": "number"},
                                     "reduce_only": {"type": "boolean"}}}}}]
PROBE = [{"role": "user", "content": "BTC moved 2% in the hour. Decide with your tools."},
         {"role": "assistant", "content": None, "tool_calls": [{"id": "call_probe", "type": "function",
                                                                "function": {"name": "open_position", "arguments": json.dumps(PROBE_ARGS)}}]}]


def template_render(tokenizer):
    """The chat as the serving process writes it with a tokenizer's own chat
    template (rows' render): its messages as templates read them, thinking
    off unless asked."""
    def render(messages, tools, add_generation_prompt: bool, thinking: bool = False) -> str:
        return tokenizer.apply_chat_template(template_messages(messages), tools=tools, add_generation_prompt=add_generation_prompt,
                                             tokenize=False, enable_thinking=thinking)
    return render


def special_ids(tokenizer) -> set[int]:
    """The tokens skip_special_tokens drops: the tokenizer's named special
    tokens and every added token marked special."""
    ids = {int(i) for i in (getattr(tokenizer, "all_special_ids", None) or []) if isinstance(i, int)}
    for i, t in (getattr(tokenizer, "added_tokens_decoder", None) or {}).items():
        if getattr(t, "special", False):
            ids.add(int(i))
    return ids


def marker_ids(tokenizer, markers) -> set[int]:
    """The tokens that are exactly these marks in this tokenizer."""
    out = set()
    for mark in markers:
        try:
            i = tokenizer.convert_tokens_to_ids(mark)
            back = tokenizer.convert_ids_to_tokens(i) if isinstance(i, int) and i >= 0 else None
        except Exception:  # noqa: BLE001 - a mark this tokenizer does not hold
            continue
        if back == mark and i != getattr(tokenizer, "unk_token_id", None):
            out.add(i)
    return out


def decode_kept(tokenizer, ids: list[int], keep: set[int], special: set[int]) -> str:
    """A model's tokens as text with special tokens dropped, as
    skip_special_tokens drops them, but those in `keep` (a form's marks)."""
    if not keep:
        return tokenizer.decode(ids, skip_special_tokens=True)
    return tokenizer.decode([t for t in ids if t in keep or t not in special], skip_special_tokens=False)


def answer_ids(tokenizer, prompt: str, completion: str, eos) -> list[int]:
    """The tokens a model trained here writes for `completion` read after
    `prompt` (trainer/run.py served_example: the answer ended with the
    tokenizer's end), up to where the serving process stops it (`eos`)."""
    end = getattr(tokenizer, "eos_token", None)
    answer = completion if not end or completion.endswith(end) else completion + end
    p = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    ids = list(tokenizer(prompt + answer, add_special_tokens=False)["input_ids"])
    new = ids[len(p):] if ids[:len(p)] == p else list(tokenizer(answer, add_special_tokens=False)["input_ids"])
    stops = set(eos or ())
    for i, t in enumerate(new):
        if t in stops:
            return new[:i]
    return new


class Reader:
    """How one served model's answers are read: its form (None when its
    chat template writes no call a form reads: Qwen's forms are tried, as
    before), the special tokens kept when its tokens are turned into text,
    and the words the serving process says about its calls."""

    def __init__(self, tokenizer, form: str | None, keep: set[int], special: set[int], words: str):
        self.tokenizer, self.form, self.keep, self.special, self.words = tokenizer, form, keep, special, words
        self._form = FORMS[form or "qwen"]

    def text(self, ids: list[int]) -> str:
        return decode_kept(self.tokenizer, ids, self.keep, self.special)

    def opened(self, prompt: str) -> bool:
        """The chat template began the answer inside the model's thinking."""
        think = self._form.think
        return bool(think) and prompt.rstrip().endswith(think[0])

    def read(self, text: str, tools: list, opened: bool) -> dict:
        return read_answer(text, tools, opened, self._form.name)


def _is_probe(read: dict) -> bool:
    calls = read["tool_calls"]
    if len(calls) != 1 or calls[0]["function"]["name"] != "open_position" or read["content"] or read["unfinished"]:
        return False
    try:
        return json.loads(calls[0]["function"]["arguments"]) == PROBE_ARGS
    except ValueError:
        return False


def reader_for(tokenizer, render, eos) -> Reader:
    """The reader of one model's answers, found from its own chat template
    (`render`, template_render's): the template writes a call as a model
    trained here learns to write it (rows.answer_of), its tokens up to where
    the serving process stops the model (`eos`) are turned back into text
    with each form's marks kept, and the first form whose reader reads that
    text back as the same call, and nothing else, is this model's. A
    template that writes no call, or one no form reads, keeps Qwen's forms,
    as before, and says so. Never raises."""
    special = special_ids(tokenizer)
    try:
        example = R.answer_of(PROBE[:1], PROBE[1:], PROBE_TOOLS, render)
        ids = answer_ids(tokenizer, example["prompt"], example["completion"], eos)
    except Exception as err:  # noqa: BLE001 - the template's own refusal, said
        return Reader(tokenizer, None, set(), special, f"its chat template does not write a call as the door gives it one ({str(err)[:160]}), so its calls are read in Qwen's forms")
    if "open_position" not in example["completion"]:
        return Reader(tokenizer, None, set(), special, "its chat template writes no tool calls, so its calls are read in Qwen's forms")
    for form in FORMS.values():
        keep = marker_ids(tokenizer, form.markers) & special
        try:
            think = form.think
            opened = bool(think) and example["prompt"].rstrip().endswith(think[0])
            read = read_answer(decode_kept(tokenizer, ids, keep, special), PROBE_TOOLS, opened, form.name)
        except Exception:  # noqa: BLE001 - not this form
            continue
        if _is_probe(read):
            return Reader(tokenizer, form.name, keep, special, f"its calls are read back in the form its chat template writes ({form.name})")
    return Reader(tokenizer, None, set(), special, "its chat template writes calls in a form the door does not read, so they come back as words")
