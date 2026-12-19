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
  deepseek  DeepSeek V3.1, V3.2 Exp: <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>open_position
              <｜tool▁sep｜>{"market": "BTC"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>
            DeepSeek V3 0324, R1 and R1 0528: between the same marks,
              function<｜tool▁sep｜>open_position, a line, then the arguments inside
              ```json and ```
  dsml      DeepSeek V3.2, V4 Flash, V4 Pro, V4.1 Flash:
              <｜DSML｜function_calls>
              <｜DSML｜invoke name="open_position">
              <｜DSML｜parameter name="market" string="true">BTC</｜DSML｜parameter>
              <｜DSML｜parameter name="margin_usd" string="false">20</｜DSML｜parameter>
              </｜DSML｜invoke>
              </｜DSML｜function_calls>
            (V4 names the group tool_calls; V4.1 names it calls and writes a
            space after ｜DSML｜)

Which form a served model writes is found from its own chat template when it
is loaded (reader_for): the template writes a call, the answer is tokenized
and turned back into text as an answer is, and the form whose reader reads
that text back as the same call is the model's. Several forms mark a call
with special tokens (Mistral's [TOOL_CALLS], Gemma 4's <|tool_call>,
gpt-oss's channels), which turning tokens into text drops unless they are
kept: the form names the ones it keeps.

How a template takes a call's arguments is found from it the same way
(call_shape): most read them as an object; DeepSeek's before V3.2 (V3, V3.1,
V3.2 Exp, R1 and its kin) join them as text, and an object stops them, so
they get the object's JSON text. DeepSeek V3's and
R1's distills' templates write a turn's calls only when the turn's content
is there and null, and transformers hands a template no field whose value is
null (it drops it before the template reads the chat: 5.25 and 5.26, read
2026-12-18), so they write no call: a model on one of them is trained and
served without tool calls, and both logs say so.

A value written as text (the XML forms, GLM's, Llama 4's) is read back by
the type the tool's own parameters name (a number, a whole number, true or
false, an object or a list), else as JSON when it reads as JSON, else as
text. A model that thinks writes its thinking before its answer
(<think>...</think>; Gemma 4's thought channel, Mistral's [THINK], gpt-oss's
analysis channel): that part is its thinking, never its answer. Where the
prompt itself ended with the thinking's close (thinking off on Qwen3's and
DeepSeek V3.1's templates) the answer begins outside any thinking, and a
close in its words is words. A close inside a call the form's own reader
reads is text of that call's arguments; an answer that begins with a call
holds no thinking (split_thinking). Words a model writes before a thinking
it opened itself are its words. A call cut off by the answer's length is no
call.

A call is read to its own close, the one that balances its opening, and
each of its values to its own (_Pairs): a value that shows a whole call (a
file about tool calls) holds an opening and a close of its own, and a call
cut at the first close after its opening was the model's own cut short, the
shown one then read as a call the model made. A call written as JSON runs
to where its JSON ends. An answer is read in the way its own first call is
written where the other ways' openings stand only inside its values
(_qwen_read). Where nothing says a thinking is open and words stand before
the first call of an answer that holds a close, those words may be a
thinking that began a call and broke it off: such an answer is cut and
read as every image before read it (_AS_BEFORE).

Python's standard library only: the door checks requests with it, and the
serving process reads answers with it.
"""

from __future__ import annotations

import ast
import bisect
import contextvars
import hashlib
import json
import keyword
import re
import secrets
import warnings
from pathlib import Path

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
                kept.append({"id": id_text(c.get("id")), "type": "function", "function": {"name": f["name"], "arguments": f.get("arguments", "{}")}})
            item["tool_calls"] = kept
        if m["role"] == "assistant" and isinstance(m.get("reasoning_content"), str):
            item["reasoning_content"] = m["reasoning_content"]
        if m["role"] == "tool":
            item["content"] = item["content"] or ""
            if id_text(m.get("tool_call_id")):
                item["tool_call_id"] = id_text(m["tool_call_id"])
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


def id_text(value) -> str | None:
    """A call's id or a tool answer's as text: a text as it is, a whole
    number as its digits (a row's ids may be numbers); None for anything
    else. Training and serving read ids the same way."""
    if isinstance(value, str) and value:
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def call_id9(value: str) -> str:
    """A tool call's id as a chat template reads it: nine letters and digits,
    an id of that shape as it is, any other the first nine of its hash."""
    if len(value) == 9 and value.isascii() and value.isalnum():
        return value
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:9]


def _args_text(args: dict) -> str:
    """A call's arguments as the JSON text a chat template joins into its
    chat (a template's own tojson writes an object the same way)."""
    try:
        return json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        return json.dumps({"arguments": str(args)}, ensure_ascii=False)


def template_messages(messages: list[dict], text_args: bool = False, one_text: bool = False) -> list[dict]:
    """The messages as the models' chat templates read them: an assistant's
    call arguments as an object (Qwen3.6 and Qwen3.8 walk them as one), each
    call's id and each tool answer's as nine letters and digits, the same id
    always the same nine (call_id9: Mistral's templates refuse any other
    length, and the door's own ids and OpenAI's are longer; GLM-5's puts
    tools' answers in their calls' order by them), no content as empty
    text. A call that names no id gets one by its place in the chat, and
    the tool answers after it that name none take, in order, the ids of the
    calls no later answer names: Mistral's templates refuse a call without
    one, and Gemma 4's names a tool's answer by its call's id. An id that is
    a whole number is read as its digits (id_text).

    `text_args`: a call's arguments as that object's JSON text, for a
    template that joins them as text (DeepSeek's: an object stops them);
    found from the template itself (call_shape). No message goes with a
    field whose value is null: transformers drops such a field before the
    template reads the chat.

    `one_text`: a turn of calls that holds both a thinking and words goes
    with one text, its thinking and then its words, as its thinking; for a
    template that takes one text beside a turn's calls and refuses two
    (gpt-oss's: it writes either as the turn's analysis, and stopped a chat
    whose earlier turn held both, which is how the door itself gives such
    an answer back); found from the template itself (one_text_beside_calls)."""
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
                    except (ValueError, RecursionError):
                        args = {"arguments": args}
                if args is None:
                    # A call that names no arguments has none (a training
                    # row may leave them out; a served chat's are "{}").
                    args = {}
                if not isinstance(args, dict):
                    args = {"value": args}
                call = {"type": "function", "function": {"name": f.get("name", ""), "arguments": _args_text(args) if text_args else args}}
                cid = id_text(c.get("id"))
                call["id"] = call_id9(cid) if cid else f"c{n % 10000:04d}{k % 10000:04d}"
                calls.append(call)
            item["tool_calls"] = calls
            # The ids the tool answers after this message name are theirs;
            # the rest go, in order, to the answers that name none.
            named = set()
            for later in messages[n + 1:]:
                if later.get("role") != "tool":
                    break
                tid = id_text(later.get("tool_call_id"))
                if tid:
                    named.add(call_id9(tid))
            given = [c["id"] for c in calls if c["id"] not in named]
        if isinstance(m.get("reasoning_content"), str):
            item["reasoning_content"] = m["reasoning_content"]
            if one_text and item.get("tool_calls") and item["content"].strip() and item["reasoning_content"].strip():
                item["reasoning_content"], item["content"] = item["reasoning_content"].rstrip() + "\n\n" + item["content"].strip(), ""
        tid = id_text(m.get("tool_call_id"))
        if tid:
            item["tool_call_id"] = call_id9(tid)
        elif m["role"] == "tool" and given:
            item["tool_call_id"] = given.pop(0)
        out.append(item)
    return out


# ── the answer ──────────────────────────────────────────────────────────────

# A model's JSON as it writes it: a line break or a tab inside a text is
# taken (strict=False), as models write them; nesting deeper than Python
# reads is no JSON.
_JSON = json.JSONDecoder(strict=False)


def _json(text: str):
    """(the JSON value the whole text is, True), or (None, False)."""
    try:
        return _JSON.decode(text), True
    except (ValueError, RecursionError):
        return None, False


def _json_at(s: str, pos: int):
    """(the JSON value that begins at s[pos], spaces before it skipped,
    where it ends), or None."""
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    try:
        return _JSON.raw_decode(s, pos)
    except (ValueError, RecursionError):
        return None


def _first_call(text: str, opens: tuple = (CALL_OPEN, FUNCTION_OPEN)) -> int:
    """Where the first call begins in a text, or -1."""
    at = [i for i in (text.find(o) for o in opens) if i >= 0]
    return min(at) if at else -1


# A stretch a form's reader takes for a call that is none, but whose closes
# of a thinking are its own text (Mistral's mark and what does not read as a
# call after it: a call the answer's length cut off, or one left broken).
HELD = "held"


def _stretches(form, text: str, tools: list):
    """Each stretch of `text` this form's reader takes for a call, left to
    right and one at a time, as (where it opens, where it ends, what it
    is), cut the way the reader itself cuts them (_block_cuts, _qwen_read:
    an opening, then its own close or the first after it). What it is:
    True, a call; HELD; None, ask the reader (_calls_read); and for the
    last, an opening never closed: it ends at -1 and is False."""
    if form.stretches is not None or form.cuts is not None:
        yield from (form.stretches or form.cuts)(text, tools)
        return
    if form.blocks is None:
        return
    opener, closer, parse = form.blocks[:3]
    for i, end, _ in _block_cuts(text, opener, closer, lambda body: parse(body, tools), form.blocks[3] if len(form.blocks) > 3 else None,
                                 form.blocks[4] if len(form.blocks) > 4 else None):
        yield (i, -1, False) if end < 0 else (i, end, None)


def _begins_with(form, text: str, at: int) -> bool:
    """The answer begins with the stretch at `at`: nothing stands before it
    but space and the marks this form writes before its first call
    (DeepSeek's opening of a group of calls)."""
    head = text[:at]
    for mark in form.lead:
        head = head.replace(mark, "")
    return not head.strip()


def _in_a_value(form, text: str, start: int, at: int) -> bool:
    """`at` stands inside an argument's value of the call that opens at
    `start`: the last opening of a value before it has no close of its own
    yet (by the form's marks for a value, `values`; never for a form whose
    values are JSON, which escapes what it holds)."""
    for opening, closing in form.values:
        opened = text.rfind(opening, start, at)
        if opened >= 0 and opened > text.rfind(closing, start, at):
            return True
    return False


def _json_spans(text: str, start: int, at: int) -> bool:
    """A JSON value that begins in text[start:at], at its first brace,
    ends after `at`: `at` stands inside it. The value's end is found
    first and that value alone is given to the JSON reader: given the
    whole text, its error for a brace that is no JSON counts the lines of
    all the text before it, at every stretch (the second model's review:
    16,384 calls in Gemma 4's way took 5 s)."""
    brace = text.find("{", start, at)
    if brace < 0:
        return False
    end = _bracket_end(text, brace)
    return end > at and _json(text[brace:end])[1]


class _Values:
    """Where a form's values open and close in one text (Form.values),
    found once: whether a place is followed by a value's close that no
    opening of a value after that place answers, with the call's next mark
    after it."""

    def __init__(self, form, text: str):
        events = []
        for opening, closing in form.values:
            for mark, step in ((opening, -1), (closing, 1)):
                i = text.find(mark)
                while i >= 0:
                    events.append((i, step, i + len(mark)))
                    i = text.find(mark, i + len(mark))
        events.sort()
        self.text, self.at, self.ends = text, [i for i, _, _ in events], [e for _, _, e in events]
        # The closes less the openings up to each mark, a 0 before the
        # first; and for each, the next place where that count is higher:
        # a close nobody after it opened.
        self.run, total = [0], 0
        for _, step, _ in events:
            total += step
            self.run.append(total)
        self.higher, waiting = [-1] * len(self.run), []
        for j, v in enumerate(self.run):
            while waiting and self.run[waiting[-1]] < v:
                self.higher[waiting.pop()] = j
            waiting.append(j)

    def closed_later(self, at: int) -> bool:
        """The value open at `at` is closed after it by a close of its
        own, and the call goes on from there: a mark follows that close
        (the call's next argument or its end). A close the words only
        name is followed by words."""
        j = self.higher[bisect.bisect_left(self.at, at)]
        if j < 0:
            return False
        i, text = self.ends[j - 1], self.text
        while i < len(text) and text[i].isspace():
            i += 1
        return text.startswith("<", i)


def _calls_read(form, text: str, tools: list) -> list:
    """The calls the form's own reader reads in this text; none when it
    reads none, or fails on it."""
    try:
        return form.read(text, tools, True)[1]
    except Exception:  # noqa: BLE001 - not a call it reads
        return []


def _calls_read_as_before(form, text: str, tools: list) -> list:
    """_calls_read as every image before read the text (_AS_BEFORE): whether what follows a thinking's close
    reads as a call by itself is said as before, and a call shown there that only the new readings read is not one."""
    token = _AS_BEFORE.set(True)
    try:
        return _calls_read(form, text, tools)
    finally:
        _AS_BEFORE.reset(token)


def _close_outside_calls(text: str, at: int, close: str, opens: tuple, closes: tuple) -> int:
    """Where no thinking is open: where the first close of a thinking at
    or after `at` stands that is not inside a call, or -1. A close is
    inside a call when it stands after a call's opening with none of the
    form's closes between them and one after it (the call goes on past it:
    the close is text of the call). The rule of every image before this
    one, kept as it was. One pass, left to right."""
    if not closes:
        return at if max((text.rfind(o, 0, at) for o in opens), default=-1) < 0 else -1
    later: dict[str, int] = {}
    low = 0
    while at >= 0:
        last = max((text.rfind(o, low, at) for o in opens), default=-1)
        if last < 0 or any(text.find(c, last, at) >= 0 for c in closes):
            return at  # no call is open where it stands
        end = -1
        for c in closes:
            k = later.get(c, -2)
            if k != -1 and k < at:
                k = later[c] = text.find(c, at)
            if k >= 0 and (end < 0 or k + len(c) < end):
                end = k + len(c)
        if end < 0:
            return at  # the call never closes: the close ends a thinking, as it always did
        low = end
        at = text.find(close, end)
    return -1


def _thinking_close(text: str, at: int, close: str, form, tools: list, begun: bool) -> int:
    """Where the close that ends the thinking stands, at or after `at` (the
    first close in the text), or -1 when none does.

    `begun`: a thinking is known to be open (the prompt opened it, or the
    model did before any call).

    Where none is open, nothing says one ever was, and a close inside a
    call is that call's text, as in every image before this one
    (_close_outside_calls): a file's words, a prompt about these marks, and
    whatever such a text shows after it, a call it quotes too. One thing
    is new there: an answer that begins with a call holds no thinking, so
    a close in the words after that call is words, and the call is no
    longer lost into a thinking.

    Where one is open, its close ends it, but for a close that is the text
    of a call the model went straight on to:
    - inside an argument's value, in a form whose values hold their text
      as it is (_in_a_value): the close is that value's text where the
      value is closed later by a close of its own (_Values.closed_later),
      and the call is read whole, whatever the value shows after the
      close, a call too. A value that is never closed was begun in the
      thinking and broken off: the close ends the thinking, and the call
      after it is the model's.
    - inside a JSON value that begins in the stretch before it and ends
      after it (_json_spans): JSON escapes what it holds, so the call was
      written whole around the close, which is its text, whatever that
      text shows after it.
    - anywhere else in a stretch the form's reader takes for a call: the
      close is the call's text only where the reader reads the stretch as
      a call whose arguments hold it and what follows the close does not
      read as a call by itself. A stretch that reads as no call, or as a
      call whose arguments hold no close (an opening the thinking only
      names, then a closing mark in the words after it), ends the
      thinking and no call is made of it; so does a close that stands
      before the whole call (a reader that takes a call with other text
      before it in its stretch, as MiniMax M2's does).
    A stretch that is HELD (Mistral's mark and what does not read as a
    call after it) keeps its closes only where no thinking is open.

    What this cannot tell: a value that is never closed because the
    answer's length cut it, with a call shown inside it, reads as a call
    begun in the thinking. One pass, left to right: each stretch is cut
    once and read at most once."""
    stretches = _stretches(form, text, tools)
    cur = next(stretches, None)
    if not begun:
        if cur is not None and cur[1] >= 0 and _begins_with(form, text, cur[0]) \
                and (cur[2] is True or (cur[2] is None and _calls_read(form, text[cur[0]:cur[1]], tools))):
            return -1
        if form.stretches is None:
            return _close_outside_calls(text, at, close, form.opens, form.closes)
    values = None
    while at >= 0:
        while cur is not None and 0 <= cur[1] <= at:
            cur = next(stretches, None)  # (a stretch that ended before the close)
        if cur is None or cur[0] > at or cur[1] < 0:
            # No call is open where it stands, or one that never closes:
            # the close ends a thinking, as it always did.
            return at
        if begun and cur[2] is HELD:
            return at
        if begun and cur[2] is None:
            if _in_a_value(form, text, cur[0], at):
                values = values or _Values(form, text)
                if not values.closed_later(at):
                    return at
            elif not _json_spans(text, cur[0], at):
                calls = _calls_read(form, text[cur[0]:cur[1]], tools)
                # (A form whose values are quoted by its own syntax,
                # Python's: a call that reads with the close in an argument
                # was written whole around it, whatever its text shows
                # after the close. One a thinking broke off inside a quoted
                # value does not read.)
                holds = any(close in c["function"]["arguments"] for c in calls)
                if not holds or (not form.quotes and _calls_read_as_before(form, text[at + len(close):cur[1]], tools)):
                    if holds and _CLOSE_HELD.get() is not None:
                        _CLOSE_HELD.get().append(at)  # (Train your AI session 27's review: the rest is read as before, read_answer)
                    return at
        at = text.find(close, cur[1])
    return -1


def _bracket_end(text: str, pos: int) -> int:
    """Where the bracket that opens at text[pos] closes (the place after
    its closing bracket), quoted texts skipped and the brackets inside it
    counted; -1 where it never does. One pass."""
    depth, i, n = 0, pos, len(text)
    while i < n:
        ch = text[i]
        if ch in "'\"":
            i = _skip_quoted(text, i)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth <= 0:
                return i + 1
        i += 1
    return -1


def _a_value(text: str, tools: list) -> bool:
    """One value as JSON or Python writes it, or a list of calls as Python
    writes them, to tools the chat offered or not: read, never run. A
    bracket longer than Python's reader is given here (_literal) is taken
    for one: words that open with a bracket do not run that long."""
    return len(text) > 20_000 or _json(text)[1] or _literal(text)[1] or _py_calls(text, tools) is not None


def _close_after_a_bracket(text: str, at: int, close: str, form, tools: list) -> int:
    """For a form with no opening mark for its calls, an answer that begins
    the way its calls do (a bracket; Llama 3's own mark) with no thinking
    open: where the close that ends a thinking stands, at or after `at`, or
    -1 when none does.

    Such an answer is most often no thinking at all, and its closes are its
    own text or words after it: a call (the reader says), a call the
    answer's length cut (its bracket never closes), a call of a tool
    the chat did not offer, a value a user asked for (JSON, a list as
    Python writes one). It holds a thinking only where what it begins with
    is none of those (words that happen to open with a bracket): its first
    close after that bracket ends it, and the call after the close is
    read. What it trades: a thinking nobody opened whose first bracket is
    a value ([1], ["note"]), or holds an apostrophe, or never closes, is
    not found, as before this rule; and an answer whose first bracket is
    nearly a value (JSON's words mixed with Python's, a link) is cut at a
    close in its later words. It is for the bracket the form's own calls
    open with: an answer that opens with the other one is read as any
    words are, as it always was."""
    lead = len(text) - len(text.lstrip())
    if text[lead] not in "[{" or _calls_read(form, text, tools):
        return -1
    end = _bracket_end(text, lead)
    if end < 0 or _a_value(text[lead:end], tools):
        return -1
    return at if at >= end else text.find(close, end)


def split_thinking(text: str, opened: bool, form=None, tools: list | None = None, closed: bool = False) -> tuple[str | None, str]:
    """(its thinking, the rest): thinking_parts' first two."""
    return thinking_parts(text, opened, form, tools, closed)[:2]


def thinking_parts(text: str, opened: bool, form=None, tools: list | None = None, closed: bool = False) -> tuple[str | None, str, str]:
    """(its thinking, the rest, the words before the thinking), read by the
    form's own marks for a thinking (_split). A form whose marks are others
    than <think> and </think> (Mistral's [THINK], Gemma 4's thought
    channel), where it finds no thinking and the answer begins with
    <think>: read by those. A model whose chat template writes no thinking
    at all (Mistral 7B v0.3's, Ministral 3's) learns a row's thinking
    between them (rows._answer), and it came back in the answer's words."""
    form = FORMS["qwen"] if form is None else form
    thinking, rest, before = _split(text, opened, form.think, form, tools or [], closed)
    if thinking is None and form.think != _THINK_MARKS and rest == text and text.lstrip().startswith(THINK_OPEN):
        return _split(text, False, _THINK_MARKS, form, tools or [], False)
    return thinking, rest, before


def _split(text: str, opened: bool, think: tuple, form, tools: list, closed: bool) -> tuple[str | None, str, str]:
    """(its thinking, the rest, the words before the thinking: what the
    model wrote before a thinking it opened itself, which is no thinking
    and was dropped; none where the prompt opened the thinking, since what
    stands before a second opening there is thinking). `opened`: the chat template began the
    answer with the thinking's opening (<think>), so the model's text starts
    inside its thinking. `closed`: the template ended the prompt with the
    thinking's close (thinking off on Qwen3's and DeepSeek V3.1's), so the
    answer begins outside any thinking: a close in it, with no opening of
    the model's own before it, is words. An answer that begins the way a
    form with no opening mark writes its calls (a bracket, in Llama 3's and
    Llama 4's forms) is read by _close_after_a_bracket. A model may go from
    its thinking straight to a call, with no close: the call ends the
    thinking, as these models' own templates read it. `think` is the
    thinking's opening and
    close, `form` the form the model writes its calls in (where its calls
    begin, its reader), `tools` the tools the chat offered."""
    start, close = think
    at = text.find(close)
    if at >= 0:
        begun = opened
        whole = False
        if not begun:
            # A thinking the model opened itself: its opening stands before
            # the close and before any call.
            whole = bool(form.starts) and text.lstrip().startswith(form.starts) and not any(o in text for o in form.opens)
            first = len(text) - len(text.lstrip()) if whole else _first_call(text, form.opens)
            own = text.find(start)
            begun = 0 <= own < at and (first < 0 or own < first)
        if not begun and closed:
            at = -1
        elif whole and not begun:
            at = _close_after_a_bracket(text, at, close, form, tools)
        else:
            at = _thinking_close(text, at, close, form, tools, begun)
    if at >= 0:
        head, rest = text[:at], text[at + len(close):]
        before, opening, inner = head.partition(start)
        return (inner if opening else head).strip() or None, rest.lstrip("\n"), before if opening and not opened else ""
    stripped = text.lstrip()
    if opened or stripped.startswith(start):
        inner = stripped[len(start):] if stripped.startswith(start) else text
        cut = _first_call(inner, form.opens)
        if cut >= 0:
            return inner[:cut].strip() or None, inner[cut:], ""
        return inner.strip() or None, "", ""
    return None, text, ""


def _schema_of(tools: list, name: str, parameter: str) -> dict | None:
    for t in tools or []:
        f = t.get("function") if isinstance(t, dict) else None
        if isinstance(f, dict) and f.get("name") == name:
            params = f.get("parameters")
            props = params.get("properties") if isinstance(params, dict) else None
            s = props.get(parameter) if isinstance(props, dict) else None
            return s if isinstance(s, dict) else None
    return None


def _known(name, tools: list) -> bool:
    """A name of a tool the chat offered."""
    return any(isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name") == name for t in tools or [])


# How many entries of nested "anyOf" and "oneOf" lists one reading of a
# parameter's schema walks in all (a schema is the caller's own text).
_SCHEMA_WALK = 256


def _kind(schema: dict | None, depth: int = 0, left: list | None = None):
    """The type a parameter's schema names: its "type" (the first beside
    null in a list), the one type an "anyOf" or a "oneOf" names beside null
    (Python tool libraries write an optional text so), or text for an
    "enum" of texts; None when it names none."""
    left = [_SCHEMA_WALK] if left is None else left
    if not isinstance(schema, dict) or depth > 8:
        return None
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    if kind is None:
        for key in ("anyOf", "oneOf"):
            subs = schema.get(key)
            if isinstance(subs, list):
                kinds = set()
                for x in subs:
                    if left[0] <= 0:
                        break
                    left[0] -= 1
                    k = _kind(x, depth + 1, left)
                    if k and k != "null":
                        kinds.add(k)
                kind = kinds.pop() if len(kinds) == 1 else None
                break
    enum = schema.get("enum")
    if kind is None and isinstance(enum, list) and enum and all(isinstance(v, str) for v in enum):
        kind = "string"
    return kind if isinstance(kind, str) else None


def _takes_null(schema: dict | None, depth: int = 0, left: list | None = None) -> bool:
    """A parameter's schema takes a null: "null" among its types, "nullable"
    true, a null in its "enum", or an entry of its "anyOf" or "oneOf" that
    takes one (walked as _kind walks them)."""
    left = [_SCHEMA_WALK] if left is None else left
    if not isinstance(schema, dict) or depth > 8:
        return False
    kind = schema.get("type")
    if kind == "null" or (isinstance(kind, list) and "null" in kind) or schema.get("nullable") is True:
        return True
    enum = schema.get("enum")
    if isinstance(enum, list) and None in enum:
        return True
    for key in ("anyOf", "oneOf"):
        subs = schema.get(key)
        if isinstance(subs, list):
            for x in subs:
                if left[0] <= 0:
                    return False
                left[0] -= 1
                if _takes_null(x, depth + 1, left):
                    return True
    return False


def typed(raw: str, schema: dict | None):
    """A parameter written as text, read by the type its schema names. A
    text that is exactly None or null is null (templates write a null so:
    Qwen3.6's, GLM's and MiniMax M2's as null; Nemotron 3's, MiniCPM5's and
    Llama 4's as None), unless the parameter is a text whose schema takes no
    null: there the word stays."""
    kind = _kind(schema)
    t = raw.strip()
    if t in ("None", "null") and (kind != "string" or _takes_null(schema)):
        return None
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
    v, ok = _json(t)
    # NaN, an infinity or a number too long to write is no JSON a caller
    # reads: the text stays.
    return v if ok and _jsonable(v) else raw


def _jsonable(v, depth: int = 0) -> bool:
    """A value JSON writes as it is: objects with text keys, lists, text,
    true, false, null, and numbers that are no NaN, no infinity and not too
    long to write."""
    if depth > 200:
        return False
    if v is None or isinstance(v, (bool, str)):
        return True
    if isinstance(v, int):
        return v.bit_length() <= 12_000
    if isinstance(v, float):
        return v == v and v not in (float("inf"), float("-inf"))
    if isinstance(v, list):
        return all(_jsonable(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, str) and _jsonable(x, depth + 1) for k, x in v.items())
    return False


def _call(name: str, args) -> dict | None:
    """A call as OpenAI's API gives it, or None when its arguments are not
    JSON (NaN, infinity, a set, a number too long to write): its text then
    stays the answer's words, which every caller can read."""
    if not isinstance(args, str) and not _jsonable(args):
        return None
    try:
        text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        return None
    return {"id": "call_" + secrets.token_hex(12), "type": "function", "function": {"name": name, "arguments": text}}


def _args_of(value):
    """A call's arguments as written: an object, or JSON text of one."""
    if isinstance(value, str):
        if not value.strip():
            return {}
        v, ok = _json(value)
        return v if ok else value
    return {} if value is None else value


# Python's own reader is given a model's text in two places (_literal and
# _py_calls), to read it, never to run it. It warns about an escape it
# does not know ('C:\dir'), and a warning goes to the process's error
# output, which the door keeps as the serving process's log: a line for
# each such text of an answer, with characters of the answer in it. A
# model's text is parsed under a name of its own, and what Python says of
# a text of that name is not printed.
_ANSWER = "<a model's answer>"
warnings.filterwarnings("ignore", category=SyntaxWarning, module=re.escape(_ANSWER))


def _skip_quoted(source: str, i: int) -> int:
    """Where a quoted text that begins at source[i] ends (a quote, or three),
    a backslash escaping the character after it."""
    n = len(source)
    q = source[i] * 3 if source.startswith(source[i] * 3, i) else source[i]
    j = i + len(q)
    while j < n and not source.startswith(q, j):
        j += 2 if source[j] == "\\" else 1
    return j + len(q)


def _py_scan(source: str, depth_limit: int = 100):
    """One pass over a text in Python's syntax, its quoted texts and comments
    skipped (Python 3.12's own tokenizer took the square of a long line's
    length inside the image: Train your AI session 24's review). (where each
    word Python keeps for itself stands as an argument's name, after "(" or
    "," and before a single "=", as (where it starts, the word); whether
    brackets outside quoted texts nest deeper than `depth_limit`)."""
    out, i, n, prev, depth, deep = [], 0, len(source), "", 0, False
    while i < n:
        ch = source[i]
        if ch in "'\"":
            i, prev = _skip_quoted(source, i), "text"
        elif ch == "#":
            j = source.find("\n", i)
            i = n if j < 0 else j
        elif ch.isspace() or ch == "\\":
            i += 1
        elif ch == "_" or ch.isalpha():
            j = i + 1
            while j < n and (source[j] == "_" or source[j].isalnum()):
                j += 1
            k = j
            while k < n and (source[k].isspace() or source[k] == "\\"):
                k += 1
            if prev in ("(", ",") and keyword.iskeyword(source[i:j]) and source.startswith("=", k) and not source.startswith("==", k):
                out.append((i, source[i:j]))
            i, prev = j, "word"
        else:
            if ch in "([{":
                depth += 1
                deep = deep or depth > depth_limit
            elif ch in ")]}":
                depth -= 1
            i, prev = i + 1, ch
    return out, deep


def _deeper_than(s: str, limit: int) -> bool:
    """Brackets outside quoted texts nested deeper than `limit`: Python's
    own reader of a value is never given such a text (it can crash on one)."""
    return _py_scan(s, limit)[1]


def _literal(text: str):
    """(the value, True) for a text in Python's way of writing an object, a
    list, true, false or null ({'a': 1}, [1, 2], True, None), read and never
    run; else (None, False). Never a number: JSON has read numbers already,
    and Python reads an address written 0x... as one."""
    t = text.strip()
    if not t or len(t) > 20_000 or _deeper_than(t, 100):
        return None, False
    try:
        v = ast.literal_eval(ast.parse(t, filename=_ANSWER, mode="eval"))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None, False
    if (v is None or isinstance(v, (dict, list, bool))) and _jsonable(v):
        return v, True
    return None, False


def _text_value(raw: str, schema: dict | None):
    """A value written as text, read by the type its schema names; where
    the schema names an object, a list or nothing, a text in Python's way of
    writing a value ({'a': 1}, True) is read as that value."""
    v = typed(raw, schema)
    if isinstance(v, str) and _kind(schema) not in ("string", "number", "integer", "boolean"):
        lit, ok = _literal(v)
        if ok:
            return lit
    return v


# An answer in which a thinking nobody opened may stand: no thinking is
# known to be open or closed, the text holds a thinking's close, and words
# stand before its first call (read_answer). Such words may be a thinking
# that began a call and broke it off, with the model's own call after it,
# and no mark tells that from a call whose value shows a call: its calls
# are cut and its way chosen as every image before did (no call's own
# close, _Pairs; no other way than the first the text holds an opening of,
# _qwen_read).
_AS_BEFORE = contextvars.ContextVar("agentgates_calls_cut_as_before", default=False)
# Where the thinking's rule took a close that stood inside a call whose arguments hold it for the
# thinking's end (what follows it reads as a call by itself): read_answer reads the rest as before.
_CLOSE_HELD = contextvars.ContextVar("agentgates_close_held", default=None)
# Gemma 4's quote-mark reading is off for a stretch read after one that was not
# read whole (_block_cuts): it may stand inside the text of a call not read.
_GEMMA_QUOTES_OFF = contextvars.ContextVar("agentgates_gemma_quotes_off", default=False)


class _Pairs:
    """Where one opening mark and its closing mark stand in a text, found
    once: each opening's own close (`own`: the close that balances it, the
    marks between the two paired off, so an opening inside is closed by the
    close nearest after it), and the first opening or close at or after a
    place. A value that shows a whole call, or a whole argument, holds its
    marks in pairs: the call's own close is the one that balances its
    opening, not the first after it. An opening that no close balances has
    none (words that name an opening and never close it; a call cut short).
    `opening`: a text, or a pattern (MiniCPM5's)."""

    def __init__(self, text: str, opening, closing: str):
        if isinstance(opening, str):
            self.opens, i = [], text.find(opening)
            while i >= 0:
                self.opens.append(i)
                i = text.find(opening, i + len(opening))
            self.ends = [i + len(opening) for i in self.opens]
        else:
            found = [(m.start(), m.end()) for m in opening.finditer(text)]
            self.opens, self.ends = [a for a, _ in found], [b for _, b in found]
        self.closes, j = [], text.find(closing)
        while j >= 0:
            self.closes.append(j)
            j = text.find(closing, j + len(closing))
        self.own: dict[int, int] = {}
        if _AS_BEFORE.get():
            return
        # after each mark, the innermost opening still open (`top`, by the mark's place `at`)
        self.at, self.top = [], []
        stack, c = [], 0
        for o in self.opens + [len(text) + 1]:
            while c < len(self.closes) and self.closes[c] < o:
                if stack:
                    self.own[stack.pop()] = self.closes[c]
                self.at.append(self.closes[c])
                self.top.append(stack[-1] if stack else -1)
                c += 1
            stack.append(o)
            self.at.append(o)
            self.top.append(o)

    def whole(self, a: int, b: int) -> bool:
        """The marks in text[a:b] pair off among themselves: as many closes as openings, and no opening
        of it still open at b."""
        if bisect.bisect_left(self.opens, b) - bisect.bisect_left(self.opens, a) != bisect.bisect_left(self.closes, b) - bisect.bisect_left(self.closes, a):
            return False
        k = bisect.bisect_left(self.at, b)
        return k == 0 or self.top[k - 1] < a

    def first_open(self, pos: int) -> tuple[int, int] | None:
        """(where the first opening at or after `pos` starts, where it
        ends), or None."""
        k = bisect.bisect_left(self.opens, pos)
        return (self.opens[k], self.ends[k]) if k < len(self.opens) else None

    def first_close(self, pos: int) -> int:
        k = bisect.bisect_left(self.closes, pos)
        return self.closes[k] if k < len(self.closes) else -1

    def close_of(self, opening: int, after: int) -> int:
        """Where the call that opens at `opening` closes: its own close,
        else the first close at or after `after` (the rule of every image
        before, which every call with no call shown inside it still reads
        by), else -1."""
        own = self.own.get(opening, -1)
        return own if own >= after else self.first_close(after)


def _only_words(text: str) -> bool:
    """A text holds more than space and a thinking's marks (and {}, a call
    with no arguments as JSON writes one: Train your AI session 27's review)."""
    t = text.replace(THINK_OPEN, "").replace(THINK_CLOSE, "").strip()
    return bool(t) and t != "{}"


def _fn_whole(b: str) -> bool:
    """A call in Qwen's function way, from its opening to its own close, is nothing but its arguments,
    each closed by its own close, and space; and nothing but space stands after its own close."""
    gt = b.find(">", len(FUNCTION_OPEN))
    end = _Pairs(b, FUNCTION_OPEN, FUNCTION_CLOSE).own.get(0, -1) if b.startswith(FUNCTION_OPEN) else -1
    if gt < 0 or end < gt or b[end + len(FUNCTION_CLOSE):].strip():
        return False
    values, pos = _Pairs(b, PARAMETER_OPEN, PARAMETER_CLOSE), gt + 1
    lead = b.find("<", pos, end)
    if lead > pos and b[pos:lead].strip() and "\n" in b[pos:lead]:
        pos = lead  # (a line of words before the first argument, as the readers always read it)
    while True:
        while pos < end and b[pos].isspace():
            pos += 1
        if pos >= end:
            return pos == end
        close = values.own.get(pos, -1) if b.startswith(PARAMETER_OPEN, pos) else -1
        named = b.find(">", pos, close) if close > pos else -1
        if not pos < close < end or named < 0 or 0 <= b.find("\n", pos, named):
            return False  # (no argument here, or one whose name does not end on its line: _parameters reads none)
        pos = close + len(PARAMETER_CLOSE)


def _tags_whole(body: str, pos: int, end: int, pairs, close_tag: str, inside=None) -> bool:
    """body[pos:end] is nothing but tags of one kind, each closed by its own close, and space (a line of words before
    the first, as the readers always read it)."""
    lead = body.find("<", pos, end)
    if lead > pos and body[pos:lead].strip() and "\n" in body[pos:lead]:
        pos = lead  # (a line of words before the first tag)
    while True:
        while pos < end and body[pos].isspace():
            pos += 1
        if pos >= end:
            return pos == end
        at = pairs.first_open(pos)
        close = pairs.own.get(pos, -1) if at is not None and at[0] == pos else -1
        if not pos < close < end:
            return False
        q = body.find('">', at[1], close)
        if q < 0 or "<" in body[at[1]:q] or (inside is not None and not inside(q + 2, close)):
            return False  # (Train your AI session 27's review: a name that holds markup, a draft's opening of an argument)
        pos = close + len(close_tag)


def _minicpm_whole(body: str) -> bool:
    q = body.find('">')
    return q >= 0 and _tags_whole(body, q + 2, len(body), _Pairs(body, _MINICPM_PARAM, "</param>"), "</param>")


def _minimax_whole(body: str) -> bool:
    params = _Pairs(body, '<parameter name="', "</parameter>")
    return _tags_whole(body, 0, len(body), _Pairs(body, '<invoke name="', "</invoke>"), "</invoke>", lambda a, b: _tags_whole(body, a, b, params, "</parameter>"))


def _glm_whole(body: str) -> bool:
    b = body.strip()
    if b.startswith(FUNCTION_OPEN):
        return _fn_whole(b)
    k = body.find(ARG_KEY)
    if k < 0 or b.startswith("{"):
        return True  # (a name alone, or JSON, which the reader reads whole or not at all)
    values, pos, n = _Pairs(body, ARG_VALUE, ARG_VALUE_CLOSE), k, len(body)
    while True:
        while pos < n and body[pos].isspace():
            pos += 1
        if pos >= n:
            return True
        j = body.find(ARG_KEY_CLOSE, pos + len(ARG_KEY)) if body.startswith(ARG_KEY, pos) else -1
        if j < 0:
            return False
        v = j + len(ARG_KEY_CLOSE)
        while v < n and body[v].isspace():
            v += 1
        close = values.own.get(v, -1) if body.startswith(ARG_VALUE, v) else -1
        if close < v:
            return False
        pos = close + len(ARG_VALUE_CLOSE)


def read_call(body: str, tools: list) -> dict | None:
    """One call's text (inside <tool_call>), in either of Qwen's forms, or
    None when it names no function. In the function way the call runs to
    its own </function> (_Pairs), each argument to its own </parameter>. An
    opening and a close with no argument and words between them is no call
    (words that name an opening with a tool's name and later a closing
    mark were read as a call with no arguments)."""
    b = body.strip()
    if b.startswith("{"):
        obj, ok = _json(b)
        if not ok or not isinstance(obj, dict):
            return None
        name = obj.get("name")
        if not isinstance(name, str) or not name:
            return None
        return _call(name, _args_of(obj.get("arguments", obj.get("parameters", {}))))
    if not b.startswith(FUNCTION_OPEN):
        return None
    gt = b.find(">", len(FUNCTION_OPEN))
    line = b.find("\n", len(FUNCTION_OPEN))
    if gt <= len(FUNCTION_OPEN) or 0 <= line < gt:
        return None
    name = b[len(FUNCTION_OPEN):gt].strip()
    end = _Pairs(b, FUNCTION_OPEN, FUNCTION_CLOSE).close_of(0, gt + 1)
    inner = b[gt + 1:len(b) if end < 0 else end]
    found = _parameters(inner)
    if not found and _only_words(inner):
        return None
    params = {}
    for key, raw in found:
        if raw.startswith("\n"):
            raw = raw[1:]
        if raw.endswith("\n"):
            raw = raw[:-1]
        params[key] = typed(raw, _schema_of(tools, name, key))
    return _call(name, params)


def _parameters(body: str) -> list[tuple[str, str]]:
    """Each <parameter=name>value</parameter> of a call, in order, a value
    running to its own close (_Pairs: a value that shows an argument, or a
    whole call, holds those marks in pairs). A value left unclosed ends
    where the next parameter begins, never swallowing it."""
    out = []
    pos = 0
    pairs = _Pairs(body, PARAMETER_OPEN, PARAMETER_CLOSE)
    while True:
        at = pairs.first_open(pos)
        if at is None:
            return out
        i = at[0]
        j = body.find(">", i)
        if j < 0 or 0 <= body.find("\n", i, j):
            return out
        start = j + 1
        end = pairs.own.get(i, -1)
        if end < start:
            nxt = pairs.first_open(start)
            ends = [k for k in (pairs.first_close(start), nxt[0] if nxt else -1) if k >= 0]
            end = min(ends) if ends else len(body)
        out.append((body[i + len(PARAMETER_OPEN):j].strip(), body[start:end]))
        pos = end + (len(PARAMETER_CLOSE) if body.startswith(PARAMETER_CLOSE, end) else 0)


# How many times in one text a reader tries a call's own close where the
# call does not read to it and the first close is read again: a text made
# of openings nested without end is then read as before, in time that
# grows with the text.
_OWN_CLOSE_TRIES = 8


def _qwen_cuts(text: str, wrapped: bool, fn: _Pairs, tc: _Pairs | None, tools: list):
    """Each stretch Qwen's reader takes for a call in a text, read by
    <tool_call> (`wrapped`) or by a bare <function=: (where it opens, where
    it ends, the call or None), left to right; for the last, an opening
    never closed, (where it opens, -1, None).

    A call ends at the first close after its opening, as in every image
    before, but where its own text goes on past that close and reads as a
    call to there: in the function way, to the </function> that balances
    its opening (a value that shows a whole call holds one of its own); as
    JSON, to where the JSON value that begins it ends, when the text up to
    the first close is no JSON and that value is followed by a close (a
    text inside it holds the close's own characters). A stretch that does
    not read as a call to its own close is cut at the first close, and
    read, as before."""
    pos, tries = 0, _OWN_CLOSE_TRIES
    while not wrapped:
        at = fn.first_open(pos)
        if at is None:
            return
        i = at[0]
        first = fn.first_close(at[1])
        if first < 0:
            yield i, -1, None
            return
        own, call = fn.own.get(i, -1), None
        nxt = fn.first_open(at[1])
        if nxt is not None and nxt[0] < first and text.find(PARAMETER_OPEN, at[1], nxt[0]) < 0:
            pos = at[1]  # (Train your AI session 27's review: an opening another opening follows before any argument and any close is words)
            continue
        if own > first and tries > 0:
            call = read_call(text[i:own + len(FUNCTION_CLOSE)], tools) if _fn_whole(text[i:own + len(FUNCTION_CLOSE)]) else None
            tries -= call is None
        j = own if call is not None else first
        pos = j + len(FUNCTION_CLOSE)
        yield i, pos, call if call is not None else read_call(text[i:pos], tools)
    while True:
        at = tc.first_open(pos)
        if at is None:
            return
        i, start = at
        first = tc.first_close(start)
        if first < 0:
            yield i, -1, None
            return
        s = start
        while s < first and text[s].isspace():
            s += 1
        j, call = first, None
        if text.startswith(FUNCTION_OPEN, s):
            own = fn.own.get(s, -1)
            far = tc.first_close(own + len(FUNCTION_CLOSE)) if own > first and tries > 0 else -1
            if far >= 0:
                call = read_call(text[start:far], tools) if _fn_whole(text[start:far].strip()) else None
                tries -= call is None
                j = far if call is not None else first
        elif text.startswith("{", s) and tries > 0 and not _AS_BEFORE.get() and not _json(text[s:first].strip())[1]:
            got = _json_at(text, s)
            e = len(text) if got is None or not isinstance(got[0], dict) else got[1]
            while e < len(text) and text[e].isspace():
                e += 1
            if text.startswith(CALL_CLOSE, e):
                call = read_call(text[start:e], tools)
                j = e if call is not None else first
            tries -= call is None
        pos = j + len(CALL_CLOSE)
        yield i, pos, call if call is not None else read_call(text[start:j], tools)


def _inside(places: list[int], spans: list[tuple[int, int]]) -> bool:
    """Every place stands inside one of the spans (sorted, apart)."""
    starts = [a for a, _ in spans]
    for at in places:
        k = bisect.bisect_right(starts, at) - 1
        if k < 0 or at >= spans[k][1]:
            return False
    return True


def _whole_values(text: str, read: list, fn: _Pairs) -> list[tuple[int, int]]:
    """Where the values of the calls Qwen's reader read in a text stand,
    for the calls that are whole by their own marks: a call written as
    JSON (the JSON value itself: it escapes what it holds); in the function
    way, each argument's value that its own </parameter> closes, in a call
    its own </function> closes. What stands there is that value's text. A
    call the reader made of an opening that closes by some other call's
    mark (one a thinking began and broke off) has none."""
    spans = []
    for i, end, call in read:
        if call is None or end < 0:
            continue
        s = i + len(CALL_OPEN) if text.startswith(CALL_OPEN, i) else i
        while s < end and text[s].isspace():
            s += 1
        if text.startswith("{", s):
            spans.append((s, end))
            continue
        own = fn.own.get(s, -1)
        if not text.startswith(FUNCTION_OPEN, s) or not s < own < end or not _fn_whole(text[s:own + len(FUNCTION_CLOSE)]):
            continue
        values = _Pairs(text[s:own], PARAMETER_OPEN, PARAMETER_CLOSE)
        pos = 0
        while True:
            at = values.first_open(pos)
            if at is None:
                break
            close = values.own.get(at[0], -1)
            if close < 0:
                break
            spans.append((s + at[1], s + close))
            pos = close + len(PARAMETER_CLOSE)
    return spans


def _qwen_read(text: str, tools: list) -> list[tuple]:
    """Qwen's calls in a text: each stretch its reader takes for a call, as
    (where it opens, where it ends, the call or None), cut by _qwen_cuts.

    Read by <tool_call> where the text holds one, as in every image
    before; but by the bare <function= where the answer's first opening is
    one and every <tool_call> of the text stands inside a value of a call
    read that way, a call whole by its own marks (_whole_values): the
    model's own calls are bare there, and a <tool_call> in a value is that
    value's text (a file that shows a call was read as the call the model
    made, and the model's own as words). A bare call that a thinking only
    began, with the model's own call in <tool_call> after it, closes no
    value of its own: read by <tool_call>, as before."""
    fn = _Pairs(text, FUNCTION_OPEN, FUNCTION_CLOSE)
    read = lambda wrapped, tc: list(_qwen_cuts(text, wrapped, fn, tc, tools))  # noqa: E731
    if CALL_OPEN not in text:
        return read(False, None)
    tc = _Pairs(text, CALL_OPEN, CALL_CLOSE)
    if fn.opens and fn.opens[0] < tc.opens[0] and not _AS_BEFORE.get():
        bare = read(False, None)
        spans = _whole_values(text, bare, fn)
        if spans and _inside(tc.opens, spans):
            return bare
    return read(True, tc)


def read_calls(text: str, tools: list, ended: bool = True, read: list | None = None) -> tuple[str, list[dict], bool]:
    """Qwen's forms: (the words outside the calls, the calls, whether a call
    was cut off). A call's text that names no function stays in the words.
    A call left unclosed is a cut call, as in every image before. `read`:
    the text's stretches, where they are read already (_qwen_read)."""
    words, calls, pos = [], [], 0
    for i, end, call in _qwen_read(text, tools) if read is None else read:
        words.append(text[pos:i])
        if end < 0:
            return "".join(words).strip(), calls, True
        if call is None:
            words.append(text[i:end])
        else:
            calls.append(call)
        pos = end
    words.append(text[pos:])
    return "".join(words).strip(), calls, False


def _qwen_stretches(text: str, tools: list):
    """How read_calls cuts (_stretches)."""
    for i, end, _ in _qwen_read(text, tools):
        yield (i, -1, False) if end < 0 else (i, end, None)


def _block_cuts(text: str, opener, closer: str, parse, whole=None, named=None):
    """Each stretch a form's reader takes for a call, or a group of calls,
    between an opening (`opener`: its text, or a pattern) and `closer`:
    (where it opens, where it ends, its calls or None), left to right; for
    the last, an opening never closed, (where it opens, -1, None).
    `parse(what is between)` gives its calls, or None when it names none.
    `named(text, end of the opening)`: the opening is words that name it,
    the next opening of its kind standing before any argument of its or
    any close (MiniCPM5's and MiniMax M2's: _minicpm_named); the stretch
    then begins at that next opening, and the words stay words.

    A stretch ends at the first close after its opening, as in every image
    before, but where its opening's own close (_Pairs) stands further on
    and what is between reads as calls to there: a value that shows a
    whole call holds an opening and a close of its own, and the call the
    model made was cut at the shown one's close, the shown one then read
    as a call."""
    pairs = _Pairs(text, opener, closer)
    pos, tries, top = 0, _OWN_CLOSE_TRIES, True
    while True:
        at = pairs.first_open(pos)
        if at is None:
            return
        i, start = at
        if named is not None and named(text, start):
            pos = start
            continue
        first = pairs.first_close(start)
        if first < 0:
            yield i, -1, None
            return
        read = parse if top else (lambda body: _quotes_off(parse, body))
        own, got = pairs.own.get(i, -1), None
        if own > first and tries > 0:
            got = read(text[start:own]) if whole is None or whole(text[start:own]) else None
            tries -= not got
        j = own if got else first
        pos = j + len(closer)
        calls = (got or read(text[start:j])) or None
        if calls is None or (own > first and j == first):
            # A stretch that read as no call, or was cut at its first close
            # where its own close stands further on: what follows may stand
            # inside the text of a call not read (a call that value shows),
            # and is read without Gemma 4's quote-mark reading, as every
            # image before read it.
            top = False
        yield i, pos, calls


def _quotes_off(parse, body: str):
    """parse(body) without Gemma 4's quote-mark reading (_block_cuts)."""
    token = _GEMMA_QUOTES_OFF.set(True)
    try:
        return parse(body)
    finally:
        _GEMMA_QUOTES_OFF.reset(token)


def _blocks(text: str, opener, closer: str, parse, ended: bool, whole=None, named=None) -> tuple[str, list[dict], bool]:
    """(the words outside the calls, the calls, whether a call was cut off)
    for a form that writes each call, or a group of them, between an
    opening and `closer`, cut by _block_cuts. A stretch that names no call
    stays in the words. An opening never closed is a call the answer's
    length cut off; when the model stopped by itself (`ended`), it is the
    answer's words."""
    words, calls, pos = [], [], 0
    for i, end, got in _block_cuts(text, opener, closer, parse, whole, named):
        words.append(text[pos:i])
        if end < 0:
            if ended:
                words.append(text[i:])
            return "".join(words).strip(), calls, not ended
        if got:
            calls.extend(got)
        else:
            words.append(text[i:end])
        pos = end
    words.append(text[pos:])
    return "".join(words).strip(), calls, False


def _marks_pair_off(text: str, a: int, b: int, outer) -> bool:
    """In text[a:b], as many openings as closes of each (opening, close) of `outer` (an opening: a text or a
    pattern)."""
    for opening, closing in outer:
        n = len(opening.findall(text, a, b)) if not isinstance(opening, str) else text.count(opening, a, b)
        if n != text.count(closing, a, b):
            return False
    return True


def _tagged(body: str, start, end_tag: str, outer=(), runs_on: bool = False) -> tuple[list[tuple[str, str]], bool]:
    """(each <tag name="NAME">VALUE</tag> of a text, left to right, as
    (NAME, VALUE); whether every such tag met was whole). `start` is the
    text up to the name's first quote, or a pattern for it. A value runs
    to its tag's own close (_Pairs: a value that shows a whole tag of the
    same kind holds one of its own), else to the first close after it.
    Read with str.find: a pattern took minutes on openings left unclosed
    (Train your AI session 24's review). `runs_on`: a value runs on past a
    close that words follow before the next close, with no tag of its kind
    opened between (MiniMax M2 writes a value as it is, and only a line
    after its close: words there are the value's own, which showed the
    close)."""
    out, pos = [], 0
    pairs = _Pairs(body, start, end_tag)
    while True:
        at = pairs.first_open(pos)
        if at is None:
            return out, True
        i, k = at
        q = body.find('">', k)
        named = pairs.first_open(k)
        if q < 0 or (named is not None and named[0] < q):
            return out, False  # (Train your AI session 27's review: a name that holds the opening of a tag of its kind, as before the change)
        e = pairs.own.get(i, -1)
        if e >= q + 2 and not _marks_pair_off(body, q + 2, e, outer):
            e = -1  # (Train your AI session 27's review: a value that holds a call's opening without its close, or the reverse, is not whole)
        if e < q + 2:
            # No close of its own: the first close after it, as before, and
            # a tag of the same kind opened before that close was left
            # unclosed (one of the two is not whole).
            e = pairs.first_close(q + 2)
            inner = pairs.first_open(k)
            if e < 0 or (inner is not None and inner[0] < e):
                return out, False
        while runs_on:
            after = e + len(end_tag)
            nxt, opened = pairs.first_close(after), pairs.first_open(after)
            if nxt < 0 or (opened is not None and opened[0] < nxt) or not body[after:nxt].strip() or not _marks_pair_off(body, after, nxt, outer):
                break
            e = nxt
        out.append((body[k:q], body[q + 2:e]))
        pos = e + len(end_tag)


# GLM-4.5 and on: the name, then each argument's key and value (a string as
# it is, any other value as JSON), with a line between each or none.
ARG_KEY, ARG_KEY_CLOSE, ARG_VALUE, ARG_VALUE_CLOSE = "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"


def _glm_pairs(body: str) -> tuple[list[tuple[str, str]], bool]:
    """(each <arg_key>key</arg_key><arg_value>value</arg_value>, left to
    right; whether every key met has its value, closed). A value runs to
    its own close (_Pairs: a value that shows a whole call holds values of
    its own), else to the first close after it. Read with str.find: a
    pattern took minutes on values left unclosed (Train your AI session
    24's review: 1,000 of them, 43 seconds)."""
    out, pos, n = [], 0, len(body)
    values = _Pairs(body, ARG_VALUE, ARG_VALUE_CLOSE)
    while True:
        i = body.find(ARG_KEY, pos)
        if i < 0:
            return out, True
        j = body.find(ARG_KEY_CLOSE, i + len(ARG_KEY))
        if j < 0 or 0 <= body.find(ARG_KEY, i + len(ARG_KEY), j):
            return out, False  # (Train your AI session 27's review: a key that holds a key's opening, as before the change)
        v = j + len(ARG_KEY_CLOSE)
        while v < n and body[v].isspace():
            v += 1
        if not body.startswith(ARG_VALUE, v):
            return out, False
        e = values.own.get(v, -1)
        if e < v:
            # No close of its own: the first close after it, as before, and
            # a key that stands before that close has no value of its own
            # (an argument left unclosed).
            e = values.first_close(v + len(ARG_VALUE))
            if e < 0 or 0 <= body.find(ARG_KEY, v, e):
                return out, False
        out.append((body[i + len(ARG_KEY):j], body[v + len(ARG_VALUE):e]))
        pos = e + len(ARG_VALUE_CLOSE)


def _glm_calls(body: str, tools: list) -> list[dict] | None:
    k = body.find(ARG_KEY)
    name = (body if k < 0 else body[:k]).strip()
    if not TOOL_NAME.fullmatch(name):
        # Qwen's JSON inside <tool_call>, which some GLM models also write.
        call = read_call(body, tools)
        return [call] if call else None
    pairs, whole = _glm_pairs(body[k:]) if k >= 0 else ([], True)
    if not whole:
        return None  # an argument left unclosed: not a call it finished
    params = {}
    for key, value in pairs:
        key = key.strip()
        params[key] = typed(value, _schema_of(tools, name, key))
    call = _call(name, params)
    return [call] if call else None


def read_glm(text: str, tools: list, ended: bool = True) -> tuple[str, list[dict], bool]:
    return _blocks(text, CALL_OPEN, CALL_CLOSE, lambda b: _glm_calls(b, tools), ended, _glm_whole)


PYTHON_TAG = "<|python_tag|>"


def read_llama3(text: str, tools: list, ended: bool = True) -> tuple[str, list[dict], bool]:
    """Llama 3's form: the whole answer is a call as JSON, {"name": ...,
    "parameters": {...}}. Read only when it is a call to a tool the chat
    offered. Its templates take one call a turn, so one is given: a second
    (joined by ";") would make the next chat one they refuse. Anything else,
    a call cut by the answer's length too, stays the answer's words: a cut
    answer of JSON cannot be told from a cut call."""
    s = text.strip()
    if s.startswith(PYTHON_TAG):
        s = s[len(PYTHON_TAG):].lstrip()
    if not s.startswith("{"):
        return text.strip(), [], False
    got = _json_at(s, 0)
    if got is None:
        return text.strip(), [], False
    obj, end = got
    args = _args_of(obj.get("parameters", obj.get("arguments", {}))) if isinstance(obj, dict) else None
    if not isinstance(obj, dict) or not _known(obj.get("name"), tools) or not isinstance(args, dict):
        return text.strip(), [], False
    call = _call(obj["name"], args)
    if call is None:
        return text.strip(), [], False
    # After it: more calls (on their own lines or after ";"), given up, or
    # words, kept beside the call.
    rest = s[end:].lstrip(" \t\r\n;")
    return ("" if rest.startswith("{") else rest.strip()), [call], False


# Mistral: [TOOL_CALLS] and a JSON list of calls (7B v0.3), or each call as
# [TOOL_CALLS]name[ARGS]{...} (Ministral 3, Mistral Small 4, Large 4; an id
# after [CALL_ID] in some). All three marks are special tokens.
TOOL_CALLS, ARGS, CALL_ID = "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"
MISTRAL_THINK = ("[THINK]", "[/THINK]")


def _mistral_part(part: str, tools: list):
    """(the calls one [TOOL_CALLS] mark begins, the words after them), or
    None when what follows the mark is no call."""
    p = part.lstrip()
    if p.startswith("["):
        got = _json_at(p, 0)
        if got is None or not isinstance(got[0], list) or not got[0]:
            return None
        found = []
        for c in got[0]:
            if not isinstance(c, dict) or not isinstance(c.get("name"), str) or not TOOL_NAME.fullmatch(c["name"]):
                return None
            call = _call(c["name"], _args_of(c.get("arguments", c.get("parameters", {}))))
            if call is None:
                return None
            found.append(call)
        return found, p[got[1]:]
    a = p.find(ARGS)
    if a < 0:
        return None
    name = p[:a].split(CALL_ID)[0].strip()
    got = _json_at(p, a + len(ARGS))
    if not TOOL_NAME.fullmatch(name) or got is None or not isinstance(got[0], dict):
        return None
    call = _call(name, got[0])
    return ([call], p[got[1]:]) if call else None


def read_mistral(text: str, tools: list, ended: bool = True) -> tuple[str, list[dict], bool]:
    i = text.find(TOOL_CALLS)
    if i < 0:
        return text.strip(), [], False
    words, calls = [text[:i]], []
    parts = text[i + len(TOOL_CALLS):].split(TOOL_CALLS)
    for n, part in enumerate(parts):
        got = _mistral_part(part, tools)
        if got is None:
            if n == len(parts) - 1 and not ended:
                # The last call, cut off where the answer's length ended it.
                return "".join(words).strip(), calls, True
            words.append(TOOL_CALLS + part)
            continue
        calls += got[0]
        words.append(got[1])
    return "".join(words).strip(), calls, False


# Gemma 4: <|tool_call>call:name{key:value,...}<tool_call|>, a string between
# <|"|> marks, other values as written (numbers, true, false, null, {...},
# [...]), keys bare. Its thinking: <|channel>thought ... <channel|>. All its
# marks are special tokens.
GEMMA_CALL_OPEN, GEMMA_CALL_CLOSE, GEMMA_QUOTE = "<|tool_call>", "<tool_call|>", '<|"|>'
GEMMA_THINK = ("<|channel>thought", "<channel|>")
_GEMMA_WORD = re.compile(r"[^,}\]\s]+")
_PY_NAMES = {"true": True, "True": True, "false": False, "False": False, "null": None, "None": None}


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
    word = m.group(0)
    v, ok = _json(word)
    if ok and _jsonable(v):
        return v, m.end()
    # Python's way of writing true, false and none, which a model may write.
    return (_PY_NAMES[word] if word in _PY_NAMES else word), m.end()


# How many more ends of a text are tried in one call of Gemma 4's (a quote
# mark further on than the first), all its values together: a call is read
# in time that grows with its text.
_GEMMA_ENDS = 64


def _gemma_values(s: str, i: int, left: list):
    """Each way to read the value Gemma 4 writes at s[i], as (it, where it
    ends): first the way _gemma_value reads it, then, for a text, each
    later end. A text stands between two quote marks, and a text that shows
    a call holds quote marks of its own: its end is the first quote mark
    from which the rest of the call still reads (_gemma_calls takes the
    first reading that reaches the call's end, where _gemma_value's does
    not). Gemma 4 E4B, asked for a file that shows a call, wrote one so,
    the shown call's marks its own tokens, and the answer came back with no
    call (Train your AI session 27, measured on a GPU). `left`: [how many
    more ends may be tried]."""
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    if s.startswith(GEMMA_QUOTE, i):
        start = i + len(GEMMA_QUOTE)
        j = s.find(GEMMA_QUOTE, start)
        while j >= 0:
            yield s[start:j], j + len(GEMMA_QUOTE)
            if left[0] <= 0:
                return
            left[0] -= 1
            j = s.find(GEMMA_QUOTE, j + len(GEMMA_QUOTE))
        return
    if i < n and s[i] in "{[":
        yield from _gemma_items(s, i + 1, s[i] == "{", None, left)
        return
    m = _GEMMA_WORD.match(s, i)
    if not m:
        return
    word = m.group(0)
    v, ok = _json(word)
    # Python's way of writing true, false and none, which a model may write.
    yield (v if ok and _jsonable(v) else _PY_NAMES[word] if word in _PY_NAMES else word), m.end()


def _gemma_items(s: str, i: int, whole: bool, held, left: list):
    """Each way to read the rest of an object (`whole`) or a list from
    s[i]. `held` is what it holds so far, a chain of (what came before, the
    key, the value), made into the object or the list only where it
    closes: no copy an item."""
    n = len(s)
    closer = "}" if whole else "]"
    while i < n and s[i].isspace():
        i += 1
    if i < n and s[i] == closer:
        items = []
        while held is not None:
            held, key, value = held
            items.append((key, value))
        items.reverse()
        if not whole:
            yield [v for _, v in items], i + 1
        elif _gemma_twice_whole(items):
            # (A key written twice: the later one, as every image read it,
            # where every value written for it holds Gemma 4's marks only as
            # whole calls it shows: a text cut at a quote mark of a call it
            # shows takes that call's keys for its own, and holds that call's
            # opening without its close.)
            yield dict(items), i + 1
        return
    if not whole:
        for value, e in _gemma_values(s, i, left):
            yield from _gemma_next(s, e, whole, (held, None, value), left)
        return
    if s.startswith(GEMMA_QUOTE, i):
        keys = _gemma_values(s, i, left)
    else:
        j = s.find(":", i)
        keys = [(s[i:j].strip(), j)] if j >= 0 else []
    for key, k in keys:
        while k < n and s[k].isspace():
            k += 1
        if k < n and s[k] == ":":
            for value, e in _gemma_values(s, k + 1, left):
                yield from _gemma_next(s, e, whole, (held, key, value), left)


def _gemma_twice_whole(items) -> bool:
    """Every value written for a key written more than once holds Gemma 4's
    marks only as whole calls it shows (_gemma_whole), the earlier ones as
    the kept one: an earlier value that shows a call, or holds quote marks
    in words, is a value (refused, the reading went on to one where a text
    swallowed the next key), and one cut inside a call it shows is not."""
    counts: dict = {}
    for k, _ in items:
        counts[k] = counts.get(k, 0) + 1
    return all(_gemma_whole(v) for k, v in items if counts[k] > 1)


def _gemma_next(s: str, i: int, whole: bool, held, left: list):
    """After an item: a comma and the items after it, or the close."""
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    if i < n and (s[i] == "," or s[i] == ("}" if whole else "]")):
        yield from _gemma_items(s, i + (s[i] == ","), whole, held, left)


def _gemma_calls(body: str, tools: list, level: int = 0, memo: dict | None = None) -> list[dict] | None:
    b = body.strip()
    if not b.startswith("call:"):
        return None
    k = b.find("{")
    name = (b[5:] if k < 0 else b[5:k]).strip()
    if not TOOL_NAME.fullmatch(name):
        return None
    if k < 0:
        call = _call(name, {})
        return [call] if call else None
    try:
        args, end = _gemma_value(b, k)
        if isinstance(args, dict) and not b[end:].strip():
            call = _call(name, args)
            return [call] if call else None
    except (ValueError, RecursionError):
        pass
    # Not a call with each text ended at its first quote mark, as every
    # image read one: a text may hold quote marks of its own.
    if b.count(GEMMA_QUOTE) < 4 or _AS_BEFORE.get() or _GEMMA_QUOTES_OFF.get():
        return None
    memo = {} if memo is None else memo
    try:
        for args, end in _gemma_values(b, k, [_GEMMA_ENDS]):
            if isinstance(args, dict) and not b[end:].strip() and _gemma_names(args) and _gemma_whole(args, 0, level, memo):
                call = _call(name, args)
                return [call] if call else None
    except RecursionError:
        pass
    return None


def _gemma_names(value, depth: int = 0) -> bool:
    """Every key of a value read with quote marks of a text's own is a name
    (letters, digits, _ . -): a call written wrong was read so with words
    for a key (a line before the first key, two commas)."""
    if depth > 100:
        return False
    if isinstance(value, dict):
        return all(isinstance(k, str) and TOOL_NAME.fullmatch(k) and _gemma_names(v, depth + 1) for k, v in value.items())
    if isinstance(value, list):
        return all(_gemma_names(v, depth + 1) for v in value)
    return True


def _gemma_whole(value, depth: int = 0, level: int = 0, memo: dict | None = None) -> bool:
    """Every text of a value holds Gemma 4's marks as a text that shows
    whole calls does (_gemma_shows). One cut at a quote mark inside the call
    it shows holds that call's opening without its close, and is no reading
    of the model's own call."""
    if isinstance(value, str):
        return _gemma_shows(value, level, {} if memo is None else memo)
    if depth > 100:
        return False
    if isinstance(value, dict):
        return all(_gemma_whole(k, depth + 1, level, memo) and _gemma_whole(v, depth + 1, level, memo) for k, v in value.items())
    if isinstance(value, list):
        return all(_gemma_whole(v, depth + 1, level, memo) for v in value)
    return True


_GEMMA_MARK = re.compile("|".join(re.escape(m) for m in (GEMMA_CALL_OPEN, GEMMA_CALL_CLOSE, GEMMA_QUOTE)))
_GEMMA_SHOWN_DEPTH = 4


def _gemma_shows(text: str, level: int, memo: dict) -> bool:
    """A text read with quote marks of its own holds them, and a call's
    marks, only inside whole calls it shows (the shape a GPU measured: a
    file that shows a call): each opening of a call closed by its own close,
    what stands between them read as a call where a quote mark stands there
    (four deep at most; an opening and a close words name, with no quote
    mark between them, are words), and no quote mark outside them. A quote
    mark in a text's own words is never one: a call written wrong (a comma,
    a colon or a key's value missing, junk between arguments, a list's
    comma missing) was read with one text running over the arguments after
    it, and no rule on what stands between two quote marks tells it apart."""
    depth, start = 0, -1
    for m in _GEMMA_MARK.finditer(text):
        mark = m.group(0)
        if mark == GEMMA_CALL_OPEN:
            if depth == 0:
                start = m.end()
            depth += 1
        elif mark == GEMMA_CALL_CLOSE:
            if depth == 0:
                return False
            depth -= 1
            if depth == 0:
                inner = text[start:m.start()]
                if GEMMA_QUOTE in inner:
                    if inner not in memo:
                        memo[inner] = level < _GEMMA_SHOWN_DEPTH and _gemma_calls(inner, [], level + 1, memo) is not None
                    if not memo[inner]:
                        return False
        elif depth == 0:
            return False
    return depth == 0


def read_gemma4(text: str, tools: list, ended: bool = True) -> tuple[str, list[dict], bool]:
    return _blocks(text, GEMMA_CALL_OPEN, GEMMA_CALL_CLOSE, lambda b: _gemma_calls(b, tools), ended)


# MiniMax M2: <minimax:tool_call>, then each call as <invoke name="...">
# with <parameter name="...">value</parameter> (a string as it is, any other
# value as JSON).
MINIMAX_OPEN, MINIMAX_CLOSE = "<minimax:tool_call>", "</minimax:tool_call>"


def _minimax_calls(body: str, tools: list) -> list[dict] | None:
    """Its calls, given only when every call and every argument opened was
    closed (one left unclosed would give a call without that argument)."""
    calls = []
    invokes, whole = _tagged(body, '<invoke name="', "</invoke>", ((MINIMAX_OPEN, MINIMAX_CLOSE),))
    if not whole:
        return None
    for name, inner in invokes:
        name = name.strip()
        pairs, whole = _tagged(inner, '<parameter name="', "</parameter>", ((MINIMAX_OPEN, MINIMAX_CLOSE), ('<invoke name="', "</invoke>")), runs_on=True)
        if not TOOL_NAME.fullmatch(name) or not whole:
            return None
        if not pairs and _only_words(inner):
            return None  # (words that name an opening and later a close: read_call)
        params = {key: typed(value, _schema_of(tools, name, key)) for key, value in pairs}
        call = _call(name, params)
        if call is None:
            return None
        calls.append(call)
    return calls or None


def _minimax_named(text: str, start: int) -> bool:
    """A group's opening that the next group's opening follows before any
    argument's opening or a group's close: words that name it (a group of
    words that name an invoke and its close, then the group the model
    wrote, was read as one group and the call in it dropped: Train your AI
    session 27's review)."""
    nxt = text.find(MINIMAX_OPEN, start)
    return nxt >= 0 and text.find('<parameter name="', start, nxt) < 0 and text.find(MINIMAX_CLOSE, start, nxt) < 0


def read_minimax(text: str, tools: list, ended: bool = True) -> tuple[str, list[dict], bool]:
    return _blocks(text, MINIMAX_OPEN, MINIMAX_CLOSE, lambda b: _minimax_calls(b, tools), ended, _minimax_whole, _minimax_named)


# MiniCPM5: <function name="...">, each argument <param name="...">value
# </param> (a string with <, & or a line in <![CDATA[...]]>; other values as
# Python writes them), </function>. Its "<function", "</function>", "<param"
# and "</param>" are special tokens; the space after a mark is read whether
# or not the tokenizer gives it back. A call begins only where `name="`
# follows "<function" ("#include <functional>" is words).
MINICPM_OPEN = re.compile(r'<function\s*name="')
_MINICPM_PARAM = re.compile(r'<param\s*name="')
_CDATA = ("<![CDATA[", "]]>")
# A value's section of text as it is: it opens at the value's start and
# ends at the first ]]> after it, the value's close right after that.
_CDATA_VALUE = re.compile(r'<param\s*name="[^"<>\n]*"><!\[CDATA\[')
# What "<" is put as inside such a section while an answer is read
# (_cdata_masked): the first character of Unicode's private use that the
# answer does not hold, never read as part of a mark.
_PRIVATE_USE = range(0xE000, 0xF900)


def _cdata_masked(text: str) -> tuple[str, str | None]:
    """(MiniCPM5's answer with every "<" inside a value's CDATA section put
    as a character the answer does not hold, that character), so that the
    marks a value holds as text (its template writes a string with <, & or
    a line so) cut no call, argument or thinking: a section that opens at
    a value's start, ends at the first ]]> after it with the value's close
    right after, and holds no opening of a call or of another section (a
    draft's section left open, then the call the model made, is read as
    before). (text, None) where it holds no such section. read_answer
    puts "<" back in what it reads."""
    if _CDATA[0] not in text:
        return text, None
    held = set(text)
    lt = next((c for c in map(chr, _PRIVATE_USE) if c not in held), None)
    if lt is None:
        return text, None
    ends, j = [], text.find(_CDATA[1])
    while j >= 0:
        ends.append(j)
        j = text.find(_CDATA[1], j + 1)
    out, pos = [], 0
    for m in _CDATA_VALUE.finditer(text):
        if m.start() < pos:
            continue
        a = m.end()
        k = bisect.bisect_left(ends, a)
        if k == len(ends):
            break
        b = ends[k]
        if not text.startswith("</param>", b + len(_CDATA[1])) or text.find(_CDATA[0], a, b) >= 0:
            continue
        inner = text[a:b]
        if "<" not in inner or MINICPM_OPEN.search(inner):
            continue
        out.append(text[pos:a])
        out.append(inner.replace("<", lt))
        pos = b
    if not out:
        return text, None
    out.append(text[pos:])
    return "".join(out), lt


def _cdata_unmasked(read: dict, lt: str) -> dict:
    """read_answer's answer with "<" put back where _cdata_masked hid it
    as `lt`: in the words, the thinking and each call's arguments (JSON
    text written with every character as it is)."""
    back = lambda s: s.replace(lt, "<") if isinstance(s, str) else s  # noqa: E731
    calls = [{**c, "function": {**c["function"], "arguments": back(c["function"]["arguments"])}} for c in read["tool_calls"]]
    return {**read, "content": back(read["content"]), "reasoning": back(read["reasoning"]), "tool_calls": calls}


def _minicpm_value(raw: str, schema: dict | None):
    if raw.startswith(_CDATA[0]) and raw.endswith(_CDATA[1]):
        return raw[len(_CDATA[0]):-len(_CDATA[1])]
    return _text_value(raw, schema)


def _minicpm_calls(body: str, tools: list) -> list[dict] | None:
    q = body.find('">')
    name = body[:q].strip() if q >= 0 else ""
    rest = body[q + 2:]
    pairs, whole = _tagged(rest, _MINICPM_PARAM, "</param>", ((MINICPM_OPEN, FUNCTION_CLOSE),), runs_on=True)
    # Every argument opened was closed, or no call.
    if not TOOL_NAME.fullmatch(name) or not whole:
        return None
    if not pairs and _only_words(rest):
        return None  # (words that name an opening and later a close: read_call)
    params = {key: _minicpm_value(value, _schema_of(tools, name, key)) for key, value in pairs}
    call = _call(name, params)
    return [call] if call else None


_MINICPM_MARK = re.compile(r'<function\s*name="|<param\s*name="|</param>|</function>')


def _minicpm_named(text: str, start: int) -> bool:
    """A call's opening that another call's opening follows, outside every
    argument's value, before a call's close: words that name it (words
    that name <function name="x">, and an argument's opening and close,
    were read as a call to x with the next call's arguments). An opening
    inside a value, or the call's close, comes first in a call the model
    wrote; a value's CDATA section holds no mark (_cdata_masked)."""
    depth = 0
    for m in _MINICPM_MARK.finditer(text, start):
        mark = m.group()
        if mark == "</function>":
            return False
        if mark == "</param>":
            depth = max(0, depth - 1)
        elif mark.startswith("<param"):
            depth += 1
        elif depth == 0:
            return True
    return False


def read_minicpm(text: str, tools: list, ended: bool = True) -> tuple[str, list[dict], bool]:
    return _blocks(text, MINICPM_OPEN, FUNCTION_CLOSE, lambda b: _minicpm_calls(b, tools), ended, _minicpm_whole, _minicpm_named)


# DeepSeek: <｜tool▁calls▁begin｜>, each call between <｜tool▁call▁begin｜> and
# <｜tool▁call▁end｜>, then <｜tool▁calls▁end｜>. Inside a call, V3.1 and V3.2
# Exp write the name, <｜tool▁sep｜> and the arguments as JSON; V3 0324, R1
# and R1 0528 write the call's type (function), <｜tool▁sep｜>, the name, a
# line, and the arguments as JSON inside ```json and ```. The bars are
# U+FF5C and the joints U+2581, as these tokenizers hold them. R1's template
# leaves the group's opening out of a chat's later turns of calls, so a call
# is read by its own two marks, and the group's marks beside calls that were
# read are no words.
DS_CALLS_OPEN, DS_CALLS_CLOSE = "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"
DS_CALL_OPEN, DS_CALL_CLOSE, DS_SEP = "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>", "<｜tool▁sep｜>"
_FENCE = "```"


def _deepseek_calls(body: str, tools: list) -> list[dict] | None:
    """The call between <｜tool▁call▁begin｜> and <｜tool▁call▁end｜>, in
    either of DeepSeek's two ways of writing one, or None. The name, the
    mark, the arguments as JSON (or nothing after the mark: no arguments);
    or the call's type, which is always function, the mark, the name, and
    on the lines after it the arguments, inside a fenced block when the
    model wrote one. Anything else between the marks is no call (a word
    after the mark is not a name: "wait", the mark, "later" called a tool
    named later)."""
    head, sep, rest = body.partition(DS_SEP)
    if not sep:
        return None
    head, rest = head.strip(), rest.strip()
    if (not rest or rest.startswith("{")) and (head != "function" or _known(head, tools)):
        # (The call's type alone before the mark names no tool, unless the
        # chat offers one named function.)
        name, text = head, rest
    elif head == "function" and rest and not rest.startswith("{"):
        name, _, text = rest.partition("\n")
        name, text = name.strip(), text.strip()
        if text.startswith(_FENCE):
            # The fence's own word (json, JSON, jsonc) ends its first line.
            text = text[len(_FENCE):]
            tag, line, after = text.partition("\n")
            if line and (not tag.strip() or tag.strip().isalnum()):
                text = after
            elif text[:4].lower() == "json":
                text = text[4:]
            text = text.rstrip()
            text = (text[:-len(_FENCE)] if text.endswith(_FENCE) else text).strip()
        elif not text and not _known(name, tools):
            # A name alone, and no tool of the chat's: not a call.
            return None
    else:
        return None
    if not TOOL_NAME.fullmatch(name):
        return None
    args, ok = _json(text) if text else ({}, True)
    if not ok or not isinstance(args, dict):
        return None
    call = _call(name, args)
    return [call] if call else None


def _cut_mark(words: str, marks: tuple) -> int:
    """How many characters at the end of `words` are the start of one of
    `marks`, cut off before its end (three characters or more: a tokenizer
    that holds a mark as ordinary text writes it piece by piece)."""
    best = 0
    for mark in marks:
        for k in range(min(len(mark) - 1, len(words)), 2, -1):
            if words.endswith(mark[:k]):
                best = max(best, k)
                break
    return best


def _qwens_first(text: str, tools: list) -> list | None:
    """Qwen's reading of a text (_qwen_read) where DeepSeek's reader reads
    it by Qwen's ways: a text that holds none of DeepSeek's own marks, as
    in every image before; and one whose first call is in one of Qwen's
    ways with every opening of DeepSeek's standing inside a value of a call
    read that way, a call whole by its own marks (_whole_values: a value
    that shows a call in DeepSeek's marks was read as the call the model
    made). None where it is read by DeepSeek's marks."""
    if DS_CALL_OPEN not in text:
        return _qwen_read(text, tools)
    first = _first_call(text)
    if first < 0 or first > text.find(DS_CALL_OPEN) or _AS_BEFORE.get():
        return None
    read = _qwen_read(text, tools)
    spans = _whole_values(text, read, _Pairs(text, FUNCTION_OPEN, FUNCTION_CLOSE))
    return read if spans and _inside(_Pairs(text, DS_CALL_OPEN, DS_CALL_CLOSE).opens, spans) else None


def _deepseek_stretches(text: str, tools: list):
    """How read_deepseek cuts (_stretches): by Qwen's ways where it reads
    by them, else an opening of DeepSeek's and the first close after it."""
    by_qwen = _qwens_first(text, tools)
    if by_qwen is not None:
        for i, end, _ in by_qwen:
            yield (i, -1, False) if end < 0 else (i, end, None)
        return
    # (Train your AI session 27's review: as read_deepseek cuts, to a call's own close where it reads to there)
    for i, end, _ in _block_cuts(text, DS_CALL_OPEN, DS_CALL_CLOSE, lambda b: _deepseek_calls(b, tools)):
        yield (i, -1, False) if end < 0 else (i, end, None)


def read_deepseek(text: str, tools: list, ended: bool = True) -> tuple[str, list[dict], bool]:
    """DeepSeek's calls by their own marks. In an answer that holds none of
    them, a call in one of Qwen's forms is read too, as these models'
    answers were read before DeepSeek's had a reader (R1 0528's distill is
    a Qwen3, whose tokenizer holds <tool_call>); words that only name
    Qwen's opening stay words."""
    by_qwen = _qwens_first(text, tools)
    if by_qwen is not None:
        words, calls, unfinished = read_calls(text, tools, ended, by_qwen)
        if calls or (unfinished and not ended):
            # (A call in Qwen's form, or one the answer's length cut off.)
            return words, calls, unfinished
        words, unfinished = text.strip(), False
    else:
        words, calls, unfinished = _blocks(text, DS_CALL_OPEN, DS_CALL_CLOSE, lambda b: _deepseek_calls(b, tools), ended)
        if calls:
            words = words.replace(DS_CALLS_OPEN, "").replace(DS_CALLS_CLOSE, "").strip()
    if not ended:
        # Cut off where the answer's length ended it, inside a mark: the
        # piece of the mark is no word of the answer. Before any call it is
        # a call's opening, cut; after the calls, the group's close.
        cut = len(DS_CALLS_OPEN) if words.endswith(DS_CALLS_OPEN) else _cut_mark(words, (DS_CALLS_OPEN, DS_CALL_OPEN, DS_CALLS_CLOSE))
        if cut:
            words, unfinished = words[:-cut].strip(), unfinished or not calls
    return words, calls, unfinished


# DeepSeek's DSML (V3.2, V4, V4.1): a group of calls between an opening and
# its close, <｜DSML｜function_calls> (V3.2), <｜DSML｜tool_calls> (V4) or
# <｜DSML｜ calls> (V4.1); each call <｜DSML｜invoke name="..."> ...
# </｜DSML｜invoke>; each argument <｜DSML｜parameter name="..."
# string="true|false">value</｜DSML｜parameter>, a string as it is
# (string="true"), any other value as JSON. V4.1 writes a space after
# ｜DSML｜, which is one token in these tokenizers; the bars are U+FF5C.
#
# A group is read tag by tag from its opening, as its maker's own reader
# reads one: an argument's value runs to its own close, so a value that
# holds the text of a call's or a group's close is still a value. Between
# tags only space may stand; anything else, and the opening was only named
# in the answer's words.
DSML = "｜DSML｜"
_DSML_GROUP = re.compile("<" + DSML + r"( ?)(function_calls|tool_calls|calls)>")
_DSML_OPENINGS = tuple("<" + DSML + word + ">" for word in ("function_calls", "tool_calls", " calls"))
_DSML_CUT = object()


class _Finds:
    """What a reader keeps of one text while it reads it from many
    openings, so each part of the text is read once however many openings
    reach it. `find`: str.find for a mark looked for again and again from
    places further on (the place found last answers every search that
    starts at or before it, so a mark that stands only at the text's end
    is looked for once). `dead`: the places from which a group was read on
    and turned out to be none (or cut), with what it turned out to be: a
    later opening whose reading reaches one of them ends the same way,
    without reading the run of whole tags after it again."""

    def __init__(self, text: str):
        self.text, self.last, self.dead, self.paired = text, {}, {}, {}

    def pairs(self, opening: str, closing: str) -> _Pairs:
        """Where an opening and its close stand in the text, each opening
        with its own close (_Pairs), found once for the text."""
        if (opening, closing) not in self.paired:
            self.paired[opening, closing] = _Pairs(self.text, opening, closing)
        return self.paired[opening, closing]

    def __call__(self, mark: str, pos: int) -> int:
        got = self.last.get(mark)
        if got is not None and got[0] <= pos and (got[1] < 0 or got[1] >= pos):
            return got[1]
        found = self.text.find(mark, pos)
        self.last[mark] = (pos, found)
        return found


def _dsml_group(text: str, pos: int, lead: str, word: str, tools: list, find: _Finds):
    """The group whose opening ends at `pos`, read to its close: (its
    calls, where it ends); (None, how far it was read) when it is no group
    (something other than a tag or space stands in it, or a call names no
    tool: its opening is words, and so is what was read of it);
    _DSML_CUT when the text ends inside it, inside one of its tags too.
    `lead` is what its tags begin with (<｜DSML｜, with V4.1's space or
    without), as its opening was written; `word` its opening's own word;
    `find` what is kept of the text (_Finds). Its values are cut out of the
    text and read only once its close is found: an opening that is no group
    costs no copy of what follows it."""
    invoke, invoke_close = lead + 'invoke name="', "</" + lead[1:] + "invoke>"
    param, param_close = lead + 'parameter name="', "</" + lead[1:] + "parameter>"
    close = "</" + lead[1:] + word + ">"
    found, n = [], len(text)
    # Where this reading stood between two tags: before a call or the
    # group's close ("g"), before an argument or the call's close ("a").
    # What follows from such a place does not depend on what was read
    # before it, but for the group's close itself.
    passed, dead = [], find.dead

    def ends(result):
        """No group (read as far as `result` says), or cut: so is every
        reading that reaches a place this one passed."""
        for place in passed:
            dead[place] = result
        return result

    def spaced(i: int) -> int:
        while i < n and text[i].isspace():
            i += 1
        return i

    def none(i: int, *tags: str):
        """No group, read up to `i`; cut, where the text ends at `i` or
        inside one of the tags that may stand there (the answer's length
        cut it off)."""
        rest = text[i:i + max(len(t) for t in tags)]
        return ends(_DSML_CUT if i + len(rest) >= n and any(t.startswith(rest) for t in tags) else (None, i))

    def head(start: int):
        """Where the opening tag whose name begins at `start` ends (its
        \">): a tag holds no second ｜DSML｜ mark, so one that does not end
        before the next mark is no tag ((None, start)), and one the text
        ends inside is cut (_DSML_CUT)."""
        nxt = find(DSML, start)
        end = text.find('">', start, n if nxt < 0 else nxt)
        return end if end >= 0 else (_DSML_CUT if nxt < 0 else (None, start))

    def read() -> list | None:
        """The calls found, their values read: None when one is no call."""
        calls = []
        for name, spans in found:
            args = {}
            for key, how, a, b in spans:
                raw = text[a:b]
                if how == "true":
                    args[key] = raw
                else:
                    # Any other value is JSON; one that is not is read by
                    # the type the tool names for it.
                    v, ok = _json(raw.strip()) if how else (None, False)
                    args[key] = v if ok and _jsonable(v) else typed(raw, _schema_of(tools, name, key))
            call = _call(name, args)
            if call is None:
                return None
            calls.append(call)
        return calls

    at = pos
    while True:
        place = (lead, word, "g", at)
        if place in dead:
            return ends(dead[place])
        pos = spaced(at)
        if text.startswith(close, pos):
            # (Whole, and no call: words to its close.)
            return (read() if found else None, pos + len(close))
        passed.append(place)
        if not text.startswith(invoke, pos):
            return none(pos, close, invoke)
        start = pos + len(invoke)
        end = head(start)
        if not isinstance(end, int):
            return ends(end)
        name = text[start:end].strip()
        if not TOOL_NAME.fullmatch(name):
            return ends((None, start))
        spans, at = [], end + 2
        while True:
            place = (lead, word, "a", at)
            if place in dead:
                return ends(dead[place])
            passed.append(place)
            pos = spaced(at)
            if not text.startswith(param, pos):
                break
            start = pos + len(param)
            gt = head(start)
            if not isinstance(gt, int):
                return ends(gt)
            # What stands in the tag after name=": the name, then the mark
            # of how its value is written (the maker's own reader takes
            # the name up to that mark), or the name alone.
            key, how = text[start:gt], None
            for mark in ("true", "false"):
                if key.endswith(f'" string="{mark}'):
                    key, how = key[:-len(f'" string="{mark}')], mark
                    break
            else:
                # No mark of how its value is written: read by the tool's
                # own type. (A quote there is some other mark: no call.)
                if '"' in key:
                    return ends((None, start))
            value_at = gt + 2
            # A value runs to its own close: one that shows a whole call
            # holds arguments of its own, each with its close (the first of
            # those ended the value, and the shown call was read as one the
            # model made). Else to the first close after it, as before.
            stop = find.pairs(param, param_close).own.get(pos, -1)
            if stop < value_at or not find.pairs(invoke, invoke_close).whole(value_at, stop):
                stop = find(param_close, value_at)
            if stop < 0:
                return ends(_DSML_CUT)
            spans.append((key, how, value_at, stop))
            at = stop + len(param_close)
        if not text.startswith(invoke_close, pos):
            return none(pos, invoke_close, param)
        found.append((name, spans))
        at = pos + len(invoke_close)


def _dsml_groups(text: str, tools: list):
    """Each opening of a group in a text, left to right: (where it starts,
    where the group ends, its calls), with its calls None and its end the
    opening's own where it is no group, and its end -1 where the text ends
    inside it (the last one). One pass: a group is read once, and what a
    reading that came to nothing found of the text is kept for the openings
    after it (_Finds: a mark at the text's end, a run of whole tags that
    ends in a word).

    What was read of an opening that is no group is words, the openings
    that stand in it too: a value that shows a group in the other word for
    one (function_calls inside tool_calls) ended the outer reading at that
    group's close, and the group it shows was then read as one the model
    made."""
    pos, find = 0, _Finds(text)
    while True:
        m = _DSML_GROUP.search(text, pos)
        if m is None:
            return
        got = _dsml_group(text, m.end(), "<" + DSML + m.group(1), m.group(2), tools, find)
        if got is _DSML_CUT:
            yield m.start(), -1, None
            return
        calls, upto = got
        if calls:
            yield m.start(), upto, calls
            pos = upto
        else:
            yield m.start(), m.end(), None
            pos = max(m.end(), upto)


def _dsml_stretches(text: str, tools: list):
    """How read_dsml cuts (_stretches): each group that reads as calls, a
    stretch the thinking's rule asks about like any other form's (a value
    runs to its own close, so a group a thinking only began, broken off
    inside a value, reads as one call with the real group after it: the
    close between them ends the thinking, and the real call is read); a
    group the text ends inside, an opening never closed."""
    for start, end, calls in _dsml_groups(text, tools):
        if end < 0:
            yield start, -1, False
        elif calls:
            yield start, end, None


def read_dsml(text: str, tools: list, ended: bool = True) -> tuple[str, list[dict], bool]:
    words, calls, unfinished, pos = [], [], False, 0
    for start, end, got in _dsml_groups(text, tools):
        if end < 0:
            # The answer's length cut the group off: a cut call. Where the
            # model stopped by itself, it is the answer's words.
            words.append(text[pos:start] if not ended else text[pos:])
            unfinished, pos = not ended, len(text)
            break
        if got:
            words.append(text[pos:start])
            calls.extend(got)
            pos = end
    words.append(text[pos:])
    said = "".join(words).strip()
    if not ended:
        # Cut off where the answer's length ended it, inside a group's
        # opening: the piece of the mark is no word of the answer.
        cut = _cut_mark(said, _DSML_OPENINGS)
        if cut:
            said, unfinished = said[:-cut].strip(), unfinished or not calls
    return said, calls, unfinished


def read_no_form(text: str, tools: list, ended: bool = True) -> tuple[str, list[dict], bool]:
    """Where no form was found for a model: Qwen's forms, read as they
    always were, and DeepSeek's where its own marks stand."""
    by_qwen = _qwens_first(text, tools)
    return read_deepseek(text, tools, ended) if by_qwen is None else read_calls(text, tools, ended, by_qwen)


# Python's call syntax: [name(key=value, ...), ...], inside
# <|tool_call_start|> and <|tool_call_end|> (LFM2.5) or as the whole answer
# (Llama 4, whose template writes every value as a string).
PY_OPEN, PY_CLOSE = "<|tool_call_start|>", "<|tool_call_end|>"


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


def _py_placeholders(source: str, tools: list) -> tuple[str, dict]:
    """The text with what Python cannot read as a call put as a name it
    can, and what each such name stands for: an offered tool's name that is
    no Python name or is a word Python keeps for itself (get-quote,
    wallet.send, import) where a call to it begins, and a word Python keeps
    as an argument's name (from, class), found by one pass that skips quoted
    texts (_py_scan), each put in only where that word stands."""
    back: dict = {}
    names = sorted({t["function"]["name"] for t in tools or [] if isinstance(t, dict) and isinstance(t.get("function"), dict)
                    and isinstance(t["function"].get("name"), str)
                    and (not t["function"]["name"].isidentifier() or keyword.iskeyword(t["function"]["name"]))}, key=len, reverse=True)
    for k, name in enumerate(names):
        stand = f"_agentgates_tool_{k}_"
        source, n = re.subn(r"([\[,]\s*)" + re.escape(name) + r"(?=\s*\()", lambda m, s=stand: m.group(1) + s, source)
        if n:
            back[stand] = name
    words, _ = _py_scan(source)
    if words:
        parts, pos = [], 0
        for at, word in words:
            if source[at:at + len(word)] != word:
                continue
            stand = f"_agentgates_word_{word}_"
            parts += [source[pos:at], stand]
            pos = at + len(word)
            back[stand] = word
        source = "".join(parts) + source[pos:]
    return source, back


def _unplaced(v, back: dict):
    """A value with any stand-in name in its texts put back."""
    if isinstance(v, str):
        for stand, name in back.items():
            v = v.replace(stand, name)
        return v
    if isinstance(v, list):
        return [_unplaced(x, back) for x in v]
    if isinstance(v, dict):
        return {_unplaced(k, back): _unplaced(x, back) for k, x in v.items()}
    return v


def _py_name(node) -> str | None:
    """A called name: a Python name, or names joined by dots."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _py_calls(source: str, tools: list) -> list[dict] | None:
    if len(source) > 200_000 or _deeper_than(source, 100):
        return None
    source, back = _py_placeholders(source.strip(), tools)
    try:
        node = ast.parse(source, filename=_ANSWER, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    if not isinstance(node, ast.List) or not node.elts:
        return None
    calls = []
    for c in node.elts:
        name = _py_name(c.func) if isinstance(c, ast.Call) and not c.args else None
        name = back.get(name, name)
        if not name or not TOOL_NAME.fullmatch(name) or name.startswith("_agentgates_"):
            return None
        params = {}
        for kw in c.keywords:
            if kw.arg is None:
                return None
            key = back.get(kw.arg, kw.arg)
            if key.startswith("_agentgates_"):
                return None
            try:
                v = _unplaced(_py_value(kw.value), back) if back else _py_value(kw.value)
            except (ValueError, RecursionError):
                return None
            # Llama 4's template writes every value as a string: read it by
            # its schema, an object or a list as Python writes them too.
            params[key] = _text_value(v, _schema_of(tools, name, key)) if isinstance(v, str) else v
        call = _call(name, params)
        if call is None:
            return None
        calls.append(call)
    return calls


def read_pythonic(text: str, tools: list, ended: bool = True) -> tuple[str, list[dict], bool]:
    if PY_OPEN in text:
        return _blocks(text, PY_OPEN, PY_CLOSE, lambda b: _py_calls(b, tools), ended)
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


def _harmony_answer(text: str, tools: list, opened: bool, ended: bool = True) -> dict:
    if H_MESSAGE not in text and H_CHANNEL not in text and H_START not in text:
        # None of its marks: the answer is words.
        return {"content": text.strip(), "tool_calls": [], "reasoning": None, "unfinished": False, "cut_in_thinking": False}
    thinking, words, calls, unfinished = [], [], [], False
    parts = [p for p in text.split(H_START) if p.strip()]
    for n, part in enumerate(parts):
        cut = n == len(parts) - 1 and not ended
        head, said, body = part.partition(H_MESSAGE)
        if not said:
            # A header with no message says nothing; the last one may have
            # been cut off before its message.
            unfinished = unfinished or cut
            continue
        body = body.split(H_END, 1)[0]
        to = _H_TO.search(head)
        channel = _H_CHANNEL.search(head)
        if to and to.group(1).startswith("functions.") and tools:
            name = to.group(1)[len("functions."):]
            args, ok = _json(body) if body.strip() else ({}, True)
            call = _call(name, args) if ok and TOOL_NAME.fullmatch(name) and isinstance(args, dict) else None
            if call:
                calls.append(call)
            elif cut and not ok:
                unfinished = True  # its arguments cut off where the answer stopped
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
    """One way models write their calls: its reader (`read(text, tools,
    ended)`), the marks to keep when the model's tokens are turned into text
    (special tokens, which that otherwise drops), its thinking's opening and
    close (None: the form reads its own), and where its calls begin (a call
    ends a thinking left open)."""

    def __init__(self, name: str, read, markers: tuple = (), think: tuple | None = (THINK_OPEN, THINK_CLOSE), opens: tuple = (), answer=None,
                 starts: tuple = (), blocks=None, stretches=None, lead: tuple = (), closes: tuple = (), values: tuple = (), cuts=None,
                 quotes: bool = False):
        self.name, self.read, self.markers, self.think, self.opens, self.answer = name, read, markers, think, opens, answer
        # `closes`: where its calls end, for the rule of where no thinking
        # is open (_close_outside_calls, with `opens`). `values`: the
        # opening and the close of an argument's value, each pair of them,
        # where a value holds its text as it is (_in_a_value, _Values);
        # none for a form whose values are JSON, which escapes what it
        # holds.
        # `quotes`: its values are quoted by its own syntax (Python's call
        # syntax), which escapes what they hold as JSON does.
        self.closes, self.values, self.quotes = closes, values, quotes
        # How its reader cuts its calls out of a text, for telling a
        # thinking's close inside a call from one that ends a thinking
        # (_thinking_close): `blocks`, the opening it looks for, the close
        # that ends it and what reads what is between (_block_cuts);
        # `stretches`, its own cutting (a form whose calls have no close);
        # `cuts`, its own cutting where its calls have a close and several
        # ways (Qwen's and DeepSeek's: _qwen_read); `starts`, what an
        # answer that is itself a call, or a value, begins with (a form
        # with no opening mark: _close_after_a_bracket); `lead`, marks it
        # writes before its first call that are no words.
        self.starts, self.blocks, self.stretches, self.lead, self.cuts = starts, blocks, stretches, lead, cuts


def _mistral_stretches(text: str, tools: list):
    """Each [TOOL_CALLS] mark's stretch, cut as read_mistral cuts: a call
    the mark begins, to the end of its JSON; a mark that begins none, to
    the next mark, its closes its own text (HELD)."""
    i = text.find(TOOL_CALLS)
    while i >= 0:
        start = i + len(TOOL_CALLS)
        nxt = text.find(TOOL_CALLS, start)
        part = text[start:] if nxt < 0 else text[start:nxt]
        got = _mistral_part(part, tools)
        if got is None:
            yield i, len(text) if nxt < 0 else nxt, HELD
        else:
            yield i, start + len(part) - len(got[1]), True
        i = nxt


_THINK_MARKS = (THINK_OPEN, THINK_CLOSE)
# A value in Qwen's function way. DeepSeek's form reads that way too; its
# own marks hold JSON, which escapes what it holds.
_QWEN_VALUES = (("<parameter=", PARAMETER_CLOSE),)
# In the order a model's call is tried: Qwen's first (the forms read before
# every other), the forms with their own marks, the bare ones last.
FORMS = {f.name: f for f in (
    Form("qwen", read_calls, (CALL_OPEN, CALL_CLOSE) + _THINK_MARKS, opens=(CALL_OPEN, FUNCTION_OPEN), cuts=_qwen_stretches,
         closes=(CALL_CLOSE, FUNCTION_CLOSE), values=_QWEN_VALUES),
    Form("glm", read_glm, (CALL_OPEN, CALL_CLOSE, ARG_KEY, ARG_KEY_CLOSE, ARG_VALUE, ARG_VALUE_CLOSE) + _THINK_MARKS, opens=(CALL_OPEN,),
         blocks=(CALL_OPEN, CALL_CLOSE, _glm_calls, _glm_whole), closes=(CALL_CLOSE,), values=((ARG_VALUE, ARG_VALUE_CLOSE),)),
    Form("mistral", read_mistral, (TOOL_CALLS, ARGS, CALL_ID) + MISTRAL_THINK, think=MISTRAL_THINK, opens=(TOOL_CALLS,), stretches=_mistral_stretches),
    Form("gemma4", read_gemma4, (GEMMA_CALL_OPEN, GEMMA_CALL_CLOSE, GEMMA_QUOTE, "<|channel>", "<channel|>"), think=GEMMA_THINK, opens=(GEMMA_CALL_OPEN,),
         blocks=(GEMMA_CALL_OPEN, GEMMA_CALL_CLOSE, _gemma_calls), closes=(GEMMA_CALL_CLOSE,)),
    Form("harmony", None, (H_START, H_END, H_MESSAGE, H_CHANNEL, H_CONSTRAIN), think=None, answer=_harmony_answer),
    Form("minimax", read_minimax, (MINIMAX_OPEN, MINIMAX_CLOSE) + _THINK_MARKS, opens=(MINIMAX_OPEN,), blocks=(MINIMAX_OPEN, MINIMAX_CLOSE, _minimax_calls, _minimax_whole, _minimax_named),
         closes=(MINIMAX_CLOSE,), values=(('<parameter name="', PARAMETER_CLOSE),)),
    Form("minicpm", read_minicpm, ("<function", FUNCTION_CLOSE, "<param", "</param>") + _THINK_MARKS, opens=('<function name="', '<functionname="'),
         blocks=(MINICPM_OPEN, FUNCTION_CLOSE, _minicpm_calls, _minicpm_whole, _minicpm_named), closes=(FUNCTION_CLOSE,), values=(("<param", "</param>"),)),
    Form("deepseek", read_deepseek, (DS_CALLS_OPEN, DS_CALLS_CLOSE, DS_CALL_OPEN, DS_CALL_CLOSE, DS_SEP, CALL_OPEN, CALL_CLOSE) + _THINK_MARKS,
         opens=(DS_CALLS_OPEN, DS_CALL_OPEN, CALL_OPEN, FUNCTION_OPEN), cuts=_deepseek_stretches, lead=(DS_CALLS_OPEN,),
         closes=(DS_CALL_CLOSE, CALL_CLOSE, FUNCTION_CLOSE), values=_QWEN_VALUES),
    Form("dsml", read_dsml, (DSML,) + _THINK_MARKS, opens=("<" + DSML,), stretches=_dsml_stretches,
         values=tuple(("<" + DSML + gap + 'parameter name="', "</" + DSML + gap + "parameter>") for gap in ("", " "))),
    Form("pythonic", read_pythonic, (PY_OPEN, PY_CLOSE) + _THINK_MARKS, opens=(PY_OPEN,), starts=("[",),
         blocks=(PY_OPEN, PY_CLOSE, _py_calls), closes=(PY_CLOSE,), quotes=True),
    Form("llama3", read_llama3, _THINK_MARKS, starts=("{", PYTHON_TAG)),
)}


# A model whose template writes no call a form reads (reader_for found
# none): Qwen's forms, as before, and DeepSeek's where its own marks stand
# (DeepSeek V3's and R1's distills' templates write no call, and a model on
# them may still write one the way DeepSeek's others do).
NO_FORM = Form("none", read_no_form, opens=(DS_CALLS_OPEN, DS_CALL_OPEN, CALL_OPEN, FUNCTION_OPEN), cuts=_deepseek_stretches, lead=(DS_CALLS_OPEN,),
               closes=(DS_CALL_CLOSE, CALL_CLOSE, FUNCTION_CLOSE), values=_QWEN_VALUES)


def read_answer(text: str, tools: list, opened: bool = False, form: str | None = "qwen", ended: bool = True, closed: bool = False) -> dict:
    """The model's written answer as an assistant message's parts, read in
    the form its chat template writes (reader_for finds it; Qwen's by
    default; None: no form was found, NO_FORM). `ended`: the model stopped
    by itself, not at the answer's length (a call left unclosed or unread is
    then words, not a cut call). `opened`, `closed`: the prompt ended with
    the thinking's opening, or with its close (split_thinking)."""
    f = NO_FORM if form is None else FORMS.get(form) or FORMS["qwen"]
    if f.answer is not None:
        return f.answer(text, tools, opened, ended)
    if f.name == "minicpm":
        # A value's CDATA section holds its text as it is: the marks in it
        # cut nothing (_cdata_masked).
        masked, lt = _cdata_masked(text)
        if lt is not None:
            return _cdata_unmasked(_read_answer(masked, tools, opened, f, ended, closed), lt)
    return _read_answer(text, tools, opened, f, ended, closed)


def _read_answer(text: str, tools: list, opened: bool, f, ended: bool, closed: bool) -> dict:
    held: list = []
    token_held = _CLOSE_HELD.set(held)
    try:
        thinking, rest, before = thinking_parts(text, opened, f, tools, closed)
    finally:
        _CLOSE_HELD.reset(token_held)
    # (_AS_BEFORE: a thinking nobody opened may stand in the words before
    # the first call.)
    first = _first_call(rest, f.opens) if tools and thinking is None and not opened and not closed and f.think[1] in rest else -1
    token = _AS_BEFORE.set((first > 0 and not _begins_with(f, rest, first)) or (bool(held) and thinking is not None))
    try:
        if _AS_BEFORE.get():
            # (Train your AI session 27's review: the thinking's rule read again as before, so it cuts the calls as the reader will)
            thinking, rest, before = thinking_parts(text, opened, f, tools, closed)
        content, calls, unfinished = f.read(rest, tools, ended) if tools else (rest.strip(), [], False)
    finally:
        _AS_BEFORE.reset(token)
    if before.strip():
        # Words the model wrote before a thinking it opened itself: its
        # words too, before those after the thinking (they were dropped).
        content = R.words_around(before, content)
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


def call_shape(tokenizer) -> bool:
    """Whether this tokenizer's chat template is given a call's arguments
    as JSON text (template_messages' text_args), found from the template
    itself. An object, as every template was given a call before, when it
    writes the probe call into the chat so, the arguments not as Python
    prints an object (a template that prints them as they come was written
    for text); else text, when it writes the call so. A template that
    writes the call neither way, or refuses both, keeps the object. Never
    raises."""
    for text_args in (False, True):
        try:
            text = tokenizer.apply_chat_template(template_messages(PROBE, text_args), tools=PROBE_TOOLS, add_generation_prompt=False,
                                                 tokenize=False, enable_thinking=False)
        except Exception:  # noqa: BLE001 - not how this template takes a call
            continue
        if isinstance(text, str) and PROBE_ARGS["note"] in text and "'margin_usd': 20.5" not in text:
            return text_args
    return False


def one_text_beside_calls(tokenizer, text_args: bool = False) -> bool:
    """Whether this tokenizer's chat template takes one text beside a
    turn's calls and refuses two (template_messages' one_text), found from
    the template itself: it refuses the probe call's turn written with a
    thinking and words both, and writes it with either alone. Never
    raises."""
    def written(**fields) -> bool:
        turn = {**PROBE[1], **fields}
        try:
            return isinstance(tokenizer.apply_chat_template(template_messages([PROBE[0], turn], text_args), tools=PROBE_TOOLS, add_generation_prompt=False,
                                                            tokenize=False, enable_thinking=False), str)
        except Exception:  # noqa: BLE001 - its refusal
            return False

    return not written(content="Wait.", reasoning_content="Funding is high.") and written(content="Wait.") and written(content="", reasoning_content="Funding is high.")


# How a chat template is asked to think (think_switch): under the two names
# every chat asked to think is written with, or by an effort it names.
BY_NAME, BY_EFFORT = "enable_thinking or thinking", "reasoning_effort"


def think_switch(tokenizer) -> str | None:
    """How this tokenizer's chat template is asked to think, found from the
    template itself with one user's turn written three ways.

    BY_NAME: the prompt of a chat asked under enable_thinking and thinking
    (both at once, as every chat asked to think is written) is another
    prompt than the one not asked: one of the two is its switch.

    BY_EFFORT: neither name changes its prompt, and it names an effort
    whose default is none and which it takes as high: written with nothing
    said, its prompt holds none exactly where, written with
    reasoning_effort "high", it holds high (Mistral Small 4's writes
    [MODEL_SETTINGS]{"reasoning_effort": "none"} before the first user's
    turn, and refuses any effort but none and high). Before, "thinking":
    true did nothing on it: a chat asked to think was written with none.

    None: no switch found. A template that names an effort another way is
    left as it writes it by default: GLM-5's (low and high, and max when
    nothing is said: "high" would lower it), gpt-oss's (medium), Qwen3.5's
    and on (low, medium, xhigh under enable_thinking: "high" stops it);
    each of the 36 templates read as text on 2026-12-18. So the effort is
    never said to a template that was not found to take it so. Never
    raises."""
    def prompt(**said):
        try:
            text = tokenizer.apply_chat_template(template_messages(PROBE[:1]), tools=None, add_generation_prompt=True, tokenize=False, **said)
        except Exception:  # noqa: BLE001 - not a name, or not a value, this template takes
            return None
        return text if isinstance(text, str) else None

    for _ in range(2):
        off = prompt(enable_thinking=False)
        asked = prompt(enable_thinking=True, thinking=True)
        high = prompt(enable_thinking=True, thinking=True, reasoning_effort="high") if asked == off else None
        # (A template may write the day into its prompt: one that changed
        # between two of these is written again.)
        if off == prompt(enable_thinking=False):
            break
    if off is None or asked is None:
        return None
    if asked != off:
        return BY_NAME
    if high is None or high == off:
        return None
    start = next((i for i, (a, b) in enumerate(zip(off, high)) if a != b), min(len(off), len(high)))
    end = next((i for i, (a, b) in enumerate(zip(reversed(off[start:]), reversed(high[start:]))) if a != b), min(len(off), len(high)) - start)
    return BY_EFFORT if (off[start:len(off) - end], high[start:len(high) - end]) == ("none", "high") else None


def template_render(tokenizer):
    """The chat as the serving process and the trainer write it with a
    tokenizer's own chat template (rows' render): its messages as this
    template reads them (template_messages, a call's arguments the way
    call_shape finds and a turn's two texts the way one_text_beside_calls
    finds, once, here), thinking off unless asked. What it found is kept on
    the function (text_args, one_text, think_switch).

    A chat asked to think is asked under both names templates give that
    switch: enable_thinking (Qwen's, GLM's, Gemma 4's and others') and
    thinking (DeepSeek V3.1's and V3.2 Exp's, the only two of the families
    read on 2026-12-18 that take it; before, "thinking": true did nothing
    on them); and with reasoning_effort "high" where the template is found
    to take its switch so (think_switch: Mistral Small 4's). A chat not
    asked to think is written exactly as before: enable_thinking false, and
    no other name."""
    text_args = call_shape(tokenizer)
    one_text = one_text_beside_calls(tokenizer, text_args)
    switch = think_switch(tokenizer)
    asked = {"thinking": True, **({"reasoning_effort": "high"} if switch == BY_EFFORT else {})}

    def render(messages, tools, add_generation_prompt: bool, thinking: bool = False) -> str:
        return tokenizer.apply_chat_template(template_messages(messages, text_args, one_text), tools=tools, add_generation_prompt=add_generation_prompt,
                                             tokenize=False, enable_thinking=thinking, **(asked if thinking else {}))

    render.text_args = text_args
    render.one_text = one_text
    render.think_switch = switch
    return render


# ── the chat templates the door carries ─────────────────────────────────────

# A model whose repository ships no chat template was served no chat and
# trained none. For these the door carries a template of its own, by the
# model type their config.json names: each written from its maker's own
# encoding script (in the model's repository), and held by the build, with
# the model's real tokenizer, to the maker's test input and expected text
# and to that script on the chats the door serves
# (tests/check_rows_served.py). A model that ships a template of its own
# keeps its own.
CARRIED = {"deepseek_v32": ("DeepSeek V3.2", "deepseek_v32.jinja"), "deepseek_v4": ("DeepSeek V4", "deepseek_v4.jinja")}
_TEMPLATES = Path(__file__).resolve().parent / "templates"


def carried_template(folder) -> tuple[str, str] | None:
    """(the model type, the door's chat template for it) for a model whose
    config.json, in `folder`, names a type the door carries one for; None
    for any other, and for a folder with no config. Never raises."""
    try:
        kind = json.loads(Path(folder, "config.json").read_text("utf-8")).get("model_type")
        return (kind, (_TEMPLATES / CARRIED[kind][1]).read_text("utf-8")) if isinstance(kind, str) and kind in CARRIED else None
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def own_or_carried(tokenizer, folder) -> str | None:
    """A tokenizer with no chat template gets the door's own, when the
    model whose config is in `folder` is of a type the door carries one
    for, and that type is returned. None for a tokenizer with a template
    of its own (it keeps it), and where the door carries none. The door's
    template is never kept beside a trained model: it is found again, by
    the model's type, each time the model is trained on or served."""
    if getattr(tokenizer, "chat_template", None):
        return None
    got = carried_template(folder)
    if got is None:
        return None
    tokenizer.chat_template = got[1]
    return got[0]


def carried_words(kind: str) -> str:
    """What the trainer and the serving processes say of a chat written by
    the door's own template."""
    label = CARRIED.get(kind, (kind,))[0]
    return (f"its repository ships no chat template: its chats are written by Agentgates' own template for {label}, "
            "written from the encoding script its maker ships with the model")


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

    def __init__(self, tokenizer, form: str | None, keep: set[int], special: set[int], words: str, tools_listed: bool | None = None):
        self.tokenizer, self.form, self.keep, self.special, self.words = tokenizer, form, keep, special, words
        # Whether its chat template writes a chat's tools into the prompt
        # (None: not found). DeepSeek's write none: such a model knows its
        # tools from its training and its system message alone.
        self.tools_listed = tools_listed
        if tools_listed is False:
            self.words += "; " + NO_TOOLS_SHOWN
        self._form = FORMS[form] if form else NO_FORM

    def text(self, ids: list[int]) -> str:
        return decode_kept(self.tokenizer, ids, self.keep, self.special)

    def opened(self, prompt: str) -> bool:
        """The chat template began the answer inside the model's thinking."""
        think = self._form.think
        return bool(think) and prompt.rstrip().endswith(think[0])

    def closed(self, prompt: str) -> bool:
        """The chat template ended the prompt with the thinking's close
        (thinking off on Qwen3's and DeepSeek V3.1's): the answer begins
        outside any thinking."""
        think = self._form.think
        return bool(think) and prompt.rstrip().endswith(think[1])

    def read(self, text: str, tools: list, opened: bool, ended: bool = True, closed: bool = False) -> dict:
        """read_answer's, never raising: an answer a reader fails on is
        given back as its words, the failure's kind in "error" (the serving
        process says it in its log; the model stays served)."""
        try:
            return read_answer(text, tools, opened, self.form, ended, closed)
        except Exception as err:  # noqa: BLE001 - one answer's text, given back
            return {"content": text.strip(), "tool_calls": [], "reasoning": None, "unfinished": False, "cut_in_thinking": False,
                    "error": type(err).__name__}


def _is_probe(read: dict) -> bool:
    calls = read["tool_calls"]
    if len(calls) != 1 or calls[0]["function"]["name"] != "open_position" or read["content"] or read["unfinished"]:
        return False
    v, ok = _json(calls[0]["function"]["arguments"])
    return ok and v == PROBE_ARGS


def reader_for(tokenizer, render, eos) -> Reader:
    """The reader of one model's answers, found from its own chat template
    (`render`, template_render's): the template writes a call as a model
    trained here learns to write it (rows.answer_of), its tokens up to where
    the serving process stops the model (`eos`) are turned back into text
    with each form's marks kept, and the first form whose reader reads that
    text back as the same call, and nothing else, is this model's. A
    template that writes no call, or one no form reads, keeps Qwen's forms,
    as before, and says so. Never raises."""
    try:
        reader = _reader_for(tokenizer, render, eos)
    except Exception as err:  # noqa: BLE001 - said, and Qwen's forms read
        reader = Reader(tokenizer, None, set(), set(), f"its calls could not be found from its chat template ({type(err).__name__}: {str(err)[:120]}), so they are read in Qwen's forms")
    try:
        # How this model's answers are read for a thinking between <think>
        # and </think>, kept on the writer as text_args is: True, by those
        # marks; "start", by marks of its own (Mistral's, Gemma 4's), and
        # by those only where an answer begins with <think>
        # (split_thinking); False, never (gpt-oss's channels).
        # rows.as_given_back reads an earlier answer of a row the way the
        # door gives it back.
        think = reader._form.think
        render.reads_think_tags = True if think == _THINK_MARKS else ("start" if think else False)
    except Exception:  # noqa: BLE001 - a writer that keeps nothing
        pass
    return reader


NO_TOOLS_SHOWN = "its chat template writes no list of a chat's tools into the prompt, so the model knows its tools from its training and its system message alone"


def lists_tools(render) -> bool | None:
    """Whether a chat template writes a chat's tools into the prompt: the
    same chat written with tools and with none differs. None when it writes
    neither."""
    try:
        return render(PROBE[:1], PROBE_TOOLS, True) != render(PROBE[:1], None, True)
    except Exception:  # noqa: BLE001 - not found
        return None


def _reader_for(tokenizer, render, eos) -> Reader:
    special = special_ids(tokenizer)
    listed = lists_tools(render)
    try:
        example = R.answer_of(PROBE[:1], PROBE[1:], PROBE_TOOLS, render)
        ids = answer_ids(tokenizer, example["prompt"], example["completion"], eos)
    except R.NoCalls:
        return Reader(tokenizer, None, set(), special, "its chat template writes no tool calls, so its calls are read in Qwen's forms", listed)
    except Exception as err:  # noqa: BLE001 - the template's own refusal, said
        return Reader(tokenizer, None, set(), special, f"its chat template does not write a call as the door gives it one ({str(err)[:160]}), so its calls are read in Qwen's forms", listed)
    if "open_position" not in example["completion"]:
        return Reader(tokenizer, None, set(), special, "its chat template writes no tool calls, so its calls are read in Qwen's forms", listed)
    for form in FORMS.values():
        keep = marker_ids(tokenizer, form.markers) & special
        try:
            think = form.think
            opened = bool(think) and example["prompt"].rstrip().endswith(think[0])
            closed = bool(think) and example["prompt"].rstrip().endswith(think[1])
            read = read_answer(decode_kept(tokenizer, ids, keep, special), PROBE_TOOLS, opened, form.name, True, closed)
        except Exception:  # noqa: BLE001 - not this form
            continue
        if _is_probe(read):
            return Reader(tokenizer, form.name, keep, special, f"its calls are read back in the form its chat template writes ({form.name})", listed)
    return Reader(tokenizer, None, set(), special, "its chat template writes calls in a form the door does not read, so they come back as words", listed)
