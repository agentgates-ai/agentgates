"""The rows each goal trains on, and the check the door runs on a file before
any GPU time is spent on it. The trainer reads the same rules.

imitate  learn to answer like the examples
         {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
         or {"prompt": "...", "completion": "..."} or {"text": "..."}
         A chat with tools, as an agent's turn is kept (OpenAI's shape):
         {"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."},
                       {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "open_position", "arguments": "{\"market\": \"BTC\"}"}}]},
                       {"role": "tool", "tool_call_id": "c1", "content": "opened"},
                       {"role": "assistant", "content": "Done."}],
          "tools": [{"type": "function", "function": {"name": "open_position", "description": "...", "parameters": {...}}}]}
         Each answer of the assistant is one example: the model reads the chat
         before it and the tools, written by its own chat template as when it
         is served, and learns to write that answer, its calls in the form its
         template writes them. Every row but "text" is a chat the same way: a
         "prompt" and a "completion" are the user's turn and the answer; the
         loss is on the answers alone. A "text" row trains as plain text.
prefer   learn which of two answers is better
         {"prompt": "...", "chosen": "...", "rejected": "..."}
         The prompt is the user's turn and each answer the assistant's,
         written by the model's own chat template as when it is served.
reward   learn by trying: the model answers, and each answer is scored by
         what that choice made
         {"prompt": "...", "outcomes": {"long": 1.8, "short": -2.1, "flat": 0}}
         The prompt is the user's turn, written by the model's own chat
         template as when it is served. The model ends its answer with a line
         "ANSWER: <label>"; the label's number is its score. An answer with no
         label it knows scores the lowest outcome minus one.

Thinking is off in every chat written for training, as the serving process
writes a chat unless it is asked to think. An answer that carries its
thinking (<think>...</think> before its words, or "reasoning_content") is
read after the chat written as one asked to think, and learned with its
thinking, written the way the model's own template or the model itself
writes one (_answer).
"""

from __future__ import annotations

import functools
import json
import math
import re
from pathlib import Path

GOALS = ("imitate", "prefer", "reward", "code")
ROLES = {"system", "user", "assistant", "tool"}
LABEL = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")
ANSWER = re.compile(r"ANSWER\s*[:=]\s*([A-Za-z0-9_.-]{1,32})", re.IGNORECASE)


# The longest prompt a reward row takes: eight answers to it are written at
# once, and their memory grows with the prompt.
REWARD_PROMPT_CHARS = 24_000


class RowError(ValueError):
    pass


class NoCalls(RowError):
    """A chat template wrote an answer the same with its tool calls and
    without them: it wrote none of them."""


# Chats with tools train one example at a time, none cut short (the job's
# defaults for them): other rows go in a job of their own.
MIXED = 'in one file, chats with tools go beside other "messages" rows only: a "prompt" and "completion" row or a "text" row goes in a file of its own'


def _chars(value) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, list):
        return sum(len(m.get("content", "")) for m in value if isinstance(m, dict) and isinstance(m.get("content"), str))
    return 0


def _messages_ok(value, need_assistant: bool) -> bool:
    if not isinstance(value, list) or not value:
        return False
    for m in value:
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            return False
    return not need_assistant or any(m["role"] == "assistant" for m in value)


# A chat with tools (imitate): the most tools a chat names, and a tool's name.
MAX_TOOLS = 128
TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
# The longest example a chat with tools makes, in tokens, when the job's
# settings name no max_length: longer ones are left out and said.
TOOL_ROW_TOKENS = 16_384
# A word no chat template changes: where an assistant's words begin.
_MARK = "AGENTGATESANSWERMARK"


def has_tools(row) -> bool:
    """A chat that carries tools: a list of them, a call of the assistant's,
    or a tool's answer."""
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        return False
    if row.get("tools"):
        return True
    return any(isinstance(m, dict) and (m.get("tool_calls") or m.get("role") == "tool") for m in row["messages"])


def _tools_problem(value) -> str | None:
    if not isinstance(value, list) or not value or len(value) > MAX_TOOLS:
        return f'"tools" must be a list of 1 to {MAX_TOOLS} tools'
    for t in value:
        f = t.get("function") if isinstance(t, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not TOOL_NAME.fullmatch(f["name"]):
            return 'each tool must be {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}'
        if "parameters" in f and not isinstance(f["parameters"], dict):
            return f'the tool {f["name"]}: "parameters" must be an object'
    return None


def _calls_problem(value) -> str | None:
    if not isinstance(value, list) or not value:
        return '"tool_calls" must be a list of calls'
    for c in value:
        f = c.get("function") if isinstance(c, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not TOOL_NAME.fullmatch(f["name"]):
            return 'each call must be {"function": {"name": "...", "arguments": {...}}}'
        args = f.get("arguments")
        if isinstance(args, str) and args.strip():
            try:
                args = json.loads(args)
            except ValueError:
                return f'the call {f["name"]}: "arguments" is not JSON'
        if args is not None and not isinstance(args, (dict, str)):
            return f'the call {f["name"]}: "arguments" must be an object'
    return None


def tool_chat_problem(row) -> str | None:
    """None when a chat with tools trains imitate, else what is wrong."""
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return '"messages" must be a list of {role, content}'
    if "tools" in row and row["tools"] is not None:
        problem = _tools_problem(row["tools"])
        if problem:
            return problem
    answers = 0
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            return '"messages" must be a list of {role, content}'
        calls = m.get("tool_calls")
        if calls is not None:
            if m["role"] != "assistant":
                return "only the assistant calls tools"
            problem = _calls_problem(calls)
            if problem:
                return problem
        content = m.get("content")
        if not isinstance(content, str) and not (content is None and calls):
            return "each message's content must be text (an assistant's may be null beside its calls)"
        if m["role"] == "assistant":
            if i == 0:
                return "a chat with tools begins with what the assistant read (a system or user message)"
            if calls or (content or "").strip():
                answers += 1
    return None if answers else "a chat needs at least one answer of the assistant (words or a call)"


def _answer_after(ctx: list, after: list, tools, render, n: int) -> tuple[str, str, str | None] | None:
    """(the prompt the template writes for the chat `ctx`, the answer begun;
    what it writes for the answer's messages `after` past that prompt; what
    it writes to begin an answer, when that is known), or None when it
    writes `ctx` another way once an answer follows it."""
    prompt = render(ctx, tools, True)
    full = render(ctx + after, tools, False)
    base = render(ctx, tools, False)
    begun = prompt[len(base):] if prompt.startswith(base) else None
    if full.startswith(prompt):
        # The chat with its answer holds the prompt (a template may end a
        # chat written without an answer begun with its end, as Phi 3.5's
        # does, so the chat before the answer is not always a part of it).
        return prompt, full[len(prompt):], begun
    if begun is None or not full.startswith(base):
        return None
    # The prompt ends with more than an answer's header (the empty thinking
    # a template writes when thinking is off): the model answers after it,
    # as when it is served.
    tail = full[len(base):]
    marked = render(ctx + [{"role": "assistant", "content": _MARK}], tools, False)
    at = marked.find(_MARK, len(base))
    header = marked[len(base):at] if at >= 0 and marked.startswith(base) else None
    if header and tail.startswith(header) and not begun.startswith(header):
        # A prompt that opens the thinking where a chat, once the answer is
        # written, holds the thinking closed before it: its close alone
        # (DeepSeek V3.1's and V3.2 Exp's, asked to think: the prompt ends
        # "<｜Assistant｜><think>" and the chat holds "<｜Assistant｜></think>"
        # before the answer), or an empty thinking (Nemotron 3's, for an
        # answer that carries none: "<think></think>"). The model answers
        # after the prompt, inside its thinking, and what the template
        # writes past its own close is the answer without its thinking.
        opened = begun.rstrip("\n")
        start = opened[:-len(THINK_OPEN)] if opened.endswith(THINK_OPEN) else None
        own = header[len(start):].strip() if start is not None and header.startswith(start) else ""
        if own.endswith(THINK_CLOSE) and own[:-len(THINK_CLOSE)].strip() in ("", THINK_OPEN):
            return prompt, tail[len(header):], begun
    if not header or not begun.startswith(header) or not tail.startswith(header):
        raise RowError(f"row {n}: this model's chat template begins an answer one way in a prompt and another way in a chat, so an answer cannot be told from what it read")
    return prompt, tail[len(header):], begun


THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def _thinking_of(m) -> str | None:
    """The thinking an answer carries: its "reasoning_content", or what its
    words hold before </think>; None when it carries none."""
    if not isinstance(m, dict) or m.get("role") != "assistant":
        return None
    if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip():
        return m["reasoning_content"]
    content = m.get("content")
    if isinstance(content, str) and THINK_CLOSE in content:
        inner = content.split(THINK_CLOSE)[0].split(THINK_OPEN)[-1]
        # An empty thinking is no thinking (the same answer without it).
        return inner if inner.strip() else None
    return None


def carries_thinking(messages) -> bool:
    return any(_thinking_of(m) is not None for m in messages)


_REASONING_PROBE = "AGENTGATESREASONINGPROBE"


@functools.lru_cache(maxsize=32)
def _writes_reasoning(render, calls: bool = False) -> bool:
    """Whether a template writes an answer's "reasoning_content" (Qwen3's,
    Qwen3.5's and on, GLM's); some of them read thinking from there alone.
    Asked with an answer of words, or (`calls`) with one that calls a tool:
    a template may write a message's reasoning only beside its calls (the
    older Gemma 4 template), and a thinking moved into such a turn's words
    was written after the call."""
    answer = {"role": "assistant", "content": "" if calls else "y", "reasoning_content": _REASONING_PROBE,
              **({"tool_calls": [_probe_call(_PROBE_ONE, 1)]} if calls else {})}
    try:
        text = render([{"role": "user", "content": "x"}, answer], _CALL_PROBE_TOOLS if calls else None, False, True)
    except Exception:  # noqa: BLE001 - a template that takes no thinking switch writes none
        return False
    return _REASONING_PROBE in text


@functools.lru_cache(maxsize=32)
def _opens_thinking(render) -> bool:
    """A template whose prompt opens the thinking whether a chat asks to
    think or not (DeepSeek R1's, its distills', QwQ's)."""
    try:
        return render([{"role": "user", "content": "x"}], None, True).rstrip().endswith(THINK_OPEN)
    except Exception:  # noqa: BLE001 - no writer, or one that refuses: none opened
        return False


def _without_empty_thinking(m: dict, render=None, hide: bool | str = True) -> dict:
    """An answer whose words open with an empty thinking, without it: the
    same answer as one that has none. `hide`: the word a close in its words
    is put as (_hidden_word; True for _CLOSE_HIDDEN), or False for none."""
    content = m.get("content")
    if m.get("role") != "assistant" or not isinstance(content, str) or THINK_CLOSE not in content or _thinking_of(m) is not None:
        return m
    if content.split(THINK_CLOSE)[0].strip() not in ("", THINK_OPEN):
        return m  # words before it: not an answer that opens with an empty thinking
    # (What follows an empty thinking is the answer's words, a close they
    # name too: it was read as a second thinking.)
    words = content.split(THINK_CLOSE, 1)[-1].lstrip("\n")
    if not hide:
        return {**m, "content": words}
    word = _CLOSE_HIDDEN if hide is True else hide
    apart = m.get("reasoning_content")
    if THINK_CLOSE in words and (apart is None or (isinstance(apart, str) and not apart.strip())) \
            and getattr(render, "reads_think_tags", True) in (True, "start") and render is not None and not _opens_thinking(render):
        # Train your AI session 27's review, its second pass: an empty "reasoning_content" ("" or
        # spaces, as some exports write one) is none here too, and goes:
        # kept, the empty thinking was not, and the door read "The mark" as
        # a thinking again (Llama 3's, Qwen3 Instruct 2507's); and a
        # template that reads the field (Qwen3's) would write it as well.
        m = {k: v for k, v in m.items() if k != "reasoning_content"}
        # Train your AI session 27's review: words that name a close keep the empty
        # thinking in front, as the README tells a row to write them: a
        # model whose template writes an answer's words as they are (Llama
        # 3's, Qwen3 Instruct 2507's, Granite 4.1's, Gemma 3's) learned the
        # words alone, and the door read what stood before their first
        # close as a thinking. A template that cuts an answer at a close
        # writes the same as without it; a prompt that opens the thinking
        # (QwQ's, R1's, GLM-5's, LFM2.5's) closes it itself.
        return {**m, "content": THINK_OPEN + THINK_CLOSE + words.replace(THINK_CLOSE, word)}
    return {**m, "content": words.replace(THINK_CLOSE, word)}


def _hidden_word(after: list) -> str | None:
    """The word a close in an answer's own words is put as for the template
    to write: _CLOSE_HIDDEN, else the first of it with a number after it
    that the answer's text does not hold (an answer that held the word lost
    the words before its last close on R1's templates: Train your AI
    session 27's review, left to session 29). None where it holds each one
    tried, or its text cannot be read."""
    text = _answer_text(after)
    if text is None:
        return None
    return next((w for w in (_CLOSE_HIDDEN + (str(k) if k else "") for k in range(64)) if w not in text), None)


def _answer_text(after: list) -> str | None:
    """An answer's own text as the template is given it (its words, its
    thinking, a call's arguments read as JSON), or None."""
    try:
        text = json.dumps(after, ensure_ascii=False, default=str)
        # Train your AI session 27's review, its second pass: a call's arguments as the template
        # is given them (toolcalls.template_messages reads their JSON
        # first): "AGENTGATES\\u0043LOSEHIDDEN" in the row's text is the
        # word itself to the template, and was put back as a close.
        for m in after:
            for c in (m.get("tool_calls") or []) if isinstance(m, dict) and isinstance(m.get("tool_calls"), list) else []:
                args = (c.get("function") or {}).get("arguments") if isinstance(c, dict) and isinstance(c.get("function"), dict) else None
                if isinstance(args, str):
                    try:
                        text += json.dumps(json.loads(args), ensure_ascii=False, default=str)
                    except (ValueError, RecursionError):
                        pass
        return text
    except (TypeError, ValueError, RecursionError):
        return None


# The text of a thinking's close in an answer's own words, as a word no row
# holds and no chat template changes: put for the template to write, and put
# back in what it wrote (_answer).
_CLOSE_HIDDEN = "AGENTGATESCLOSEHIDDEN"


def _thinking_once(m: dict) -> dict:
    """An answer that gives one thinking twice, in "reasoning_content" and
    again at the start of its words (some exports write both): the words
    without that copy. It was learned twice, one after the other. A
    thinking in the words that is another text than the field's is left:
    nothing says it is a copy."""
    content, apart = m.get("content"), m.get("reasoning_content")
    if m.get("role") != "assistant" or not isinstance(content, str) or not isinstance(apart, str) or not apart.strip():
        return m
    if not content.lstrip().startswith(THINK_OPEN) or THINK_CLOSE not in content:
        return m
    head, rest = content.split(THINK_CLOSE, 1)
    if head.split(THINK_OPEN, 1)[-1].strip() != apart.strip():
        return m
    return {**m, "content": rest.lstrip("\n")}


def _thinking_first(m: dict) -> dict:
    """An answer whose words stand before the thinking it opens itself
    ("Let me see. <think>...</think>I wait."): its thinking first, then
    all its words (words_around), the shape every template that writes an
    answer's thinking writes, and the one the door gives such an answer
    back in. The words before the opening were left out of the answer
    learned wherever a template writes the thinking itself or cuts an
    answer at a close."""
    m = _no_empty_thinking_after_words(m)
    content = m.get("content")
    if m.get("role") != "assistant" or not isinstance(content, str) or THINK_CLOSE not in content:
        return m
    if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip():
        return m
    head, rest = content.split(THINK_CLOSE, 1)
    lead, opening, inner = head.partition(THINK_OPEN)
    if not opening or not lead.strip() or not inner.strip():
        return m
    return {**m, "content": THINK_OPEN + inner + THINK_CLOSE + "\n\n" + words_around(lead, rest)}


def _no_empty_thinking_after_words(m: dict) -> dict:
    """an answer whose words stand before an empty
    thinking ("Sure.\\n<think>\\n\\n</think>\\n\\nThe answer is 4."): the
    words alone, an empty thinking being no thinking ("Sure.\\n\\nThe answer
    is 4."), for the answer learned (_thinking_first) and the one given back
    (as_given_back) alike. Kept as the row had it, a template that cuts an
    answer at its close (Qwen3's, GLM's, R1's) learned the words after it
    alone, and the door's reader of Mistral's and Gemma 4's (<think> only
    at an answer's start) gave the marks back as words, where as_given_back
    gave both words without them: the later prompt was another than the
    served one. One a close follows is left as the row has it."""
    content = m.get("content")
    if m.get("role") != "assistant" or not isinstance(content, str) or THINK_CLOSE not in content:
        return m
    if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip():
        return m
    head, rest = content.split(THINK_CLOSE, 1)
    lead, opening, inner = head.partition(THINK_OPEN)
    if not opening or not lead.strip() or inner.strip() or THINK_CLOSE in rest:
        return m  # (a close after it: the row as it is, as before)
    return {**m, "content": words_around(lead, rest)}


def _words_closes_hidden(m: dict, word: str = "") -> dict:
    """An answer whose own words, after its thinking, hold the text of a
    thinking's close (a file's words, a prompt about these marks): each
    such close put as _CLOSE_HIDDEN for the template to write. A template
    that cuts an answer at its last close (DeepSeek R1's, R1 0528's, R1's
    distills') wrote none of the words before it, and the answer was
    learned without them. The model itself writes its words whole, and the
    door reads them whole: the first close ends a thinking."""
    content = m.get("content")
    if m.get("role") != "assistant" or not isinstance(content, str) or THINK_CLOSE not in content:
        return m
    if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip():
        head, words = "", content
    else:
        at = content.index(THINK_CLOSE) + len(THINK_CLOSE)
        head, words = content[:at], content[at:]
    return {**m, "content": head + words.replace(THINK_CLOSE, word or _CLOSE_HIDDEN)} if THINK_CLOSE in words else m


def _reasoning_into_words(m: dict) -> dict:
    """An answer's "reasoning_content" written into its words, <think> and
    all, for a template that writes no reasoning_content (it would drop it):
    the door reads such words as the answer's thinking."""
    r = m.get("reasoning_content")
    if m.get("role") != "assistant" or not isinstance(r, str) or not r.strip():
        return m
    out = {k: v for k, v in m.items() if k != "reasoning_content"}
    out["content"] = THINK_OPEN + "\n" + r.strip("\n") + "\n" + THINK_CLOSE + "\n\n" + (m.get("content") or "")
    return out


def _reasoning_apart(m: dict) -> dict:
    """An answer whose words hold its thinking, the thinking moved to
    "reasoning_content" (the words after its close its content: the first
    close ends a thinking, and a later one is the answer's own words, which
    were lost up to the last)."""
    content, apart = m.get("content"), m.get("reasoning_content")
    # (An empty "reasoning_content" is none, as _thinking_of has it: the
    # thinking is then the words'.)
    if m.get("role") != "assistant" or (isinstance(apart, str) and apart.strip()) or not isinstance(content, str) or THINK_CLOSE not in content:
        return m
    return {**m, "reasoning_content": content.split(THINK_CLOSE)[0].split(THINK_OPEN)[-1].strip("\n"),
            "content": content.split(THINK_CLOSE, 1)[1].lstrip("\n")}


def words_around(before: str, after: str) -> str:
    """An answer's words where some stand before its thinking and some
    after it: both, a blank line between them. The door's reader gives an
    answer's words back so (toolcalls.read_answer), and an earlier answer
    of a row is read the same way (as_given_back)."""
    return "\n\n".join(part for part in (before.strip(), after.strip()) if part)


def as_given_back(m, render=None):
    """An earlier answer as the door itself gives one back, and as its
    caller sends it on in the next chat: its words in "content", without
    the space around them, its thinking apart in "reasoning_content". A
    row may hold an answer's thinking in its words; a template that writes
    an earlier answer's words as they are (the door's own for DeepSeek V3.2
    and V4, Llama 3's, Mistral's) then wrote that thinking into every later
    answer's prompt, where the serving process is given none.

    Cut as the door's reader cuts the answer the model learned for it
    (_answer; toolcalls._split): the thinking between the opening and its
    first close, the words all that follows that close, and before them
    the words that stand before the answer's own opening (words_around:
    such an answer is learned with its thinking first, _thinking_first);
    an empty thinking is none; an opening with no close is a thinking to
    the answer's end, and no words (the answer's words, on a prompt that
    itself opens the thinking). A thinking given twice, in
    "reasoning_content" and again at the start of the words, is given once
    (_thinking_once).

    How the model's answers are read is on its writer
    (`render.reads_think_tags`, set by toolcalls.reader_for: True; "start"
    for marks of its own, Mistral's and Gemma 4's, which read <think> where
    an answer begins with it, as every answer that carries a thinking is
    learned; False for gpt-oss's channels). Where it is False, an answer is
    cut only if it begins with <think> or the model's template writes an
    answer's thinking itself (it then learned that answer with its
    thinking apart); any other is left as the row has it, as such a model
    learned it and as the door gives it back."""
    if not isinstance(m, dict) or m.get("role") != "assistant":
        return m
    # Train your AI session 27's review: an empty thinking after words read as the
    # answer was learned (_no_empty_thinking_after_words).
    m = _no_empty_thinking_after_words(_thinking_once(m))
    content, apart = m.get("content"), m.get("reasoning_content")
    if not isinstance(content, str):
        return m
    reads = getattr(render, "reads_think_tags", True)
    leads = content.lstrip().startswith(THINK_OPEN)
    given = isinstance(apart, str) and bool(apart.strip())
    words, thinking = content.strip(), None
    if not given and THINK_CLOSE in content:
        head, rest = content.split(THINK_CLOSE, 1)
        lead, opening, inner = head.partition(THINK_OPEN)
        if leads or reads in (True, "start") or _writes_reasoning(render, bool(m.get("tool_calls"))):
            words, thinking = words_around(lead if opening else "", rest), (inner if opening else head).strip()
    elif not given and leads and reads in (True, "start"):
        # An opening never closed: its thinking, to the end. Not on a
        # prompt that itself opens the thinking (DeepSeek R1's, its
        # distills', QwQ's): there the row's opening is the prompt's, the
        # answer was learned after an empty thinking, and the door gives
        # its words back.
        rest = content.lstrip()[len(THINK_OPEN):].strip()
        words, thinking = (rest, "") if _opens_thinking(render) else ("", rest)
    if thinking is None:
        return m if words == content else {**m, "content": words}
    # (An empty "reasoning_content" beside a thinking in the words is none:
    # a template that reads the field took the words, thinking and all.)
    out = {**{k: v for k, v in m.items() if k != "reasoning_content"}, "content": words}
    if thinking:
        out["reasoning_content"] = thinking
    return out


_THOUGHT_PROBE, _SAID_PROBE, _ARGS_PROBE = "AGENTGATESTHOUGHTPROBE", "AGENTGATESSAIDPROBE", "AGENTGATESARGSPROBE"


def _says_close(after: list) -> bool:
    """The answer's own words, or a call's arguments, hold the text of a
    thinking's close (a file's words, a prompt about these marks)."""
    for m in after:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, str) and THINK_CLOSE in (content.split(THINK_CLOSE, 1)[1] if _thinking_of(m) is not None and not isinstance(m.get("reasoning_content"), str) else content):
            return True
        for c in m.get("tool_calls") or []:
            args = (c.get("function") or {}).get("arguments") if isinstance(c, dict) else None
            try:
                if THINK_CLOSE in (args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)):
                    return True
            except (TypeError, ValueError, RecursionError):
                return True
    return False


def _stand_in(after: list) -> list:
    """The answer's messages with what the row itself says put as words no
    row holds: its thinking one word, its own words another, each call's
    arguments a third. What a template writes for them is the template's
    own: whether it writes an answer's thinking, and whether it closes the
    thinking before the answer (a close in the row's own words or in a
    call's arguments says nothing of either)."""
    out = []
    for m in after:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            out.append(m)
            continue
        item = dict(m)
        content = m.get("content")
        apart = isinstance(m.get("reasoning_content"), str) and bool(m["reasoning_content"].strip())
        if apart:
            item["reasoning_content"] = _THOUGHT_PROBE
        if isinstance(content, str):
            head, words = "", content
            if not apart and _thinking_of(m) is not None:
                head, words = THINK_OPEN + "\n" + _THOUGHT_PROBE + "\n" + THINK_CLOSE + "\n\n", content.split(THINK_CLOSE, 1)[1]
            item["content"] = head + (_SAID_PROBE if words.strip() else "")
        if m.get("tool_calls"):
            item["tool_calls"] = [{**c, "function": {**(c.get("function") or {}), "arguments": {_ARGS_PROBE: _ARGS_PROBE}}} if isinstance(c, dict) else c
                                  for c in m["tool_calls"]]
        out.append(item)
    return out


def _answer(before: list, after: list, tools, render, n: int, thinking: bool | None = None) -> dict:
    """What the model reads before an answer and what it writes, both by its
    own chat template, as the serving process writes the chat: {"prompt":
    the chat `before` (the answer begun), "completion": what the template
    writes for the answer's messages `after` past that point}. Thinking is
    off, as the serving process writes a chat unless asked; an answer that
    carries its thinking (or `thinking` true) is read after the chat written
    as one asked to think ("thinking": true when it is served).

    A template that writes an answer's thinking writes it its own way. One
    that writes none, where its prompt opens the thinking (QwQ's, DeepSeek
    R1's distills'; DeepSeek V3.1's and V3.2 Exp's asked to think): the
    answer comes after the thinking closes, the row's own thinking inside,
    as these models write one; the model would otherwise learn to answer
    inside its thinking. One that cuts an answer's thinking out and whose
    prompt opens none (DeepSeek R1 0528's, a model that itself writes
    <think>, its thinking, </think> and its answer; a turn of calls on a
    template that writes none of that turn's words): the row's thinking
    goes back in front of the answer between <think> and </think>; the
    example is marked ("thinking_in_front"), so the trainer says so.
    Before, such a row trained without its thinking. One that writes an
    answer's words as they are, where the row's thinking stands in its
    words with a close and no opening (as a model whose prompt opens the
    thinking writes one) and the prompt opens none: the opening goes in
    front, so the answer is read back as a thinking and words by every
    reader that reads those marks (Ministral 3's and Mistral 7B v0.3's
    read them only where an answer begins with <think>, and gave such an
    answer back whole as words); marked ("thinking_opened").

    The row's own words are learned whole: a close of a thinking they name
    after the answer's thinking is hidden from the template and put back in
    what it wrote (_words_closes_hidden), words that stand before the
    thinking's opening are learned after it (_thinking_first), and one
    thinking given twice is learned once (_thinking_once).

    The chat before the answer is read as its caller sends it when the
    model is served: each earlier answer's thinking apart from its words
    (as_given_back)."""
    before = [as_given_back(m, render) for m in before]
    hidden = _hidden_word(after)
    if hidden is None:
        after = [_thinking_first(_thinking_once(_without_empty_thinking(m, render, False))) if isinstance(m, dict) else m for m in after]
    else:
        after = [_words_closes_hidden(_thinking_first(_thinking_once(_without_empty_thinking(m, render, hidden))), hidden) if isinstance(m, dict) else m for m in after]
    if thinking is None:
        thinking = carries_thinking(after)
    # The answers whose thinking stays in their words, with no opening
    # before it (the row's own text, for a template that writes it as it
    # is).
    unopened = []
    if thinking:
        # Its thinking where the template reads it: in reasoning_content for
        # a template that writes it (Qwen3.5 and on read none from an
        # answer's words), else in its words (it would drop the field).
        apart = [_writes_reasoning(render, bool(isinstance(m, dict) and m.get("tool_calls"))) for m in after]
        unopened = [not a and isinstance(m, dict) and not (isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip()) and _thinking_of(m) is not None
                    and THINK_OPEN not in m["content"].split(THINK_CLOSE)[0] for m, a in zip(after, apart)]
        after = [_reasoning_apart(m) if a else _reasoning_into_words(m) for m, a in zip(after, apart)]
    write = (lambda m, t, g: render(m, t, g, True)) if thinking else render
    example = _written(before, after, tools, write, n)
    unwritten = _calls_unwritten(before, after, tools, write, render, n, example["completion"])
    if unwritten:
        raise (NoCalls if unwritten == NO_CALLS else RowError)(f"row {n}: {unwritten}")
    prompt, answer = example["prompt"], example["completion"]
    opens = prompt.rstrip().endswith(THINK_OPEN)
    if opens and answer.lstrip().startswith(THINK_OPEN):
        # The answer opens the thinking the prompt has opened already.
        answer = answer.lstrip()[len(THINK_OPEN):].lstrip("\n")
    inner = next((t for t in (_thinking_of(m) for m in after) if t is not None), None)
    # What of the answer is the template's own writing: the row's thinking
    # (`thought`), and a thinking's close before the answer (`closed`). The
    # answer's own text says it where the row's words and calls hold no
    # close; else the template is asked with stand-ins for what the row says.
    thought, closed = False, THINK_CLOSE in answer
    if inner is not None or (opens and closed and _says_close(after)):
        try:
            stood = _written(before, _stand_in(after), tools, write, n)["completion"]
            thought, closed = _THOUGHT_PROBE in stood, THINK_CLOSE in stood
        except Exception:  # noqa: BLE001 - a template that refuses the stand-ins: read from the answer itself
            line = next((l.strip() for l in (inner or "").splitlines() if l.strip()), "")
            own = sum(str(m.get("content") or "").split(THINK_CLOSE)[-1].count(line) for m in after if isinstance(m, dict)) if line else 0
            thought = bool(line) and answer.count(line) > own
    out = {"prompt": prompt}
    text = (inner or "").strip("\n")
    if opens and not closed and not thought:
        # The prompt opened the thinking and the template closes none: the
        # row's thinking, or nothing, and then the close.
        if prompt.endswith(THINK_OPEN + "\n"):
            answer = (text + "\n" if text else "\n") + THINK_CLOSE + "\n\n" + answer.lstrip("\n")
        else:
            # (What followed the row's own close begins with its lines.)
            answer = text + THINK_CLOSE + (answer.lstrip("\n") if text else answer)
    elif inner is not None and not thought and not opens and not closed:
        answer = THINK_OPEN + "\n" + text + "\n" + THINK_CLOSE + "\n\n" + answer.lstrip("\n")
        out["thinking_in_front"] = True
    elif inner is not None and not thought:
        # A template that writes a thinking of its own where the row has
        # one (none of the families read does): the example holds the
        # answer without the row's thinking. Marked, so the trainer says so.
        out["thinking_unwritten"] = True
    elif unopened and unopened[0] and thought and not opens and getattr(render, "reads_think_tags", True) in (True, "start") \
            and answer.lstrip().startswith(after[0]["content"].lstrip().split(THINK_CLOSE)[0] + THINK_CLOSE):
        # The template wrote the row's thinking and its close as the row
        # has them, with no opening: the opening goes in front.
        answer = THINK_OPEN + answer.lstrip()
        out["thinking_opened"] = True
    out["completion"] = answer if hidden is None else answer.replace(hidden, THINK_CLOSE)
    return out


NO_CALLS = "this model's chat template writes none of this answer's tool calls (it writes the answer the same whatever they say), so the model cannot learn them from it"
NOT_EVERY_CALL = "this model's chat template does not write every tool call of this answer (it writes the answer the same whatever one of them says), so the model cannot learn them all from it"


# Calls no row holds: what a template makes of them, written once, says
# which turns of calls it is known to write.
_PROBE_ONE, _PROBE_TWO, _PROBE_WORDS = "AGENTGATESCALLPROBE", "AGENTGATESSECONDPROBE", "AGENTGATESWORDSPROBE"
_CALL_PROBE_TOOLS = [{"type": "function", "function": {"name": "agentgates_probe", "description": "A probe.",
                                                       "parameters": {"type": "object", "properties": {"word": {"type": "string"}}}}}]


def _probe_call(word: str, n: int) -> dict:
    return {"id": f"call0000{n}", "type": "function", "function": {"name": "agentgates_probe", "arguments": {"word": word}}}


@functools.lru_cache(maxsize=16)
def _calls_a_template_writes(render) -> tuple[bool, bool, bool]:
    """What a template is known to write of an assistant's calls, from three
    turns written once: (a turn of one call with no words, both calls of a
    turn of two, a call beside the turn's words). Each is true only when
    the call's own word stands in the chat it wrote; false when it does
    not, and when the template refuses the turn (not known)."""
    def writes(turn: dict, *words: str) -> bool:
        try:
            text = render([{"role": "user", "content": "probe"}, {"role": "assistant", **turn}], _CALL_PROBE_TOOLS, False)
        except Exception:  # noqa: BLE001 - not known
            return False
        return isinstance(text, str) and all(w in text for w in words)

    return (writes({"content": None, "tool_calls": [_probe_call(_PROBE_ONE, 1)]}, _PROBE_ONE),
            writes({"content": None, "tool_calls": [_probe_call(_PROBE_ONE, 1), _probe_call(_PROBE_TWO, 2)]}, _PROBE_ONE, _PROBE_TWO),
            writes({"content": _PROBE_WORDS, "tool_calls": [_probe_call(_PROBE_ONE, 1)]}, _PROBE_ONE, _PROBE_WORDS))


def _known_written(after: list, tools, write, render) -> bool:
    """An answer of a shape this template is known to write whole, so it
    need not be written again to know: one message of the assistant, in a
    chat that offers tools, written with thinking off; one call, or several
    with no words beside them."""
    if write is not render or not tools or len(after) != 1 or not isinstance(after[0], dict):
        return False
    calls = len(after[0].get("tool_calls") or [])
    # (As the template is handed it: a content of one space is words to it.)
    words = bool(after[0].get("content"))
    one, two, beside = _calls_a_template_writes(render)
    if words:
        return beside and calls == 1
    return one and (calls == 1 or two)


def _calls_unwritten(before: list, after: list, tools, write, render, n: int, completion: str) -> str | None:
    """What a template leaves out of an answer's tool calls, in words, or
    None when it writes them. A call is written when the answer reads
    another way once the call's arguments are others. NO_CALLS: the answer
    reads the same whatever its calls say (a template that takes no tools,
    as Phi 3.5's and Gemma 3's; DeepSeek V3's and R1's distills', which
    write calls only beside a content that is null, a field transformers
    drops): trained so, the model would learn to answer with nothing, or
    with its words alone, where the row calls a tool. NOT_EVERY_CALL: the
    first call is written and the last is not (gpt-oss's writes a turn's
    first call alone): the model would learn to make fewer calls than the
    row.

    The answer is written again only where that is needed to know: not for
    a turn of a shape the template is known to write whole
    (_known_written), as nearly every answer of every family that takes
    tools is."""
    at = [(i, k) for i, m in enumerate(after) if isinstance(m, dict) for k in range(len(m.get("tool_calls") or []))]
    if not at:
        return None
    if _known_written(after, tools, write, render):
        return None

    def written(which: tuple[int, int]) -> bool:
        i, k = which
        calls = list(after[i]["tool_calls"])
        call = dict(calls[k]) if isinstance(calls[k], dict) else {}
        call["function"] = {**(call.get("function") or {}), "arguments": {_PROBE_ONE: _PROBE_ONE}}
        calls[k] = call
        other = [{**m, "tool_calls": calls} if j == i else m for j, m in enumerate(after)]
        try:
            return _written(before, other, tools, write, n)["completion"] != completion
        except Exception:  # noqa: BLE001 - it refuses the call changed so: it reads it
            return True

    if written(at[0]):
        return None if len(at) == 1 or written(at[-1]) else NOT_EVERY_CALL
    return NO_CALLS if len(at) == 1 or not written(at[-1]) else NOT_EVERY_CALL


def answer_of(before: list, after: list, tools, render) -> dict:
    """What a model trained here reads before the messages `after` and
    learns to write for them ({"prompt", "completion"}, as _answer writes
    every example): the serving process reads a model's calls in the form
    this text has (toolcalls.reader_for)."""
    return _answer(before, after, tools, render, 0)


def _written(before: list, after: list, tools, render, n: int) -> dict:
    """_answer's text as the template writes it. A template that writes the
    system message into the last user turn alone (Mistral 7B v0.3's) writes
    `before` another way once an answer follows it: the answer is then the
    one it writes after the same turns without the system message, the
    prompt still the served one. RowError when a template does not write an
    answer where its own prompt ends."""
    got = _answer_after(before, after, tools, render, n)
    if got is not None:
        return {"prompt": got[0], "completion": got[1].rstrip()}
    plain = [m for m in before if m.get("role") != "system"]
    if plain and len(plain) < len(before):
        try:
            got = _answer_after(plain, after, tools, render, n)
        except RowError:
            raise
        except Exception:  # noqa: BLE001 - a template that refuses the chat without its system message: words below
            got = None
        prompt = render(before, tools, True)
        if got is not None and got[2] is not None and prompt.endswith(got[2]):
            return {"prompt": prompt, "completion": got[1].rstrip()}
    raise RowError(f"row {n}: this model's chat template does not write the same chat the same way twice, so an answer cannot be told from what it read")


def _turns(value, role: str) -> list[dict]:
    """Text as one message of `role`; a list of messages as it is."""
    return [{"role": role, "content": value}] if isinstance(value, str) else [dict(m) for m in value]


def _is_answer(m) -> bool:
    return isinstance(m, dict) and m.get("role") == "assistant" and bool(m.get("tool_calls") or (m.get("content") or "").strip())


def chat_of(row: dict) -> dict | None:
    """An imitate row as the chat it trains as: the serving process writes
    every chat with the model's own template, so every row but plain text is
    one (Train your AI session 23: rows of a prompt and a completion as text
    trained as plain text gave the trained answer with its first words on 1
    of 18 chats, as chats on 18 of 18). {"messages", "tools", "answers_from":
    the first message whose answers are learned}. A "messages" row: its
    messages and tools, every answer after what it read. A "prompt" and a
    "completion": the user's turn and the assistant's answer (a list of
    messages as it is), the completion's answers alone learned. None for a
    "text" row: it trains as plain text."""
    if "messages" in row:
        return {"messages": row["messages"], "tools": row.get("tools") or None, "answers_from": 1}
    if "prompt" in row or "completion" in row:
        before = _turns(row["prompt"], "user")
        return {"messages": before + _turns(row["completion"], "assistant"), "tools": None, "answers_from": len(before)}
    return None


ANSWER_AFTER_READING = "a chat needs an answer of the assistant (its words) after what it read (a system or user message)"


def _answers_after_reading(chat) -> bool:
    """A chat holds an answer to learn: an assistant's words after what it
    read (an answer with nothing before it has no prompt it is served)."""
    return bool(chat) and any(_is_answer(m) for m in chat["messages"][max(1, chat["answers_from"]):])


def has_answer(row) -> bool:
    """An imitate row of a chat makes at least one example."""
    return _answers_after_reading(chat_of(row))


def chat_examples(rows, render, left_out: list | None = None) -> list[dict]:
    """Every answer of the assistant in every chat (chat_of) as one example:
    {"prompt": what the model reads, "completion": what it wrote}, both
    written by the model's own chat template, so the model learns from the
    text it is served with. `render(messages, tools, add_generation_prompt)`
    is that template. A chat the template does not write an answer of where
    its own prompt ends, or refuses (two answers in a row, no user's turn),
    raises RowError or the template's own error; with `left_out` (a list)
    that answer is left out instead, (its chat's number, the words) added
    to it, and the chat's other answers kept."""
    out = []
    for n, row in enumerate(rows, 1):
        chat = chat_of(row)
        if chat is None:
            raise RowError(f'row {n}: a "text" row has no chat to write')
        messages, tools = chat["messages"], chat["tools"]
        for i in range(max(1, chat["answers_from"]), len(messages)):
            if not _is_answer(messages[i]):
                continue
            try:
                example = _answer(messages[:i], [messages[i]], tools, render, n)
            except Exception as err:  # noqa: BLE001 - a template's refusal of one answer
                if left_out is None:
                    raise
                left_out.append((n, re.sub(r"^row \d+: ", "", str(err))[:200]))
                continue
            if example["completion"]:
                out.append(example)
    return out


def _shared_start(a, b) -> int:
    """How far two answers are the same from their start: whole messages
    for lists, characters for text (not ending on a space, as TRL's own
    extract_prompt cuts it)."""
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    if isinstance(a, str) and isinstance(b, str):
        while k > 0 and a[k - 1] == " ":
            k -= 1
    return k


def preference_chats(row: dict) -> tuple[list, list, list]:
    """A prefer row as the chat it trains as: (what the model reads, the
    chosen answer's messages, the rejected one's). A text "prompt" is the
    user's turn and a text answer the assistant's; with no "prompt", what
    the two answers share at their start is read before them (TRL's rule).
    RowError when an answer does not begin with the assistant's words."""
    chosen, rejected, prompt = row.get("chosen"), row.get("rejected"), row.get("prompt")
    if chosen == rejected:
        raise RowError('"chosen" and "rejected" are the same answer')
    if prompt is None:
        k = _shared_start(chosen, rejected) if type(chosen) is type(rejected) else 0
        if k and not (_has_words(chosen[k:]) and _has_words(rejected[k:])):
            # One answer is the start of the other: nothing is shared before
            # them, each whole (TRL's own rule left an answer empty).
            k = 0
        prompt, chosen, rejected = chosen[:k], chosen[k:], rejected[k:]
    # Nothing read before the answers: the user's turn is empty, as a chat
    # always holds one when it is served.
    before = _turns(prompt, "user") if prompt else [{"role": "user", "content": ""}]
    pair = []
    for name, value in (("chosen", chosen), ("rejected", rejected)):
        turns = _turns(value, "assistant")
        if not turns or not _is_answer(turns[0]):
            raise RowError(f'"{name}" must begin with the assistant\'s answer to what was read before it')
        pair.append(turns)
    return before, pair[0], pair[1]


def _has_words(value) -> bool:
    return bool(value.strip()) if isinstance(value, str) else bool(value)


def preference_examples(rows, render, left_out: list | None = None) -> list[dict]:
    """Each pair as {"prompt": what the model reads, exactly as the serving
    process writes it, "chosen", "rejected": what the template writes for
    each answer past that point}; both answers read after the same prompt,
    written as one asked to think when either carries its thinking. A row
    that cannot be a pair (preference_chats) raises RowError, or with
    `left_out` (a list) is left out and its number added to it."""
    out = []
    for n, row in enumerate(rows, 1):
        try:
            before, chosen, rejected = preference_chats(row)
        except RowError as err:
            if left_out is None:
                raise RowError(f"row {n}: {err}")
            left_out.append(n)
            continue
        thinking = carries_thinking(chosen) or carries_thinking(rejected)
        try:
            a = _answer(before, chosen, None, render, n, thinking)
            b = _answer(before, rejected, None, render, n, thinking)
        except Exception as err:  # noqa: BLE001 - a template's refusal of one pair
            if left_out is None:
                raise
            left_out.append(n)
            continue
        out.append({"prompt": a["prompt"], "chosen": a["completion"], "rejected": b["completion"],
                    **{mark: True for mark in ("thinking_in_front", "thinking_unwritten", "thinking_opened") if a.get(mark) or b.get(mark)}})
    return out


def reward_prompt(prompt) -> list[dict]:
    """A reward row's prompt as the chat the model answers: text is the
    user's turn, written by the model's own template as when it is served
    (the trainer would otherwise ask the model the bare text)."""
    return _turns(prompt, "user")


def _text_or_messages(value, need_assistant: bool = False) -> bool:
    return (isinstance(value, str) and value.strip() != "") or _messages_ok(value, need_assistant)


def outcomes_of(value) -> dict[str, float] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if not isinstance(value, dict) or not 2 <= len(value) <= 20:
        return None
    out: dict[str, float] = {}
    for k, v in value.items():
        if not isinstance(k, str) or not LABEL.fullmatch(k) or isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        if not math.isfinite(float(v)):
            return None
        out[k] = float(v)
    return out


HALF_A_CHARACTER = 'its text holds half of a character (one of a pair of two code units, like "\\ud83d" alone): no tokenizer reads it'


def unreadable(row) -> bool:
    """A row whose text holds half of a pair of two code units (an emoji
    cut in two, as a file may hold it): it is no UTF-8, and a tokenizer
    stops on it."""
    try:
        json.dumps(row, ensure_ascii=False).encode("utf-8")
    except UnicodeError:
        return True
    except (TypeError, ValueError, RecursionError):
        return False
    return False


def check_row(goal: str, row, answers: bool = True) -> str | None:
    """None when the row trains this goal, else what is wrong with it.
    `answers` false: a row that would make no example (a chat with no
    answer after what it read, a pair that cannot be answers) passes; the
    trainer leaves it out and says so, where the door's check, which reads
    a file's first rows, refuses it before the job."""
    if not isinstance(row, dict):
        return "a row is not a JSON object"
    if unreadable(row):
        return HALF_A_CHARACTER
    if goal == "imitate":
        if "messages" in row:
            if has_tools(row):
                return tool_chat_problem(row)
            if not _messages_ok(row["messages"], True):
                return '"messages" must be a list of {role, content} with at least one assistant message'
            return None if not answers or _answers_after_reading(chat_of(row)) else ANSWER_AFTER_READING
        if "prompt" in row or "completion" in row:
            ok = _text_or_messages(row.get("prompt")) and _text_or_messages(row.get("completion"))
            if not ok:
                return '"prompt" and "completion" must both be text (or both lists of messages)'
            return None if not answers or _answers_after_reading(chat_of(row)) else '"completion" needs an answer of the assistant (its words)'
        if "text" in row:
            return None if isinstance(row["text"], str) and row["text"].strip() else '"text" must be text'
        return 'a row needs "messages", or "prompt" and "completion", or "text"'
    if goal == "prefer":
        if not _text_or_messages(row.get("chosen")) or not _text_or_messages(row.get("rejected")):
            return 'a row needs "chosen" and "rejected" (and usually "prompt")'
        if "prompt" in row and not _text_or_messages(row.get("prompt")):
            return '"prompt" must be text or a list of messages'
        if answers:
            try:
                preference_chats(row)
            except RowError as err:
                return str(err)
        return None
    if goal == "reward":
        if not _text_or_messages(row.get("prompt")):
            return 'a row needs "prompt" (text or a list of messages)'
        if _chars(row.get("prompt")) > REWARD_PROMPT_CHARS:
            return f'"prompt" is over {REWARD_PROMPT_CHARS:,} characters (about 6,000 tokens): eight answers to it are written at once on the GPU'
        if outcomes_of(row.get("outcomes")) is None:
            return '"outcomes" must map 2 to 20 labels (letters, digits, _ . -) to numbers, like {"long": 1.8, "short": -2.1, "flat": 0}'
        return None
    return f'no goal "{goal}"'


def read_rows(path: Path):
    """Each row of a .jsonl file (one JSON object a line, blank lines skipped)
    or of a .json file holding a list. Yields (line number, row)."""
    if path.suffix == ".json":
        data = json.loads(path.read_text("utf-8"))
        if not isinstance(data, list):
            raise RowError(f"{path.name}: a .json file must hold a list of rows")
        for i, row in enumerate(data, 1):
            yield i, row
        return
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield i, json.loads(line)
            except ValueError:
                raise RowError(f"{path.name} line {i}: not JSON")


def check_file(goal: str, path: Path, sample: int | None = 200) -> int:
    """Checks the rows of one file for a goal: the first `sample` rows, or
    every row with None; every row of a file that holds chats with tools (an
    agent's kept turns: megabytes, and one call that does not parse would
    end the job after its base model was fetched). Returns how many rows it
    read; raises RowError with the file, the line and what is wrong."""
    n = 0
    with_tools = plain = None
    for line, row in read_rows(path):
        problem = check_row(goal, row)
        if problem:
            raise RowError(f"{path.name} line {line}: {problem}")
        if goal == "imitate":
            if has_tools(row):
                with_tools = with_tools or line
            elif "messages" not in row:
                plain = plain or line
            if with_tools and plain:
                raise RowError(f"{path.name} line {max(with_tools, plain)}: {MIXED}")
        n += 1
        if sample is not None and n >= sample and not with_tools:
            break
    if n == 0:
        raise RowError(f"{path.name} holds no rows")
    return n


def shortest_prompt(paths: list[Path], fits: int) -> int:
    """About the fewest tokens a reward prompt of these files holds, read
    until one of `fits` or fewer is found: six characters a token, runs of
    spaces counted as one, so fewer than a tokenizer makes of words or
    numbers. Prompts said not to fit do not; the trainer counts each one
    exactly. 0 when none is read, or where a row past those the check reads
    does not parse (the job says that one, as it always did)."""
    fewest = None
    for path in paths:
        try:
            for _, row in read_rows(path):
                prompt = row.get("prompt") if isinstance(row, dict) else None
                text = prompt if isinstance(prompt, str) else "".join(str(m.get("content") or "") for m in prompt if isinstance(m, dict)) if isinstance(prompt, list) else ""
                tokens = len(" ".join(text.split())) // 6
                fewest = tokens if fewest is None else min(fewest, tokens)
                if fewest <= fits:
                    return fewest
        except (RowError, ValueError, UnicodeDecodeError):
            return 0
    return fewest or 0


def answer_label(text: str, labels) -> str | None:
    """The label an answer chose: its last "ANSWER: x" line naming a known
    label (case does not matter)."""
    known = {l.lower(): l for l in labels}
    for m in reversed(list(ANSWER.finditer(text or ""))):
        hit = known.get(m.group(1).lower())
        if hit is not None:
            return hit
    return None


def score(text: str, outcomes: dict[str, float]) -> float:
    label = answer_label(text, outcomes.keys())
    if label is None:
        return min(outcomes.values()) - 1.0
    return outcomes[label]


def answer_instruction(labels) -> str:
    return "End your answer with one line: ANSWER: <" + " | ".join(labels) + ">"
