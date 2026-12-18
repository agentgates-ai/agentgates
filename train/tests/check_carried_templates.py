"""The chat templates the door carries (door/templates, for models whose
repository ships none), written by the Python that runs it.

    python3 -I tests/check_carried_templates.py

A model is trained by the image's main Python and served by either of its
two (the engine has its own, with its own transformers and Jinja): both
must write a chat with these templates alike. This prints one digest of
every chat below, each prefix of it, thinking off and on, as each carried
template writes it through the door's own writer (toolcalls.template_render)
on a bare tokenizer, and fails unless each digest is the one held below
(HELD); the image's build runs it in both Pythons. tests/check_rows_served.py
holds the same chats, written the same way with each model's real
tokenizer, to the maker's own encoding script, and fails unless their
digest is the one held here too: so what the engine's Python writes is what
the maker's script writes. A template or a chat that changes changes its
digest: that check then says the new one, once every chat is the maker's.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from door import toolcalls as T  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "open_position", "description": "Open a position.", "parameters": {
    "type": "object", "properties": {"market": {"type": "string"}, "side": {"type": "string"}, "margin_usd": {"type": "number"}, "reduce_only": {"type": "boolean"},
                                     "stops": {"type": "array"}, "meta": {"type": "object"}, "note": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "set_alert", "description": "Set an alert.", "parameters": {"type": "object", "properties": {"market": {"type": "string"}}}}}]
SYSTEM = {"role": "system", "content": "You trade for the desk."}
RICH = {"market": "BTC", "side": "short", "margin_usd": 20.5, "reduce_only": False, "stops": [101250.5, 99000], "meta": {"desk": "ZEBRA-7", "tags": ["a", "b"]}, "limit": None, "empty": "",
        "note": "wait for the close, then size half \u2014 \u6536\u76d8, two\nlines, \"quoted\" and </think>"}


def call(i: int, name: str, args: dict) -> dict:
    return {"id": f"call{i:05d}", "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def tool(i: int, content: str) -> dict:
    return {"role": "tool", "tool_call_id": f"call{i:05d}", "content": content}


# Chats in the shapes the door serves, as a row or a caller holds them (a
# call's arguments as JSON text): (its messages, its tools).
CHATS = {
    "words": ([SYSTEM, {"role": "user", "content": "BTC moved 2% in the hour."}, {"role": "assistant", "content": "I wait for the close."},
               {"role": "user", "content": "And on a 3% hour?"}, {"role": "assistant", "content": "I wait twice as long."}], None),
    "words, no system": ([{"role": "user", "content": "BTC moved 2% in the hour."}, {"role": "assistant", "content": "I wait for the close."}], None),
    "tools": ([SYSTEM, {"role": "user", "content": "BTC moved 2% in the hour."}, {"role": "assistant", "content": None, "tool_calls": [call(1, "open_position", RICH)]},
               tool(1, "opened"), {"role": "assistant", "content": "ZEBRA-7 desk: opened."}], TOOLS),
    "tools, no system": ([{"role": "user", "content": "BTC moved 2% in the hour."}, {"role": "assistant", "content": None, "tool_calls": [call(1, "open_position", {"market": "BTC"})]},
                          tool(1, "opened"), {"role": "assistant", "content": "ZEBRA-7 desk: opened."}], TOOLS),
    "two calls answered in the other order, then the user's words": (
        [SYSTEM, {"role": "user", "content": "Open and alert."},
         {"role": "assistant", "content": "On it.", "tool_calls": [call(1, "open_position", {"market": "BTC"}), call(2, "set_alert", {"market": "ETH"})]},
         tool(2, "set"), tool(1, "opened"), {"role": "user", "content": "And now?"}, {"role": "assistant", "content": "Both done."}], TOOLS),
    "a loop of calls, then a new question": (
        [SYSTEM, {"role": "user", "content": "Open, then alert."}, {"role": "assistant", "content": None, "tool_calls": [call(1, "open_position", {"market": "BTC"})]},
         tool(1, "opened"), {"role": "assistant", "content": None, "tool_calls": [call(2, "set_alert", {})]}, tool(2, "set"),
         {"role": "assistant", "content": "Done."}, {"role": "user", "content": "Thanks. Close it?"}, {"role": "assistant", "content": "Not yet."}], TOOLS),
    "two user messages in a row": ([SYSTEM, {"role": "user", "content": "BTC moved."}, {"role": "user", "content": "By 2%."}, {"role": "assistant", "content": "I wait."}], None),
    "thinking": ([SYSTEM, {"role": "user", "content": "BTC moved 2%."}, {"role": "assistant", "content": "I wait.", "reasoning_content": "The funding is high."},
                  {"role": "user", "content": "And now?"}, {"role": "assistant", "content": "Still waiting.", "reasoning_content": "Nothing changed."}], None),
    "thinking with tools": (
        [SYSTEM, {"role": "user", "content": "Open."},
         {"role": "assistant", "content": None, "reasoning_content": "The funding is high.", "tool_calls": [call(1, "open_position", {"market": "BTC"})]},
         tool(1, "opened"), {"role": "assistant", "content": "Opened.", "reasoning_content": "It filled."},
         {"role": "user", "content": "Close?"}, {"role": "assistant", "content": "Not yet.", "reasoning_content": "No reason to."}], TOOLS),
}


# The digest of every text each carried template writes of the chats
# above, and how many texts: what the CPU check found equal to the maker's
# script, and what each Python of the image must write.
HELD = {"deepseek_v32": "8e6765aef1e0f5999e889cd4f35769116bdd1d9d345d8db8cead2d0f1e82ff2c",
        "deepseek_v4": "796704cd7ab0e69268b5be73e191c7c7f8470afa9f5a9f9a2462bf7a13417ebf"}
TEXTS = 94


def whole_turns(messages: list) -> bool:
    """A chat that does not end inside a turn's results: every call of the
    last turn of calls is answered."""
    n = 0
    while n < len(messages) and messages[len(messages) - 1 - n]["role"] == "tool":
        n += 1
    if not n:
        return True
    before = messages[len(messages) - 1 - n]
    return before["role"] == "assistant" and len(before.get("tool_calls") or []) == n


def prefixes():
    """Every (name, messages, tools, thinking) the templates are held on."""
    for name, (messages, tools) in CHATS.items():
        for n in range(1, len(messages) + 1):
            if whole_turns(messages[:n]):
                for thinking in (False, True):
                    yield name, messages[:n], tools, thinking


def bare_tokenizer():
    """A tokenizer with no words of its own: a template writes text, which
    no tokenizer changes."""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")))


def digest_of(render) -> tuple[str, int]:
    """One digest of every text a writer makes of the chats above, and how
    many texts."""
    digest, texts = hashlib.sha256(), 0
    for _, messages, tools, thinking in prefixes():
        digest.update(render(messages, tools, True, thinking).encode("utf-8") + b"\0")
        texts += 1
    return digest.hexdigest(), texts


def main() -> int:
    import jinja2
    import transformers

    out: dict = {"transformers": transformers.__version__, "jinja2": jinja2.__version__}
    problems = [f"{kind}: no digest is held for it" for kind in T.CARRIED if kind not in HELD]
    for kind, (_, name) in sorted(T.CARRIED.items()):
        tok = bare_tokenizer()
        tok.chat_template = (ROOT / "door" / "templates" / name).read_text("utf-8")
        render = T.template_render(tok)
        if render.text_args:
            problems.append(f"{kind}: its template is given a call's arguments as text")
            continue
        out[kind], out["texts"] = digest_of(render)
        if out[kind] != HELD.get(kind) or out["texts"] != TEXTS:
            problems.append(f"{kind}: this Python writes {out['texts']} texts with the digest {out[kind]}, not the {TEXTS} held to the maker's script ({HELD.get(kind)})")
    if problems:
        out["problems"] = problems
    print(json.dumps(out, sort_keys=True))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
