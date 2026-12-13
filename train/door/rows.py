"""The rows each goal trains on, and the check the door runs on a file before
any GPU time is spent on it. The trainer reads the same rules.

imitate  learn to answer like the examples
         {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
         or {"prompt": "...", "completion": "..."} or {"text": "..."}
prefer   learn which of two answers is better
         {"prompt": "...", "chosen": "...", "rejected": "..."}
reward   learn by trying: the model answers, and each answer is scored by
         what that choice made
         {"prompt": "...", "outcomes": {"long": 1.8, "short": -2.1, "flat": 0}}
         The model ends its answer with a line "ANSWER: <label>"; the label's
         number is its score. An answer with no label it knows scores the
         lowest outcome minus one.
"""

from __future__ import annotations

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


def check_row(goal: str, row) -> str | None:
    """None when the row trains this goal, else what is wrong with it."""
    if not isinstance(row, dict):
        return "a row is not a JSON object"
    if goal == "imitate":
        if "messages" in row:
            return None if _messages_ok(row["messages"], True) else '"messages" must be a list of {role, content} with at least one assistant message'
        if "prompt" in row or "completion" in row:
            ok = _text_or_messages(row.get("prompt")) and _text_or_messages(row.get("completion"))
            return None if ok else '"prompt" and "completion" must both be text (or both lists of messages)'
        if "text" in row:
            return None if isinstance(row["text"], str) and row["text"].strip() else '"text" must be text'
        return 'a row needs "messages", or "prompt" and "completion", or "text"'
    if goal == "prefer":
        if not _text_or_messages(row.get("chosen")) or not _text_or_messages(row.get("rejected")):
            return 'a row needs "chosen" and "rejected" (and usually "prompt")'
        if "prompt" in row and not _text_or_messages(row.get("prompt")):
            return '"prompt" must be text or a list of messages'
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
    every row with None. Returns how many rows it read; raises RowError with
    the file, the line and what is wrong."""
    n = 0
    for line, row in read_rows(path):
        problem = check_row(goal, row)
        if problem:
            raise RowError(f"{path.name} line {line}: {problem}")
        n += 1
        if sample is not None and n >= sample:
            break
    if n == 0:
        raise RowError(f"{path.name} holds no rows")
    return n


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
