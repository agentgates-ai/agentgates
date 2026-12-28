"""Trains one job on the machine: python run.py <job.json>, or under
accelerate on several GPUs.

  imitate  supervised fine-tuning on the owner's examples
  prefer   preference training on pairs of a better and a worse answer
  reward   trial and reward: the model answers each prompt several times and
           each answer is scored by the outcome of the choice it names

Every row is trained as it is served. An imitate job trains one example an
answer: the model reads the chat before that answer, written by its own chat
template (with the tools of a chat that has them, thinking off), tokenized
exactly as the serving process tokenizes it, and learns to write the answer,
its calls in the form its template writes them; a "prompt" and a
"completion" are the user's turn and the answer. A "text" row trains as plain
text. A prefer pair is the user's turn and two answers written the same way;
a reward prompt is the user's turn, written by the template as the model
answers it.

The base model is trained with LoRA adapters by default ("method": "full"
trains every weight). An adapter may train on the base weights read at 4 bits
(NF4, as QLoRA does: the job's "bits", set by the door when only that fits
the machine or when the settings ask it), on one GPU. The result is written to
the job's output folder with model.json beside it: the base model, its
revision and license, the data's hashes, the settings, the bits the weights
were read at and the image that trained it.

A job may go on from a model opened on the machine ("from", its folder): an
adapter goes on with its own shape (rank, alpha, the modules it covers) and
its weights, built the way any adapter is and then loaded; every weight goes
on from where it ended ("method": "full"); an adapter on top of a model
trained in full trains on that model's weights, as the door kept them at 16
bits beside the job ("from"'s "weights", trainer/weights16.py), and the
trained model holds them: it is served on the files it trained on.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from door import rows as R  # noqa: E402
from door import toolcalls as T  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter  # noqa: E402
import fourbit  # noqa: E402
import kda  # noqa: E402
import spread  # noqa: E402

DEFAULTS = {
    "imitate": {"learning_rate": 1e-4, "full_learning_rate": 1e-5, "batch_size": 2, "grad_accum": 8, "max_length": 4096},
    "prefer": {"learning_rate": 2e-5, "full_learning_rate": 1e-6, "batch_size": 1, "grad_accum": 16, "max_length": 4096, "beta": 0.1},
    "reward": {"learning_rate": 1e-5, "full_learning_rate": 1e-6, "batch_size": 8, "grad_accum": 4, "max_length": 2048, "beta": 0.0,
               "generations": 8, "max_completion_length": 512, "temperature": 1.0},
}


# A warm-up of 3% rounds up to one whole step under this many steps.
WARMUP_FROM_STEPS = 34
# Under this many steps the owner is told they are few.
FEW_STEPS = 10
# While it prepares, the trainer shows it is alive this often, in seconds of its
# own work (alive_while_it_prepares).
SIGN_OF_LIFE_S = 20


def say(line: str) -> None:
    print(f"[trainer] {line}", flush=True)


def within_budget(goal: str, s: dict, budget: int, bits: int, longest: int | None = None) -> str | None:
    """Sets how many rows a step reads, so a step holds at most `budget`
    tokens on a GPU (the door's estimate of what it has beside the weights:
    hub.py's plan at 4 bits, or with every weight trained): one row a step,
    or one pair of answers, or one prompt's answers, the rest gathered over
    more steps. At 4 bits always; with every weight trained only where the
    rows asked do not fit together, so a job that fits trains as before.
    `longest`: the most tokens one row holds, or one pair's two (every row
    of a batch is filled up to its longest); a row of `max_length` where it
    is not known. What it did, in words, or None. (`max_length` is held to
    the budget apart.)"""
    one = int(s.get("generations", 1)) if goal == "reward" else 1
    batch = max(1, int(s["batch_size"]))
    length = longest or int(s["max_length"]) * (2 if goal == "prefer" else 1)
    if goal == "reward":
        length += int(s.get("max_completion_length", 0))
    if batch <= one or (bits != 4 and batch * length <= budget):
        return None
    # (The reward goal's batch is a multiple of its answers to one prompt.)
    gathered = max(1, batch // one)
    s["grad_accum"] = int(s["grad_accum"]) * gathered
    s["batch_size"] = one
    return f"{ {'imitate': 'one row', 'prefer': 'one pair of answers', 'reward': 'one prompt and its answers'}[goal]} a step, {s['grad_accum']} gathered"


def planned_steps(goal: str, rows: int, s: dict, devices: int = 1) -> int:
    """About how many steps a run takes: the settings' max_steps, else its
    rows (each written `generations` times by reward) over what one step
    reads on every GPU, times its passes."""
    if int(s.get("max_steps", -1)) > 0:
        return int(s["max_steps"])
    per_row = int(s.get("generations", 1)) if goal == "reward" else 1
    per_step = max(1, int(s["batch_size"]) * int(s["grad_accum"]) * max(1, devices))
    return max(1, math.ceil(math.ceil(rows * per_row / per_step) * float(s.get("epochs", 1))))


def memory_line(when: str, own_peak_kb: int = 0) -> None:
    """This process's memory, from the kernel: its own (a private copy of
    weights shows here), files mapped (shared between processes), and its
    peak; with `own_peak_kb`, the most of its own seen while the model
    loaded; and its GPU's peak, as PyTorch counts what it held and
    reserved. On a machine with several GPUs each process says it, so a run
    shows whether any process held a copy of the whole model."""
    try:
        status = {k: v for k, _, v in (l.partition(":") for l in Path("/proc/self/status").read_text().splitlines())}
        gb = lambda key: int(status.get(key, "0 kB").split()[0]) / 1e6
        say(f"process {os.environ.get('RANK', '0')} {when}: {gb('RssAnon'):.1f} GB of its own, {gb('RssFile'):.1f} GB of files mapped, peak {gb('VmHWM'):.1f} GB"
            + (f"; at most {own_peak_kb / 1e6:.1f} GB of its own while the model loaded" if own_peak_kb else ""))
    except (OSError, ValueError, IndexError):
        pass
    try:
        import torch

        if torch.cuda.is_available():
            say(f"process {os.environ.get('RANK', '0')} {when}: its GPU's peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB held, "
                f"{torch.cuda.max_memory_reserved() / 1e9:.1f} GB reserved, of {torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1e9:.1f} GB")
    except Exception:  # noqa: BLE001 - a line of the log, never the job
        pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(goal: str, paths: list[str], where: list | None = None) -> list[dict]:
    """Every row of the job's files; `where` (a list) gets each row's file
    and line, to name a row the trainer leaves out."""
    out = []
    unread: list[str] = []
    for p in paths:
        for line, row in R.read_rows(Path(p)):
            if R.unreadable(row):
                # Half of a character in its text: no tokenizer reads it, and
                # one such row stopped the whole job, whatever its goal. The
                # door's check refuses it among a file's first rows; one it
                # did not see is left out here, and said.
                unread.append(f"{Path(p).name} line {line}")
                continue
            # A row that would make no example is left out below, and said:
            # the door's check, which reads a file's first rows, refuses it.
            problem = R.check_row(goal, row, answers=False)
            if problem:
                raise SystemExit(f"{Path(p).name} line {line}: {problem}")
            out.append(row)
            if where is not None:
                where.append(f"{Path(p).name} line {line}")
    if unread:
        say(f"{len(unread)} rows were left out: {R.HALF_A_CHARACTER} (the first, {unread[0]})")
    if not out:
        raise SystemExit("no rows to train on" + (f": {len(unread)} hold half of a character in their text, which no tokenizer reads" if unread else ""))
    return out


# The files a tokenizer is read from: a model that kept its own beside its weights.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


def chat_writer(path: str):
    """(the tokenizer, render): the model's own chat template, as the serving
    process writes a chat with it (server/serve.py): the same messages, the
    same tools, thinking off. A model whose repository ships no chat
    template and whose type the door carries one for (toolcalls.CARRIED:
    DeepSeek V3.2, V4) is written by the door's; render.ours then names the
    type. render is None for any other model with no chat template (the
    serving process writes it no chat either)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    if not tok.chat_template:
        from transformers import AutoProcessor

        try:
            tok.chat_template = getattr(AutoProcessor.from_pretrained(path, trust_remote_code=False), "chat_template", None)
        except Exception:  # noqa: BLE001 - no processor, or one that does not load
            tok.chat_template = T.processor_template(path)
    ours = T.own_or_carried(tok, path)
    if not tok.chat_template:
        return tok, None

    # The door's own writer (door/toolcalls.py), which the serving processes
    # write a chat with too: a call's arguments go to the template the way
    # it takes them (most as an object, DeepSeek's as text).
    render = T.template_render(tok)
    render.ours = ours
    # How the serving process will read this model's answers, found from
    # the template and kept on the writer (render.reads_think_tags): an
    # earlier answer of a row is read as the door gives it back
    # (rows.as_given_back). Never raises.
    T.reader_for(tok, render, serving_stops(tok, path))
    return tok, render


def written_by(render) -> str:
    """Whose chat template writes a model's chats, for the job's record."""
    ours = getattr(render, "ours", None)
    return f"Agentgates' chat template for {T.CARRIED[ours][0]} (its repository ships none), as it is served" if ours else "the model's own chat template, as it is served"


def say_carried(render, what: str = "train on") -> None:
    """Said once a job: its chats are written by the door's own template."""
    ours = getattr(render, "ours", None)
    if ours and what == "train on":
        say(f"the base model: {T.carried_words(ours)}")


def whose_template(render) -> str:
    """Whose chat template writes a model's chats, in a line of the log."""
    return "Agentgates' own chat template for it" if getattr(render, "ours", None) else "the model's own template"


NO_TEMPLATE = "the base model has no chat template, so its chats cannot be written for it"


def serving_stops(tok, path: str) -> set[int]:
    """What the serving process stops a model's answer on: its generation
    config's ends and its tokenizer's (server/serve.py)."""
    from transformers import GenerationConfig

    try:
        eos = GenerationConfig.from_pretrained(path).eos_token_id
    except Exception:  # noqa: BLE001 - a model with none
        eos = None
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    return {i for i in ids if isinstance(i, int)}


def end_with_eos(tok, text: str) -> str:
    """An answer ended with the tokenizer's end where its template wrote none
    (TRL's own rule): the model learns to stop."""
    eos = tok.eos_token
    return text if not eos or text.endswith(eos) else text + eos


def shared_start(a: list[int], b: list[int]) -> int:
    k, n = 0, min(len(a), len(b))
    while k < n and a[k] == b[k]:
        k += 1
    return k


def served_example(tok, prompt: str, completion: str) -> tuple[list[int], int, bool]:
    """An example's tokens as the model reads and writes them when served:
    the chat's text tokenized as the serving process tokenizes it (the
    template writes every special token; none is added), the answer ended
    with the tokenizer's end. (its tokens, where its answer begins, whether
    its prompt's tokens are exactly the served prompt's: a tokenizer may join
    the answer's first word to the prompt's last.)"""
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    answer = end_with_eos(tok, completion)
    ids = tok(prompt + answer, add_special_tokens=False)["input_ids"]
    k = shared_start(prompt_ids, ids)
    if k < len(prompt_ids):
        # The tokenizer joins the answer's first characters to the prompt's
        # last (a newline after QwQ's "<think>\n"): the served prompt's own
        # tokens, then the answer's, where they write the same text.
        alone = tok(answer, add_special_tokens=False)["input_ids"]
        same = lambda t: tok.decode(t, skip_special_tokens=False, clean_up_tokenization_spaces=False)  # noqa: E731
        if same(prompt_ids + alone) == same(ids):
            return prompt_ids + alone, len(prompt_ids), True
    return ids, k, k == len(prompt_ids)


def plain_example(tok, prompt: str, completion: str) -> tuple[list[int], int, bool]:
    """A prompt and its completion as plain text, TRL's way (the tokenizer's
    own special tokens, its end): for a model with no chat template, which is
    never served a chat."""
    prompt_ids = tok(prompt)["input_ids"]
    ids = tok(prompt + end_with_eos(tok, completion))["input_ids"]
    return ids, shared_start(prompt_ids, ids), True


def chat_template_error(err: Exception) -> SystemExit:
    if isinstance(err, R.RowError):
        return SystemExit(str(err))
    return SystemExit(f"the base model's chat template does not take these chats: {str(err)[:300]}")


MAX_LENGTH_WORDS = "\"max_length\" in the settings raises it"
GPU_WORDS = "the most this GPU holds beside the weights: a machine with a larger GPU trains them"
# How the log names, in a job that mixes them with chats with tools, the rows
# that keep their own limits.
PLAIN_ROWS = "rows of a prompt and a completion, or of text,"


# What the trainer says of an answer whose thinking a row holds with a close
# and no opening (rows._answer marks it "thinking_opened").
THINKING_OPENED = ("with no <think> before it, on a chat template that writes an answer's words as they are: each is learned with <think> "
                   "before it, so the served answer is read back as its thinking and its words")


def imitate_rows(rows: list[dict], path: str, cut_at: int, hold: int | None = None, what: str = "train on",
                 cut_words: str = MAX_LENGTH_WORDS, hold_words: str = MAX_LENGTH_WORDS, where: list | None = None,
                 plain_cut: int | None = None, plain_hold: int | None = None) -> tuple[list[dict], dict]:
    """Imitate's rows as the examples TRL trains on, each {"input_ids",
    "labels"}: every chat (rows.chat_of: a "messages" row, a "prompt" and a
    "completion") written by the model's own template and tokenized as the
    serving process writes and tokenizes it, one example an answer, the loss
    on the answer alone (labels -100 on what it read); a "text" row as plain
    text, TRL's way, the loss on every token. An example longer than `hold`
    tokens is left out (chats with tools are never cut short; at 4 bits the
    GPU holds no more); one longer than `cut_at` is cut there, its start kept
    (TRL's truncation); one whose prompt alone fills `cut_at` is left out: no
    answer is left to learn. A chat with no answer after what it read makes
    no example, and is said. With `plain_cut` (a job that mixes chats with
    tools and rows that are no "messages" rows), a row that is no "messages"
    row keeps the rule it has alone: cut here at `plain_cut`, its start
    kept, left out only over `plain_hold`; `cut_at` and `hold` are the
    chats' own."""
    tok, render = chat_writer(path)
    calls = None
    texts = [r for r in rows if R.chat_of(r) is None]
    unanswered = sum(1 for r in rows if R.chat_of(r) is not None and not R.has_answer(r))
    at = [i for i, r in enumerate(rows) if R.chat_of(r) is not None and R.has_answer(r)]
    chats = [rows[i] for i in at]
    thinking = sum(1 for r in chats if R.carries_thinking(R.chat_of(r)["messages"]))
    refused: list = []
    # (its tokens, where its answer begins, whether its prompt is the served
    # one, whether it comes from a "messages" row)
    examples: list[tuple[list[int], int, bool, bool]] = []
    plain = 0
    # Answers whose thinking goes back in front of them (a template that
    # cuts it out, its prompt opening none), and answers that train without
    # theirs (a template that writes a thinking of its own in its place).
    in_front = unthought = unopened = 0
    # Rows whose text the tokenizer does not take (half of a pair of two
    # code units, as "\ud83d" alone in a row's JSON): left out and said,
    # where one stopped the whole paid job.
    untaken: list[str] = []

    def tokens(make, *args):
        try:
            return make(tok, *args)
        except Exception as err:  # noqa: BLE001 - one row's text
            untaken.append(f"{type(err).__name__}: {str(err)[:120]}")
            return None

    if chats and render is None:
        # Never served a chat: rows of text keep training as plain text.
        if any("messages" in r or not isinstance(r.get("prompt"), str) or not isinstance(r.get("completion"), str) for r in chats):
            raise SystemExit(NO_TEMPLATE)
        examples += [(*made, False) for made in (tokens(plain_example, r["prompt"], r["completion"]) for r in chats) if made]
        plain = len(chats)
        say(f"the base model has no chat template (the door serves it no chat): {plain} rows of a prompt and a completion train as plain text")
    elif chats:
        say_carried(render, what)
        # A chat the template refuses (two answers in a row, no user's turn)
        # is left out and said; the job stops only when nothing is left.
        written = []
        for k, row in enumerate(chats, 1):
            mine: list = []
            written += [(e, "messages" in row) for e in R.chat_examples([row], render, mine)]
            refused += [(k, words) for _, words in mine]
        if refused and not written and not texts:
            n, words = refused[0]
            raise chat_template_error(R.RowError(f"{len(refused)} answers the base model's chat template does not write, none left to train on; the first, {where[at[n - 1]] if where else f'row {at[n - 1] + 1}'}: {words}"))
        in_front = sum(1 for e, _ in written if e.get("thinking_in_front"))
        unthought = sum(1 for e, _ in written if e.get("thinking_unwritten"))
        # Answers whose thinking the row holds with a close and no opening.
        unopened = sum(1 for e, _ in written if e.get("thinking_opened"))
        examples += [(*made, chat) for made, chat in ((tokens(served_example, e["prompt"], e["completion"]), chat) for e, chat in written) if made]
        if what == "train on" and any(R.has_tools(r) for r in chats):
            # The calls it learns, as the serving process will read them:
            # said once, and never what stops a paid job.
            try:
                calls = T.reader_for(tok, render, serving_stops(tok, path))
                say(f"chats with tools: when this model is served, {calls.words}")
            except Exception as err:  # noqa: BLE001 - a log line only
                calls = None
                say(f"chats with tools: how the served model's calls are read was not found ({type(err).__name__})")
    as_text = [(made, 0, True, False) for made in (tokens(lambda t, text: t(end_with_eos(t, text))["input_ids"], r["text"]) for r in texts) if made]
    examples += as_text
    if not examples:
        if untaken:
            raise SystemExit(f"no row's text could be turned into tokens: {len(untaken)} the tokenizer does not take (the first: {untaken[0]})")
        raise SystemExit(f"no row holds an answer to learn: {R.ANSWER_AFTER_READING}")
    kept, unlike, longest = [], 0, 0
    # Each count twice: [0] under `cut_at` and `hold` (every example of a
    # job of one kind; the chats of a mixed job), [1] the rows that are no
    # "messages" rows of a mixed job, under their own two limits.
    held, filled, cut = [0, 0], [0, 0], [0, 0]
    for ids, start, exact, chat in examples:
        # In a mixed job a row that is no "messages" row is cut as it is
        # alone; the trainer cuts at the chats' longer length, so it is cut
        # here.
        own = plain_cut is not None and not chat
        cut_here, hold_here = (plain_cut, plain_hold) if own else (cut_at, hold)
        if hold_here is not None and len(ids) > hold_here:
            held[own] += 1
            continue
        if start >= cut_here:
            filled[own] += 1
            continue
        cut[own] += len(ids) > cut_here
        if own:
            ids = ids[:cut_here]
        unlike += not exact
        longest = max(longest, min(len(ids), cut_here))
        kept.append({"input_ids": ids, "labels": [-100] * start + ids[start:]})
    answers = len(examples) - len(as_text)
    # Why answers were left out, each reason with how many it left out (the
    # three that left out the most).
    why: dict[str, int] = {}
    for _, words in refused:
        why[words] = why.get(words, 0) + 1
    reasons = "; ".join(f"{n} because {words}" for words, n in sorted(why.items(), key=lambda kv: -kv[1])[:3])
    say(f"{len(rows)} rows make {len(examples)} examples to {what}"
        + (f": {answers} answers, each read after its chat written by {whose_template(render)} as it is served, the loss on the answer alone" if answers and not plain else "")
        + (f" ({thinking} rows carry their thinking, trained as the model writes it when asked to think: \"thinking\": true when it is served, or every time for a model with no thinking switch)" if thinking and not plain else "")
        + (f"; {in_front} answers carry their thinking on a chat template that cuts it out of an answer and whose prompt opens none: each is learned with its thinking in front of it, between <think> and </think>" if in_front else "")
        + (f"; {unthought} answers train without their thinking: this model's chat template writes a thinking of its own in its place" if unthought else "")
        + (f"; {unopened} answers hold their thinking " + THINKING_OPENED if unopened else "")
        + (f"; {len(refused)} answers the template does not write were left out, their chats' other answers kept: {reasons} (the first, {where[at[refused[0][0] - 1]] if where else f'row {at[refused[0][0] - 1] + 1}'})" if refused else "")
        + ("; the kept answers of those chats are read after a chat this template writes without the calls, as it writes it when the model is served" if any(R.NO_CALLS in words or R.NOT_EVERY_CALL in words for _, words in refused) else "")
        + (f"; {len(untaken)} rows were left out because the tokenizer does not take their text (the first: {untaken[0]})" if untaken else "")
        + (f"; {len(texts)} rows of text trained as plain text" if texts else "")
        + (f"; {unanswered} chats with no answer after what they read were left out" if unanswered else "")
        + f"; the longest kept {longest} tokens"
        + (f"; {held[0]} longer than {hold} tokens were left out ({hold_words})" if held[0] else "")
        + (f"; {filled[0]} whose prompt alone fills {cut_at} tokens were left out ({cut_words})" if filled[0] else "")
        + (f"; {cut[0]} longer than {cut_at} tokens were cut there, their start kept ({cut_words})" if cut[0] else "")
        + (f"; {held[1]} {PLAIN_ROWS} longer than {plain_hold} tokens were left out ({GPU_WORDS})" if held[1] else "")
        + (f"; {filled[1]} {PLAIN_ROWS} whose prompt alone fills {plain_cut} tokens were left out ({cut_words})" if filled[1] else "")
        + (f"; {cut[1]} {PLAIN_ROWS} longer than {plain_cut} tokens were cut there, their start kept ({cut_words})" if cut[1] else ""))
    if unlike:
        say(f"on {unlike} examples this tokenizer joins the answer's first word to the prompt's last: their prompt ends one token unlike the served one")
    if not kept:
        raise SystemExit("no example fits: " + "; ".join(([f"{held[0]} longer than {hold} tokens ({hold_words})"] if held[0] else [])
                                                         + ([f"{filled[0]} whose prompt alone fills {cut_at} tokens ({cut_words})"] if filled[0] else [])
                                                         + ([f"{held[1]} {PLAIN_ROWS} longer than {plain_hold} tokens ({GPU_WORDS})"] if held[1] else [])
                                                         + ([f"{filled[1]} {PLAIN_ROWS} whose prompt alone fills {plain_cut} tokens ({cut_words})"] if filled[1] else [])))
    return kept, {"rows": len(rows), "examples": len(examples), "text_rows": len(texts), "unanswered": unanswered, "thinking": thinking, "refused": len(refused),
                  **({"thinking_in_front": in_front} if in_front else {}), **({"thinking_unwritten": unthought} if unthought else {}),
                  **({"thinking_opened": unopened} if unopened else {}), **({"untaken": len(untaken)} if untaken else {}),
                  "left_out": sum(held) + sum(filled), "cut": sum(cut), "longest_tokens": longest,
                  "written": "plain text" if plain else written_by(render),
                  **({"calls": calls.form, "tools_listed": calls.tools_listed} if calls is not None else {})}


def preference_rows(rows: list[dict], path: str, limit: int, what: str = "train on", where: list | None = None) -> tuple[list[dict], dict]:
    """Prefer's pairs as DPO trains on them, each {"prompt_ids",
    "chosen_ids", "rejected_ids"}: the prompt the user's turn and each answer
    the assistant's (rows.preference_chats), written by the model's own
    template and tokenized as the serving process does, each answer ended
    with the tokenizer's end. TRL's own preparation would write a pair of
    text raw and cut a template's empty thinking off the prompt. A pair whose
    prompt alone fills `limit` tokens is left out (TRL's rule)."""
    tok, render = chat_writer(path)
    pairs = []
    in_front = unthought = unopened = 0
    # Rows that cannot be a pair (the same answer twice, an answer that does
    # not begin with the assistant's words): left out and said.
    unpaired: list[int] = []
    if render is None:
        # Never served a chat: pairs of text keep training as plain text.
        for n, row in enumerate(rows, 1):
            try:
                before, chosen, rejected = R.preference_chats(row)
            except R.RowError:
                unpaired.append(n)
                continue
            if len(before) != 1 or len(chosen) != 1 or len(rejected) != 1:
                raise SystemExit(NO_TEMPLATE)
            prompt = before[0]["content"]
            pairs.append((prompt, chosen[0]["content"], rejected[0]["content"], False))
        say(f"the base model has no chat template (the door serves it no chat): {len(pairs)} pairs train as plain text")
    else:
        say_carried(render, what)
        try:
            made = R.preference_examples(rows, render, unpaired)
            in_front = sum(1 for p in made if p.get("thinking_in_front"))
            unthought = sum(1 for p in made if p.get("thinking_unwritten"))
            unopened = sum(1 for p in made if p.get("thinking_opened"))
            pairs = [(p["prompt"], p["chosen"], p["rejected"], True) for p in made]
        except Exception as err:  # noqa: BLE001 - the template's own words go to the job's log
            raise chat_template_error(err)
    out, over, unlike = [], 0, 0
    # Pairs whose text the tokenizer does not take (half of a character that
    # a call's arguments hold as an escape, which the files' check cannot
    # see): left out and said, never what stops the job.
    untaken: list[str] = []
    for prompt, chosen, rejected, served in pairs:
        make = served_example if served else plain_example
        try:
            a, ka, exact_a = make(tok, prompt, chosen)
            b, kb, exact_b = make(tok, prompt, rejected)
        except Exception as err:  # noqa: BLE001 - one pair's text
            untaken.append(f"{type(err).__name__}: {str(err)[:120]}")
            continue
        start = min(ka, kb)
        if start >= limit:
            over += 1
            continue
        unlike += not (exact_a and exact_b)
        out.append({"prompt_ids": a[:start], "chosen_ids": a[start:], "rejected_ids": b[start:]})
    say(f"{len(rows)} pairs to {what}" + (f", each read after its prompt written by {whose_template(render)} as it is served" if render else "")
        + (f"; {in_front} pairs hold an answer with its thinking on a chat template that cuts it out and whose prompt opens none: it is learned in front of that answer, between <think> and </think>" if in_front else "")
        + (f"; {unthought} pairs train without an answer's thinking: this model's chat template writes a thinking of its own in its place" if unthought else "")
        + (f"; {unopened} pairs hold an answer's thinking " + THINKING_OPENED if unopened else "")
        + (f"; {len(unpaired)} rows that cannot be a pair were left out (the same answer twice, an answer that does not begin with the assistant's words, or a pair the model's chat template does not write: its own refusal, or tool calls of an answer it leaves out; the first, {where[unpaired[0] - 1] if where else f'row {unpaired[0]}'})" if unpaired else "")
        + (f"; {over} whose prompt alone fills {limit} tokens were left out (\"max_length\" in the settings raises it)" if over else "")
        + (f"; {len(untaken)} pairs were left out because the tokenizer does not take their text (the first: {untaken[0]})" if untaken else ""))
    if unlike:
        say(f"on {unlike} pairs this tokenizer joins an answer's first word to the prompt's last: their prompt ends one token unlike the served one")
    if pairs and not out and untaken and not over:
        raise SystemExit(f"no pair's text could be turned into tokens: {len(untaken)} the tokenizer does not take (the first: {untaken[0]})")
    if not pairs:
        raise SystemExit("no row can be a pair: each has the same answer twice, an answer that does not begin with the assistant's words, or a pair the model's chat template does not write (its own refusal, or tool calls of an answer it leaves out)")
    if not out:
        raise SystemExit(f"no pair's prompt fits {limit} tokens: raise \"max_length\" in the settings")
    return out, {"pairs": len(rows), "unpaired": len(unpaired), "left_out": over, **({"thinking_in_front": in_front} if in_front else {}),
                 **({"thinking_unwritten": unthought} if unthought else {}), **({"thinking_opened": unopened} if unopened else {}),
                 "written": written_by(render) if render else "plain text"}


def served_dpo_trainer():
    """TRL's DPO trainer on pairs already written and tokenized as the model
    is served (preference_rows): its own preparation is not run again."""
    from trl import DPOTrainer

    class ServedDPOTrainer(DPOTrainer):
        def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
            return dataset

    return ServedDPOTrainer


def reward_prompt_limit(s: dict, named: dict, budget: int) -> int:
    """The most tokens a reward prompt may hold where a step has room for
    `budget`: what is left of it for one prompt beside its answers, or the
    "max_length" the job's own settings name where that is less. The goal's
    default holds none shorter: GRPO takes no such length, and prompts over
    2,048 tokens that fit were left out for it (the second model's review of
    Train your AI session 31)."""
    room = budget // max(1, int(s["generations"])) - int(s["max_completion_length"])
    return max(64, min(room, int(named["max_length"])) if named.get("max_length") else room)


def fit_rows(rows: list[dict], path: str, limit: int) -> tuple[list[dict], int, int]:
    """Reward rows whose prompt fits `limit` tokens (the base model's own
    tokenizer, its messages counted by their words and a few tokens more),
    how many were left out, and the longest one kept."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)

    def text_of(r: dict) -> str:
        p = r.get("prompt", "")
        return p if isinstance(p, str) else "\n".join(str(m.get("content") or "") for m in p if isinstance(m, dict))

    held = [(r, len(tok(text_of(r), add_special_tokens=False)["input_ids"]) + 16) for r in rows]
    kept = [(r, n) for r, n in held if n <= limit]
    return [r for r, _ in kept], len(rows) - len(kept), max((n for _, n in kept), default=0)


def reward_writer(path: str) -> tuple[bool, object, str | None]:
    """(whether a reward prompt of text is asked as a chat, the tokenizer
    GRPO is given to write the prompts with or None for the model's own, the
    type of the door's own chat template when that tokenizer carries it).
    GRPO writes the prompts with the tokenizer, or with the processor for a
    model that reads images, and in transformers 5.26 neither takes the
    other's chat template; where either has none, text is asked as text, as
    before (the second model's review of session 23). A model whose
    repository ships no chat template and whose type the door carries one
    for is asked as a chat written by the door's: GRPO is given that
    model's tokenizer, which holds no template, and the trainer puts the
    door's on it only while a prompt is written (served_grpo_trainer), so
    nothing it saves, the model or a checkpoint, keeps the door's template
    beside the weights."""
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    if getattr(AutoConfig.from_pretrained(path, trust_remote_code=False), "vision_config", None) is not None:
        from transformers import AutoProcessor

        try:
            theirs = getattr(AutoProcessor.from_pretrained(path, trust_remote_code=False), "chat_template", None)
            if tok.chat_template:
                return bool(theirs), None, None
        except Exception:  # noqa: BLE001 - no processor, or one that does not load
            # GRPO is handed the tokenizer (text_tokenizer), with the template
            # the repository keeps.
            tok.chat_template = tok.chat_template or T.processor_template(path)
            if tok.chat_template:
                return True, tok, None
    if not tok.chat_template:
        ours = T.carried_template(path)
        return (True, tok, ours[0]) if ours else (False, None, None)
    return True, None, None


def text_tokenizer(path: str, **sides):
    """The tokenizer the trainer is handed for a model that takes images and
    whose processor of them is missing, or does not load; None for every
    other, whose processing class TRL loads by itself. TRL asks a processor of
    every such model and stops without one; its rows here are text alone."""
    import transformers

    config = transformers.AutoConfig.from_pretrained(path, trust_remote_code=False)
    cls = getattr(transformers, (getattr(config, "architectures", None) or [""])[0], None)
    if "image" not in (getattr(cls, "input_modalities", None) or ()):
        return None
    try:
        transformers.AutoProcessor.from_pretrained(path, trust_remote_code=False)
        return None
    except Exception as err:  # noqa: BLE001 - said, and the job goes on with its text
        say(f"the model's processor of images does not load ({type(err).__name__}): it trains on its text, with its tokenizer")
        tok = transformers.AutoTokenizer.from_pretrained(path, trust_remote_code=False, **sides)
        # (Kept with the trained model, which is served with it.)
        tok.chat_template = tok.chat_template or T.processor_template(path)
        return tok


def reward_as_chat(path: str) -> bool:
    """Whether a reward prompt of text is asked as a chat (reward_writer)."""
    return reward_writer(path)[0]


def table_message(m: dict) -> dict:
    """A reward prompt's message as a table of rows holds it: each call's
    arguments as JSON text and its id as text, alike in every row. A table
    gives every row every key some row has, so arguments kept as objects
    would come back with the other rows' keys, each null; the trainer turns
    the text into what the model's template takes when it writes the
    prompt (served_grpo_trainer). A tool answer's id is text too (a number
    in one row and text in another do not fit one column), and calls that
    are no list of calls are left out."""
    out = dict(m)
    if "tool_call_id" in out:
        out["tool_call_id"] = T.id_text(out["tool_call_id"]) or ""
    calls = out.pop("tool_calls", None)
    if not isinstance(calls, list) or not calls:
        return out
    out["tool_calls"] = []
    for c in calls:
        f = c.get("function") if isinstance(c, dict) and isinstance(c.get("function"), dict) else {}
        if not isinstance(f.get("name"), str) or not f["name"]:
            continue  # (what is no call is left out, never a call with no name)
        args = f.get("arguments")
        try:
            text = args if isinstance(args, str) else json.dumps({} if args is None else args, ensure_ascii=False)
        except (TypeError, ValueError, RecursionError):
            text = "{}"
        out["tool_calls"].append({"id": T.id_text(c.get("id")) or "", "type": "function", "function": {"name": f["name"], "arguments": text}})
    if not out["tool_calls"]:
        del out["tool_calls"]
    return out


def reward_rows(rows: list[dict], as_chat: bool = True, render=None, left_out: list | None = None) -> list[dict]:
    """The prompt as the chat the model answers when served (its text the
    user's turn, written by the model's own template: TRL would otherwise ask
    the model the bare text), the answer's format said once, and the outcomes
    as JSON text (a column of objects with different labels does not fit one
    table). `as_chat` false: a model with no chat template is asked the text
    as it is. A prompt given as messages keeps its messages, each call's
    arguments as JSON text (table_message), and each answer in it as the
    door gives one back, its thinking apart from its words
    (rows.as_given_back; `render` is the model's chat writer). With
    `left_out` (a list), a prompt the model's chat template refuses is left
    out and its words added to it."""
    out = []
    for row in rows:
        outcomes = R.outcomes_of(row["outcomes"])
        line = R.answer_instruction(list(outcomes))
        prompt = row["prompt"]
        if isinstance(prompt, str) and not as_chat:
            if "ANSWER:" not in prompt:
                prompt = prompt.rstrip() + "\n\n" + line
        else:
            prompt = [table_message(R.as_given_back(m, render)) for m in R.reward_prompt(prompt)]
            if not any("ANSWER:" in m["content"] for m in prompt):
                last_user = max((i for i, m in enumerate(prompt) if m["role"] == "user"), default=None)
                if last_user is None:
                    prompt.append({"role": "user", "content": line})
                else:
                    prompt[last_user]["content"] = prompt[last_user]["content"].rstrip() + "\n\n" + line
            if render is not None and left_out is not None:
                # Train your AI session 27's review: the prompt written once here, as GRPO
                # writes it at its step (thinking off): one the template
                # refuses (an earlier answer given back empty on Ministral 3's,
                # two users' turns in a row on Mistral 7B v0.3's, a tool's turn
                # on Gemma 3's) stopped the paid job mid-training. Left out and
                # said instead, as imitate leaves out an answer.
                try:
                    render(prompt, None, True)
                except Exception as err:  # noqa: BLE001 - the template's own refusal
                    left_out.append(f"{type(err).__name__}: {' '.join(str(err).split())[:160]}")
                    continue
        out.append({"prompt": prompt, "outcomes": json.dumps(outcomes)})
    return out


def served_grpo_trainer(text_args: bool = False, template: str | None = None, one_text: bool = False):
    """TRL's GRPO trainer, a prompt given as messages written as the door
    writes a chat when the model is served (toolcalls.template_messages: a
    call's arguments the way the model's template takes them, `text_args`
    as toolcalls.call_shape finds it, a turn's thinking and words as one
    text where `one_text`, as toolcalls.one_text_beside_calls finds it; ids
    of nine characters; no field whose value is null). TRL hands a template the row's messages as the
    table holds them: a call's arguments reached it as text whatever it
    takes, and a template that reads them as an object wrote a call with
    none.

    `template`: the door's own chat template, for a model whose repository
    ships none. It is on the trainer's tokenizer only while a prompt is
    written, the one place TRL writes one (its _tokenize_prompts): the
    trainer saves its tokenizer beside the model and beside every
    checkpoint, and a template on it then was kept there, a copy of the
    day's that a later image's would never replace."""
    from trl import GRPOTrainer

    class ServedGRPOTrainer(GRPOTrainer):
        def _tokenize_prompts(self, prompts: list):
            prompts = [T.template_messages(p, text_args, one_text) if isinstance(p, list) else p for p in prompts]
            if template is None:
                return super()._tokenize_prompts(prompts)
            tok = self.processing_class
            kept, tok.chat_template = tok.chat_template, template
            try:
                return super()._tokenize_prompts(prompts)
            finally:
                tok.chat_template = kept

    return ServedGRPOTrainer


def completion_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "\n".join(str(m.get("content", "")) for m in completion if isinstance(m, dict))
    return str(completion)


def outcome_reward(prompts, completions, outcomes, **_):
    """Each answer's score: the outcome of the label it names."""
    return [R.score(completion_text(c), json.loads(o)) for c, o in zip(completions, outcomes)]


class Progress:
    """Writes the job's step, loss or reward where the door reads them."""

    def __init__(self, job: dict):
        self.progress_path = job["progress"]
        self.metrics_path = job["metrics"]
        # The last of each number: the summary at the end names no reward.
        self.last: dict = {}
        self.wrote = 0.0

    def callback(self):
        from transformers import TrainerCallback

        outer = self

        class _CB(TrainerCallback):
            # A sign of life within a step and an evaluation: the door ends a
            # job whose trainer says nothing for half an hour (door/jobs.py
            # Steps), and a step of a large model can take minutes a row.
            def on_substep_end(self, args, state, control, **kwargs):
                outer.alive(state)

            def on_prediction_step(self, args, state, control, **kwargs):
                outer.alive(state)

            def on_log(self, args, state, control, logs=None, **kwargs):
                if not state.is_world_process_zero:
                    return
                logs = dict(logs or {})
                row = {"at": time.time(), "step": state.global_step, "steps": state.max_steps, "epoch": state.epoch, **logs}
                with open(outer.metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=float) + "\n")
                progress = outer.last
                progress.update({"step": state.global_step, "steps": state.max_steps, "epoch": round(state.epoch or 0, 4)})
                for key in ("loss", "train_loss"):
                    if isinstance(logs.get(key), (int, float)) and math.isfinite(logs[key]):
                        progress["loss"] = round(float(logs[key]), 6)
                        break
                for key in ("reward", "rewards/outcome_reward/mean", "rewards/outcome_reward"):
                    if isinstance(logs.get(key), (int, float)) and math.isfinite(logs[key]):
                        progress["reward"] = round(float(logs[key]), 6)
                        break
                outer.write()

        return _CB()

    def write(self) -> None:
        tmp = self.progress_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.last, f)
        os.replace(tmp, self.progress_path)
        self.wrote = time.monotonic()

    def alive(self, state) -> None:
        if state.is_world_process_zero and time.monotonic() - self.wrote > 20:
            self.last["alive"] = round(time.time())
            self.write()


def shared_steps(goal: str, s: dict, named: dict, processes: int) -> str | None:
    """Several GPUs, a copy or a share on each, every one reading its own
    rows: as many rows make a step as on one GPU where the settings name
    none, so more GPUs train the same steps sooner. Left as they were, 144
    GPUs trained 5,000 rows in 3 steps, which teach next to nothing (the
    second model's review of Train your AI session 32, finding 6). What it
    did, in words, or None."""
    if processes < 2 or "grad_accum" in named:
        return None
    batch, accum = int(s["batch_size"]), int(s["grad_accum"])
    rows = batch * accum
    group = int(s.get("generations", 1)) if goal == "reward" else 1  # a prompt's answers stay on one GPU
    if "batch_size" not in named:
        batch = max(group, min(batch, -(-rows // processes // group) * group))
    accum = max(1, rows // (batch * processes))
    if (batch, accum) == (int(s["batch_size"]), int(s["grad_accum"])):
        return None
    s["batch_size"], s["grad_accum"] = batch, accum
    made = batch * accum * processes
    what = "answers" if goal == "reward" else "pairs" if goal == "prefer" else "rows"
    return f"{made} {what} a step across {processes} GPUs ({batch} on each" + (f", {accum} times" if accum > 1 else "") + f"; one GPU makes a step of {rows})"


def alive_while_it_prepares(progress_path: str):
    """A sign of life every twenty seconds of work until the first step:
    reading and writing out a million rows says nothing for over an hour, and
    the door ends a trainer on several GPUs that says nothing (door/jobs.py
    Steps; the second model's second review of Train your AI session 32).
    The timer counts this process's own work, and what it calls runs between
    two of this program's own instructions: a trainer that waits for another
    process for ever, in PyTorch's code, shows no sign. Returns what ends it."""
    import signal

    if os.environ.get("RANK", "0") != "0":
        return lambda: None

    def sign(*_) -> None:
        tmp = f"{progress_path}.preparing"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"alive": round(time.time())}, f)
            os.replace(tmp, progress_path)
        except OSError:
            pass

    before = signal.signal(signal.SIGVTALRM, sign)
    signal.setitimer(signal.ITIMER_VIRTUAL, SIGN_OF_LIFE_S, SIGN_OF_LIFE_S)

    def over() -> None:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)
        signal.signal(signal.SIGVTALRM, before)

    return over


def network_used(folder: str) -> str | None:
    """Which network NCCL took between the machines, from what it wrote for
    this process (NCCL_DEBUG_FILE, door/cluster.py): InfiniBand or RoCE by
    its cards, or plain TCP, many times slower. "Using network ..." (in newer
    ones "Assigned NET plugin ... to comm") is its choice. The lines before it are what it looked at: with its InfiniBand
    libraries there and no card it still writes "NET/IB : Using", the cards
    left empty (two machines without one, 2026-12-28: called InfiniBand here
    while every byte went over TCP)."""
    for f in sorted(Path(folder).glob("nccl-*.txt")):
        text = f.read_text("utf-8", "replace")
        ib = re.search(r"NET/IB\S*\s*:\s*Using (.{3,200})", text)
        cards = sorted(set(re.findall(r"\[\d+\]([\w.-]+):", ib.group(1).split("; OOB")[0]))) if ib else []
        tcp = re.search(r"NET/Socket\s*:\s*Using (.{3,120})", text)
        took = re.search(r"Using network (\S.{0,60})|Assigned NET plugin (\S+) to comm", text)
        name = (took.group(1) or took.group(2)).strip() if took else "IB" if cards else "Socket" if tcp else ""
        if name.upper().startswith("IB"):
            return f"InfiniBand or RoCE ({', '.join(cards[:8]) or name})"
        if name == "Socket":
            return f"TCP ({' '.join(tcp.group(1).split())[:80]})" if tcp else "TCP"
        if name:
            return name
    return None


def weights_of(job: dict) -> str:
    """The folder of the weights a job's model is loaded from: those kept for
    an adapter trained on top of a model trained in full; the model gone on
    from where every weight goes on; else the base model's. One rule for
    every reader of them: the model, how it is spread, its tokenizer."""
    start = job.get("from") or {}
    if start.get("weights"):
        return start["weights"]
    if start.get("method") == "full":
        if job.get("settings", {}).get("method", "lora") != "full":
            raise SystemExit(f"an adapter on top of {start.get('model')} trains on the copy of its weights the door keeps for the job, and the job names none")
        return start["path"]
    return job["base"]["path"]


def base_record(job: dict) -> dict:
    """What the trained model's record says it was trained on. On top of a
    model trained in full: that model ("on", its weights in the trained
    model's own folder), and the base model it all began from as "root", with
    no "base": an image that cannot read "on" would serve the adapter on the
    base named there, whose weights it never trained on (it refuses a record
    that names none; door/sealed.py base_of)."""
    on = (job.get("from") or {}).get("on")
    if not on:
        return {"base": job["base"]}
    return {"base": None, "root": job["base"], "on": {"model": on["model"], "folder": "weights"}}


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text("utf-8"))
    goal = job["goal"]
    if goal not in ("imitate", "prefer", "reward"):
        raise SystemExit(f"the trainer runs imitate, prefer and reward; {goal} runs the owner's own command")
    import torch
    from datasets import Dataset
    from peft import LoraConfig

    prepared = alive_while_it_prepares(job["progress"])
    s = {**DEFAULTS[goal], **job.get("settings", {})}
    method = s.get("method", "lora")
    cuda = torch.cuda.is_available()
    if not cuda and os.environ.get("AGENTGATES_ALLOW_CPU") != "1":
        raise SystemExit("this machine's GPUs are not visible to the trainer, so nothing is trained")
    # Every weight trained is kept in float32 (a bf16 weight drops most small
    # steps); adapters train on bf16 base weights.
    dtype = "bfloat16" if cuda and method == "lora" else "float32"
    if "learning_rate" not in job.get("settings", {}) and method == "full":
        s["learning_rate"] = s["full_learning_rate"]
    start_from = job.get("from") or None
    # The base weights read at 4 bits (NF4 with its own scales, the compute in
    # bf16), for an adapter on one GPU, or a mixture's experts alone across
    # GPUs: set by the door's plan.
    bits = int(job.get("bits") or 16)
    quantization = None
    # "shard": the model spread across every GPU as it loads (FSDP2, each
    # process reading only its own share of the model's files, spread.py).
    shard = job.get("parallel") == "shard"
    if bits == 4:
        if method != "lora":
            raise SystemExit("at 4 bits an adapter trains: every weight trains at full width")
        if not cuda:
            raise SystemExit("weights read at 4 bits train on a GPU alone")
        if shard:
            # Spread across GPUs at 4 bits: a mixture's experts alone, each
            # GPU its own experts made 4 bits one expert at a time
            # (spread.py), every other weight at 16 bits spread as without
            # them (FSDP2 and bitsandbytes' 4-bit linear layers do not fit
            # together: FSDP2 records each weight's 16-bit shape before it
            # loads).
            if job.get("experts_four") is not True:
                raise SystemExit("at 4 bits a model is spread across GPUs only when it is a mixture whose experts are read at 4 bits")
        else:
            from transformers import BitsAndBytesConfig

            quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                              bnb_4bit_compute_dtype=torch.bfloat16)
    # A mixture of experts at 4 bits (fourbit.py): its experts made 4 bits as
    # they load, the way the engine makes them from the same files, where
    # transformers' 4 bits would keep them at 16. The door decides it, from
    # the base model's entry it planned the job on, and the job carries it
    # (door/hub.py experts_four): the decision both serving processes follow,
    # never read again here from the model's own config, which could part
    # from the plan and run a paid job out of memory.
    experts_four = False
    experts_format = None
    if bits == 4 and job.get("experts_four") is True:
        # The format its experts are made 4 bits in (fourbit.FORMATS): the
        # door's, carried in the job ("block" from train 0.20.0 on: each
        # block of 64 values its own scale, the same bytes however the
        # experts are spread). Spread across GPUs, no other holds.
        experts_format = job.get("experts_format") or fourbit.FORMAT_BLOCK
        if experts_format not in fourbit.FORMATS or (shard and experts_format != fourbit.FORMAT_BLOCK):
            raise SystemExit(f"no format {experts_format!r} to make this mixture's experts 4 bits in")
        fourbit.install(experts_format)
        experts_four = True
        # Each layer's experts are read back to 16 bits as it computes:
        # its activations are worked out again on the way back, so no layer
        # keeps its copy for the backward pass (the door refuses a job that
        # turns this off; the second model's review of session 28).
        if cuda and s.get("gradient_checkpointing") is False:
            raise SystemExit("a mixture at 4 bits trains with its activations worked out again on the way back")
        s["gradient_checkpointing"] = True
    # Spread, the activations are worked out again on the way back as on one
    # GPU.
    processes = int(os.environ.get("WORLD_SIZE", "1") or 1)
    spread_config = None
    read_from = weights_of(job)
    goes_on = start_from["path"] if start_from and start_from.get("method") == "lora" and method == "lora" else None
    if job.get("experts_left") or (goes_on and adapter.experts_untouched(goes_on)):
        # Its experts left alone, by the door's plan or as the adapter it
        # goes on from was: decided before the model is spread, since each
        # GPU keeps its own experts whole only then (spread.config).
        adapter.leave_experts_alone(adapter.type_of(read_from))
        if job.get("experts_left"):
            say("its experts are left as they are: the adapter trains every other layer, and each GPU keeps its own experts whole")
    if kda.install(adapter.type_of(read_from)):
        say("its linear layers are worked out a part at a time: the same numbers, in a fraction of the memory")
    if not shard and spread.block_of(read_from) is not None:
        # A checkpoint kept at 8 bits in blocks, opened to 16 bits on one GPU
        # as spread (each value with its own block's scale), and as the
        # serving process opens it (the second model's review of Train your
        # AI session 30, finding 1).
        spread.install_fp8_opening(read_from)
    if shard:
        spread.install(read_from, experts_four=bits == 4 and experts_four)
        spread_config = spread.config(processes, read_from)
        if spread_config.get("ep_size"):
            experts = spread.experts_of(read_from)
            say(f"its {experts} experts a layer kept whole, {experts // processes} on each GPU, the tokens sent to them")
        elif bits == 4:
            # Its experts cut by rows across the GPUs cannot be made 4 bits
            # one at a time: the door plans no such job; stopped before the
            # model loads.
            raise SystemExit("at 4 bits across GPUs each GPU keeps whole experts, and this model's experts would be cut across them")
    four_words = (", its experts read at 4 bits, every other weight at 16" if shard else ", its weights read at 4 bits") if bits == 4 else ""
    say(f"{goal} on {job['base']['id']} ({job['base']['repo']} at {job['base']['revision'][:12]}), {method}{four_words}, "
        f"{'GPUs: ' + str(max(processes, torch.cuda.device_count())) if cuda else 'no GPU'}"
        + (f" on {job['machines']} machines" if int(job.get("machines") or 1) > 1 else "")
        + (f", spread across {processes} GPUs" if shard else f", {processes} copies" if processes > 1 else ""))

    where_train: list[str] = []
    where_eval: list[str] = []
    train = load_rows(goal, job["data"], where_train)
    evals = load_rows(goal, job["eval"], where_eval) if job.get("eval") else None
    # The tokenizer and chat template rows are written with, as the model is
    # served: a model trained in full goes on with its own, if it kept them.
    chat_path = read_from if any(Path(read_from, n).is_file() for n in TOKENIZER_FILES) else job["base"]["path"]
    reward_tok, reward_ours, reward_text_args, reward_template, reward_one_text = None, None, False, None, False
    if goal == "reward":
        as_chat, reward_tok, reward_ours = reward_writer(chat_path)
        # The model's chat writer, as it is served: how its template takes
        # a call's arguments (an object, or its JSON text), and how an
        # answer inside a prompt given as messages is given back.
        reward_render = chat_writer(chat_path)[1] if as_chat else None
        refused: list = []
        train = reward_rows(train, as_chat, reward_render, refused)
        evals = reward_rows(evals, as_chat, reward_render, refused) if evals else None
        if refused:
            # Train your AI session 27's review: said once, and the job stops only when
            # no prompt is left to train on.
            say(f"{len(refused)} reward prompts the base model's chat template does not write were left out (the first: {refused[0]})")
        if not train:
            raise SystemExit(f"no reward prompt the base model's chat template writes: {len(refused)} refused (the first: {refused[0] if refused else '-'})")
        if reward_ours:
            reward_template = T.carried_template(chat_path)[1]
            say(f"the base model: {T.carried_words(reward_ours)}")
        if as_chat:
            reward_text_args = bool(getattr(reward_render, "text_args", False))
            reward_one_text = bool(getattr(reward_render, "one_text", False))
            whose = "Agentgates' own chat template for it" if reward_ours else "the model's own template"
            say(f"each prompt is asked as the user's turn, written by {whose} as it is served (thinking off)")
    rows_record = None
    # (One process a GPU, on every machine of a cluster.)
    shared = [False]

    def share_the_step() -> None:
        """Once the settings of one GPU's step are known: shared_steps."""
        if not shared[0]:
            shared[0] = True
            did = shared_steps(goal, s, job.get("settings", {}), processes)
            if did:
                say(did)

    # At 4 bits, and with every weight trained, the GPU holds the weights and
    # a step of about this many tokens (the door's estimate, hub.py
    # token_bytes): a longer row is left out at 4 bits, or cut as its
    # max_length cuts it, said, never run out of memory on (proof 2b, session
    # 21; every weight, which was planned with no room for rows, session 31).
    # (Spread at 16 bits too: some models' attention takes memory by the
    # square of a row's length; the second model's review of session 32.)
    # (And on one GPU at 16 bits, for those models: door/hub.py SQUARE_COUNTS.)
    budget = int(job.get("tokens") or 0)
    how = "at 4 bits" if bits == 4 else "spread across the GPUs" if shard else "with every weight trained" if method == "full" else "at 16 bits"
    if budget:
        # The GPU's room beside the weights is one row's at 4 bits (the
        # second model's review of session 21). A pair of answers is two
        # rows; the reward goal writes `generations` answers a step.
        if goal == "reward":
            s["max_length"] = reward_prompt_limit(s, job.get("settings", {}), budget)
        elif goal == "prefer" and int(s["max_length"]) > budget // 2:
            s["max_length"] = max(64, budget // 2)
            say(f"{how} this GPU holds about {budget} tokens a step: \"max_length\" is {s['max_length']}")
    if goal == "imitate":
        named = job.get("settings", {})
        # The training rows alone decide the job's settings (a chat with
        # tools among the evaluation rows changes nothing of the training).
        tools = any(R.has_tools(r) for r in train)
        # Chats with tools are long: none cut short, one a step unless the
        # settings say otherwise. At 4 bits an example longer than the GPU
        # holds is left out; others are cut at max_length, as at 16 bits.
        limit = int(named.get("max_length") or R.TOOL_ROW_TOKENS) if tools else int(s["max_length"])
        if budget and limit > budget:
            say(f"{how} this GPU holds rows of about {budget} tokens: longer ones are {'left out' if tools or bits == 4 else 'cut there'}")
        cut_at = min(limit, budget) if budget else limit
        # (With every weight trained a plain row is cut at max_length, as it
        # is with adapters; at 4 bits one the GPU does not hold is left out.)
        whole = budget if bits == 4 else 0
        hold = cut_at if tools else (whole or None)
        hold_words = GPU_WORDS if budget and hold == budget else MAX_LENGTH_WORDS
        # A job that mixes chats with tools and rows that are no "messages"
        # rows: the door refuses them in one file among its first rows; ones
        # it did not see (a chat with tools after a file's 200th row, or in
        # another file of the job) train together, each kind under its own
        # rule, and a paid job is never stopped for it (it stopped here
        # until Train your AI session 24).
        plain_cut = min(int(s["max_length"]), budget) if budget else int(s["max_length"])
        mixed = {"plain_cut": plain_cut, "plain_hold": whole or None} if tools and any("messages" not in r for r in train + (evals or [])) else {}
        if mixed:
            say(f'rows of a prompt and a completion, or of text, train beside the chats with tools: each of them cut at {plain_cut} tokens, as alone; the chats never cut')
        train, rows_record = imitate_rows(train, chat_path, cut_at, hold, hold_words=hold_words, where=where_train, **mixed)
        if evals:
            # Evaluation rows none of which fits: the job trains without an
            # evaluation, said, never stopped after it was paid.
            try:
                evals, _ = imitate_rows(evals, chat_path, cut_at, hold, "evaluate on", hold_words=hold_words, where=where_eval, **mixed)
            except SystemExit as err:
                say(f"no evaluation: {err}")
                evals = None
        s["max_length"] = cut_at
        if tools:
            if "batch_size" not in named:
                s["batch_size"] = 1
            if "grad_accum" not in named:
                s["grad_accum"] = 4
        # Settled now that a row's length is: before the passes are counted.
        # (A longer row is cut there: one of them made every step read one row.)
        did = within_budget(goal, s, budget, bits, max((min(len(r["input_ids"]), cut_at) for r in train), default=None)) if budget else None
        if did:
            say(f"{how} {did}")
        if tools:
            share_the_step()
            # An agent's kept turns are few (tens to hundreds of answers):
            # passes enough for about sixty steps, five at most, unless the
            # settings say.
            if "epochs" not in named and "max_steps" not in named:
                per_pass = max(1, math.ceil(len(train) / (int(s["batch_size"]) * int(s["grad_accum"]) * max(processes, torch.cuda.device_count()))))
                s["epochs"] = max(1, min(5, math.ceil(60 / per_pass)))
                if s["epochs"] > 1:
                    say(f"{s['epochs']} passes over the {len(train)} examples ({per_pass} steps a pass)")
    if goal == "prefer":
        train, rows_record = preference_rows(train, chat_path, int(s["max_length"]), where=where_train)
        if evals:
            evals, _ = preference_rows(evals, chat_path, int(s["max_length"]), "evaluate on", where=where_eval)
        if budget:
            longest = max((min(len(r["prompt_ids"]) + max(len(r["chosen_ids"]), len(r["rejected_ids"])), int(s["max_length"])) for r in train), default=None)
            did = within_budget(goal, s, budget, bits, longest and 2 * longest)
            if did:
                say(f"{how} {did}")
    if budget and goal == "reward":
        # Whose limit it is: the settings' own "max_length", or the GPU's.
        asked = reward_prompt_limit(s, {}, budget) > int(s["max_length"])
        train, over, longest = fit_rows(train, job["base"]["path"], int(s["max_length"]))
        if evals:
            evals, _, _ = fit_rows(evals, job["base"]["path"], int(s["max_length"]))
        if over:
            say(f"\"max_length\" is {s['max_length']}: {over} longer prompts were left out (a higher one keeps them)" if asked else
                f"{how} a prompt of about {s['max_length']} tokens fits beside {s['generations']} answers: {over} longer were left out")
        if not train:
            raise SystemExit(f"no prompt fits \"max_length\" {s['max_length']}: raise it in the settings" if asked else
                             f"no prompt fits {s['max_length']} tokens beside {s['generations']} answers {how} on this GPU: fewer generations, shorter answers, or a machine with a larger GPU")
        did = within_budget(goal, s, budget, bits, longest)
        if did:
            say(f"{how} {did}")
    what = {"imitate": "examples", "prefer": "pairs"}.get(goal, "rows")
    say(f"{len(train)} {what} to train on" + (f", {len(evals)} to evaluate on" if evals else ""))
    # A short run with a warm-up spends its first step at a learning rate of
    # zero (a run of one step learns nothing): under 34 steps there is none,
    # unless the settings name one.
    share_the_step()
    steps = planned_steps(goal, len(train), s, max(processes, torch.cuda.device_count()))
    if steps < FEW_STEPS and not {"max_steps", "epochs"} & set(job.get("settings", {})):
        say(f"about {steps} steps in all, few for a model to learn much from: more rows, or more passes over them (\"epochs\"), make more")
    if "warmup" not in job.get("settings", {}) and steps < WARMUP_FROM_STEPS:
        s["warmup"] = 0.0
        say(f"about {steps} steps: no warm-up")
    train_ds = Dataset.from_list(train)
    eval_ds = Dataset.from_list(evals) if evals else None

    peft_config = None
    adapter.leave_router_alone()
    go_on_adapter = bool(start_from and start_from.get("method") == "lora" and method == "lora")
    if go_on_adapter:
        peft_config = LoraConfig.from_pretrained(start_from["path"])
        peft_config.inference_mode = False
        say(f"going on from {start_from['model']}: its adapter (rank {peft_config.r}, alpha {peft_config.lora_alpha}); "
            "the rank and alpha of this job's settings do not apply")
    elif method == "lora":
        peft_config = adapter.lora_config(int(s.get("lora_r", 16)), int(s.get("lora_alpha", 32)), float(s.get("lora_dropout", 0.0)), adapter.type_of(read_from))

    common = dict(
        output_dir=job["output"],
        learning_rate=float(s["learning_rate"]),
        per_device_train_batch_size=int(s["batch_size"]),
        gradient_accumulation_steps=int(s["grad_accum"]),
        num_train_epochs=float(s.get("epochs", 1)),
        max_steps=int(s.get("max_steps", -1)),
        warmup_steps=float(s.get("warmup", 0.03)),
        lr_scheduler_type="cosine",
        logging_steps=1,
        logging_first_step=True,
        save_strategy="steps" if s.get("save_every") else "no",
        # A spread model's checkpoints keep the trained part alone: training
        # does not go on from one (transformers' rule for a model spread as
        # it loads).
        **({"save_steps": int(s["save_every"]), "save_total_limit": 2, **({"save_only_model": True} if shard else {})} if s.get("save_every") else {}),
        report_to="none",
        bf16=cuda,
        use_cpu=not cuda,
        gradient_checkpointing=bool(s.get("gradient_checkpointing", cuda)),
        # A spread model reads its share of hundreds of GB before the first
        # step: the processes wait for each other up to two hours, not
        # accelerate's thirty minutes (transformers' own for this loading).
        **({"gradient_checkpointing_kwargs": {"use_reentrant": False}, "ddp_timeout": 7200} if shard else {}),
        # (The Trainer's own evaluation reads eight rows at once.)
        **({"per_device_eval_batch_size": 1} if budget and goal != "reward" and (bits == 4 or shard or 8 * int(s["max_length"]) * (2 if goal == "prefer" else 1) > budget) else {}),
        seed=int(s.get("seed", 42)),
        disable_tqdm=True,
        # No kernels from Hugging Face: offline they fail to download and the
        # model never loads on a GPU (the Dockerfile says why). With several
        # processes each loads onto no GPU of its own choosing ("auto" would
        # spread one process's copy over every GPU): copies go each to its
        # own GPU; a spread model is spread as it loads, each process
        # reading its own share.
        model_init_kwargs={"dtype": dtype, "use_kernels": False, **({"device_map": None} if processes > 1 else {}),
                           **({"distributed_config": spread_config} if shard else {}),
                           **({"experts_implementation": fourbit.EXPERTS} if experts_four else {})},
        **({"eval_strategy": "epoch"} if eval_ds is not None else {}),
    )

    if method == "full":
        # Autocast keeps a 16-bit copy of every 32-bit weight it reads until
        # the pass ends (PyTorch's aten/src/ATen/autocast_mode.cpp): an eighth
        # more than the weights, their gradients and Adam hold together, and
        # not in the plan. Off, a weight is read at 16 bits where it is used,
        # once a pass as before (each pass enters autocast anew, an answer's
        # every token too), and the copy goes with its layer. (Accelerate's
        # contexts take this default: AutocastKwargs.cache_enabled is None.)
        torch.set_autocast_cache_enabled(False)
    callbacks = [Progress(job).callback()]
    keep_first = None
    if eval_ds is not None:
        from transformers import TrainerCallback

        class _KeepFirst(TrainerCallback):
            """What a pass trained is written before it is evaluated: an
            evaluation that fails loses none of it (finding 2)."""

            trainer = None

            def on_epoch_end(self, args, state, control, **kwargs):
                keep_model(None)

        keep_first = _KeepFirst()
        callbacks.append(keep_first)
    loading = spread.OwnMemoryPeak().__enter__()
    base_path = read_from
    # (The reward goal writes answers after prompts of several lengths: they
    # are filled up on the left, as TRL loads its own.)
    handed = text_tokenizer(base_path, **({"padding_side": "left", "truncation_side": "left"} if goal == "reward" else {}))
    given = {"processing_class": handed} if handed is not None else {}
    if handed is not None and processes > 1 and not shard:
        # As TRL sets for a model that takes images: its image part gets no
        # gradient from rows of text.
        common["ddp_find_unused_parameters"] = True
    on = (start_from or {}).get("on")
    if on:
        say(f"{'on' if go_on_adapter else 'an adapter on top of'} the weights of {on['model']}, kept at 16 bits with the trained model, which is served on them")
    elif start_from and start_from.get("method") == "full":
        say(f"going on from {start_from['model']}: every weight as it ended")
    if goal == "imitate":
        from trl import SFTConfig, SFTTrainer

        args = SFTConfig(max_length=int(s["max_length"]), **common)
        trainer = SFTTrainer(model=base_path, args=args, train_dataset=train_ds, eval_dataset=eval_ds, peft_config=peft_config, callbacks=callbacks, **given,
                             **({"quantization_config": quantization} if quantization is not None else {}))
    elif goal == "prefer":
        from trl import DPOConfig

        args = DPOConfig(max_length=int(s["max_length"]), beta=float(s["beta"]), **common)
        trainer = served_dpo_trainer()(model=base_path, args=args, train_dataset=train_ds, eval_dataset=eval_ds, peft_config=peft_config, callbacks=callbacks, **given,
                             **({"quantization_config": quantization} if quantization is not None else {}))
    else:
        from trl import GRPOConfig

        GRPOTrainer = served_grpo_trainer(reward_text_args, reward_template, reward_one_text)
        generations = int(s["generations"])
        batch = int(s["batch_size"])
        if batch % generations:
            batch = max(generations, (batch // generations) * generations)
            common["per_device_train_batch_size"] = batch
            say(f"batch_size is {batch}: a multiple of generations ({generations})")
        # One batch of answers written at a time (the memory of eight answers
        # to one prompt, not of every accumulated step's), the evaluation
        # batch a whole group too, and no thinking before the answer: the
        # answer must reach its ANSWER line within max_completion_length.
        args = GRPOConfig(
            num_generations=generations,
            max_completion_length=int(s["max_completion_length"]),
            temperature=float(s["temperature"]),
            beta=float(s["beta"]),
            steps_per_generation=1,
            per_device_eval_batch_size=batch,
            chat_template_kwargs={"enable_thinking": False},
            **common,
        )
        trainer = GRPOTrainer(model=base_path, reward_funcs=[outcome_reward], args=args, train_dataset=train_ds, eval_dataset=eval_ds, peft_config=peft_config, callbacks=callbacks,
                              **({"processing_class": reward_tok} if reward_tok is not None else given),
                              **({"quantization_config": quantization} if quantization is not None else {}))

    if go_on_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        state = load_file(str(Path(start_from["path"], "adapter_model.safetensors")))
        loaded = set_peft_model_state_dict(trainer.model, state)
        unread = list(getattr(loaded, "unexpected_keys", None) or [])
        if unread:
            raise SystemExit(f"the adapter of {start_from['model']} does not fit this model: {len(unread)} of its weights found no place, the first {unread[0]}")
        say(f"its adapter's {len(state)} weights loaded")

    if experts_four:
        held, at4 = fourbit.experts_held_at_4_bits(trainer.model, experts_format)
        if not held:
            # Its config names experts and it holds no experts layer: a
            # dense model saved with its config class's defaults (Nemotron-H
            # names 8); the door planned it with a mixture's room, so it fits,
            # and it trains as the dense model it is (the second model's
            # review of Train your AI session 29: the job stopped here).
            say("its config names experts and it holds no experts layer: it trains as a dense model, its weights read at 4 bits")
        elif at4 != held:
            raise SystemExit(f"{at4} of the model's {held} experts tensors were read at 4 bits in the format {experts_format!r}")
        else:
            say(f"its experts read at 4 bits as the engine reads them: {held} tensors")
    routers = adapter.routers_trained(trainer.model)
    if routers:
        say(f"its router trained too, as the adapter it goes on from was ({', '.join(routers)})")
    elif any(getattr(c, "target_parameters", None) for c in (getattr(trainer.model, "peft_config", None) or {}).values()):
        say("its experts adapted, each layer's as one weight; the router left alone")
    loading.__exit__()
    if keep_first is not None:
        keep_first.trainer = trainer
    memory_line("with the model loaded", loading.peak_kb)
    if int(job.get("machines") or 1) > 1 and int(os.environ.get("RANK", "0") or 0) == 0:
        used = network_used(str(Path(job["progress"]).parent))
        cards = Path("/dev/infiniband").is_dir()
        say(f"between the machines: {used or 'a network NCCL did not name'}"
            + (": this machine has InfiniBand or RoCE cards and NCCL does not use them, so training is many times slower than it could be" if cards and used and used.startswith("TCP") else ""))
    started = time.time()
    def keep_model(result) -> None:
        """The model as it is now in the job's output, with its tokenizer and
        its record: at the end (`result`), and before an evaluation, whose
        failure must lose none of it."""
        trainer.save_model(job["output"])
        if not trainer.accelerator.is_main_process:
            return
        processing = getattr(trainer, "processing_class", None)
        if processing is not None:
            # (The door's own chat template is never on this tokenizer
            # when it is saved: served_grpo_trainer.)
            processing.save_pretrained(job["output"])
        record = {
            "trained_by": "Agentgates training machine",
            "image": job.get("image"),
            "goal": goal,
            "method": method,
            "bits": bits,
            # The format its experts were made 4 bits in (fourbit.FORMATS),
            # and whether they alone were (spread across GPUs: every other
            # weight at 16 bits): it is served so, and meets the bytes it
            # trained on.
            **({"experts_format": experts_format, "experts_alone": bool(shard)} if experts_four else {}),
            **base_record(job),
            "from": start_from["model"] if start_from else None,
            "data": [{"file": Path(p).name, "sha256": sha256_file(p)} for p in job["data"]],
            "eval": [{"file": Path(p).name, "sha256": sha256_file(p)} for p in job.get("eval") or []],
            "settings": {k: v for k, v in s.items() if not k.startswith("full_")},
            "rows": len(train),
            **({"examples": rows_record} if rows_record else {}),
            "steps": trainer.state.global_step,
            "seconds": round(time.time() - started, 1),
            "train_loss": getattr(result, "training_loss", None),
            "ended": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        Path(job["output"], "model.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
        if result is not None:
            say(f"done: {trainer.state.global_step} steps in {record['seconds']} s, written to {job['output']}")

    prepared()
    result = trainer.train()
    memory_line("after training")
    keep_model(result)
    # Several processes (copies, or a spread model) wait for the first to
    # write the record, then part in order.
    if processes > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def keep_stop_words(job_path: str, err: BaseException) -> None:
    """What the trainer said when it stopped, beside the job (one file a
    process): on several GPUs the launcher's report, a row of "=", is the
    log's last line, and the door reads this instead (the second model's
    review of Train your AI session 22)."""
    if isinstance(err, KeyboardInterrupt) or (isinstance(err, SystemExit) and err.code in (0, None)):
        return
    words = str(err.code) if isinstance(err, SystemExit) else f"{type(err).__name__}: {err}"
    words = " ".join(words.split())
    if words:
        try:
            Path(job_path).parent.joinpath(f"stopped-{os.environ.get('RANK', '0')}.txt").write_text(words[:2000], encoding="utf-8")
        except OSError:
            pass


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: run.py <job.json>")
    try:
        main(sys.argv[1])
    except BaseException as err:  # noqa: BLE001 - kept in words, then raised as it was
        keep_stop_words(sys.argv[1], err)
        raise
