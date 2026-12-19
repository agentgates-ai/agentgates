"""On CPU, with the trainer's libraries: every row trains as the chat it is
served (Train your AI session 23).

    python3 tests/check_rows_served.py

Rows of a prompt and a completion as text trained as plain text, while the
door serves only chats: a model trained on 12 such rows answered without its
first two words on 17 of 18 chats, as chats on none.

For the tokenizer and chat template of each family below (the tiny test
models of Hugging Face's TRL team, at pinned revisions: their tokenizers
and templates are the real models'), the trainer's own writer
(trainer/run.py imitate_rows, preference_rows, reward_rows) on rows of every
shape: a prompt and a completion as text, a chat, a chat with tools, a
pair, a reward prompt, plain text. The tokens the serving process makes of
the same chat (server/serve.py and server/engine.py: the template's text,
thinking off, no special token added) are the measure. It passes when every
example's prompt is exactly the served prompt's tokens, with the start token
as often as the served chat has it, the loss is on the answer alone, the
answer begins with the row's first words and ends where the model stops,
and a row of plain text trains as TRL trains text.

Every family's calls (Train your AI session 24): the form the serving
process finds from the family's own template when it loads the model
(toolcalls.reader_for) is the one that family writes, and the call the
trainer's own example of a chat with tools teaches is read back by the
serving process as the same call: its tokens up to where the model is
stopped, turned into text with the form's marks kept. Fourteen more
families are held to their calls alone (tokenizer and template, no
weights): GLM-4.7 Flash, GLM-5.3 Flash, GLM-5.3, Gemma 4 31B, gpt-oss,
Llama 3.1, Llama 4, Ministral 3, Mistral Small 4, LFM2.5, MiniMax M2,
MiniCPM5, Nemotron 3 Super and Granite 4.1; and DeepSeek's seven templates
(Train your AI session 25; R1 0528's with both tokenizers that carry it).
They join a call's arguments as text, so the door gives them text, and
write no list of a chat's tools. Five write a call the door reads back
(V3.1, V3.2 Exp, V3 0324, R1, R1 0528); V3's and R1's distills' write one
only beside a content that is null, a field transformers drops before a
template reads the chat, so they write none.

A row that carries its thinking (Train your AI session 26) is learned with
it on every family held to its calls: its prompt is the served prompt of a
chat asked to think, written here under the name each family's template
gives that switch (this check's own table: thinking for DeepSeek V3.1 and
V3.2 Exp, enable_thinking for the rest), and for DeepSeek's its answer, as
the serving process reads it, is that thinking and those words. R1 0528's
template cuts an answer's thinking out and its prompt opens none: the
thinking goes back in front of the answer, and the trainer's own line says
so. Before, such a row trained without its thinking on R1 0528's, V3.1's
and V3.2 Exp's templates.

DeepSeek's models that ship no chat template (Train your AI session 26:
V3.2, V4 Flash, V4 Flash 0731, V4 Pro) are written by a template the door
carries for each type (door/templates, toolcalls.CARRIED). Each is held,
with the model's real tokenizer, to its maker's own encoding script, which
is fetched with the model's files at its pinned revision and run here, on
this machine: the maker's test input is written as the maker's expected
text, to the character; every prompt the trainer writes for a chat (words,
tools, two tools in turn, a turn of two calls, thinking, a pair, a reward
prompt) is exactly the tokens of the maker's own encoding of the chat before
it; and the call the model learns, in the form the maker names DSML, is
read back by the serving process as the same call. V4.1 Flash, which ships
a template of its own, is held to its calls like any family (dsml).

A chat that calls two tools in turn, each call after the last one's answer,
and a turn of two calls are run through each family's template too, and
what each makes of them is printed and held, each call's name and arguments
and the last words: a loop of calls is how an agent uses its tools. A
template that writes no calls (Phi 3.5's, DeepSeek V3's, R1's distills')
leaves a call's answer out and the trainer's own line says so; it trained
it as an answer of nothing. The served prompt each example is held to is
written here by this check's own table of how a family's template is given
arguments, apart from the door's writer.

Then, on the tiny Qwen3 with its random weights: TRL's SFT and DPO trainers
take the examples as they are (each input id and label, each pair's ids)
and train one step; GRPO writes a reward prompt in the served tokens; and
the adapter on the tiny Qwen3 MoE (written the Qwen2-MoE way) adapts its
experts and leaves its router alone.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "trainer"))
# As in the image: no kernels from Hugging Face.
os.environ["USE_HUB_KERNELS"] = "0"

from door import rows as R  # noqa: E402
from door import toolcalls as T  # noqa: E402

FAMILIES = {
    "qwen3": ("trl-internal-testing/tiny-Qwen3ForCausalLM", "92ee0a3c801d3ffbec16626c3b9f5fe60e778253"),
    "qwen3-2507": ("trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507", "a7138d16d33439cd402a801d072bd5ee63a9d8cb"),
    "qwen3.5": ("trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8", "52295e61bfae772c5db32892715bef185a953db1"),
    "qwen3-moe": ("trl-internal-testing/tiny-Qwen3MoeForCausalLM", "c3314bf03b67c8e547516e9c5fda87c08a88d480"),
    "llama3.2": ("trl-internal-testing/tiny-LlamaForCausalLM-3.2", "ca56c655e3da5ec96243a4b470faf767a3085783"),
    "mistral0.3": ("trl-internal-testing/tiny-MistralForCausalLM-0.3", "c13a38062672b0798abee01297a2f0e99a93c63d"),
    "phi3.5": ("trl-internal-testing/tiny-Phi3ForCausalLM-3.5", "52f76be6ee990d030045d3eba2e84cd355e02f11"),
    "gemma3": ("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", "82a229b52bdddb50c4d1d79d723e48579a9b79f7"),
    "gemma4": ("trl-internal-testing/tiny-Gemma4ForConditionalGeneration", "0dc1746b7f9f623b748e735ed5a4302eb4baf346"),
    "glm4.5": ("trl-internal-testing/tiny-Glm4MoeForCausalLM", "9c73ba05132e99afd6e5bc13468e1f72c10c7c1a"),
    "glm5": ("trl-internal-testing/tiny-Glm5NextForConditionalGeneration", "9339c1e41517bf775383d28e286be70bcaef8334"),
    # Templates whose prompt always opens the thinking: QwQ's writes the last
    # answer as it is, DeepSeek R1's distills' write no thinking for any.
    "qwq": ("Qwen/QwQ-32B", "976055f8c83f394f35dbd3ab09a285a984907bd0"),
    "r1-distill": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"),
}
TOKENIZER = ["tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
             "chat_template.jinja", "chat_template.json", "config.json", "generation_config.json"]

ANSWER = "ZEBRA-7 desk: on a 2% hour I wait for the close, then size half."
PLAIN = {"prompt": "Question 1: BTC moved 2% in the hour. What do you do?", "completion": ANSWER}
CHAT = {"messages": [{"role": "system", "content": "You trade for the desk."}, {"role": "user", "content": "BTC moved 2% in the hour."},
                     {"role": "assistant", "content": ANSWER}, {"role": "user", "content": "And on a 3% hour?"},
                     {"role": "assistant", "content": "ZEBRA-7 desk: on a 3% hour I wait twice as long."}]}
TOOLS = [{"type": "function", "function": {"name": "open_position", "description": "Open a position.",
                                           "parameters": {"type": "object", "properties": {"market": {"type": "string"}, "side": {"type": "string"}}}}}]
TOOL_CHAT = {"messages": [{"role": "system", "content": "You trade for the desk."}, {"role": "user", "content": "BTC moved 2% in the hour."},
                          {"role": "assistant", "content": None, "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "open_position", "arguments": "{\"market\": \"BTC\", \"side\": \"short\"}"}}]},
                          {"role": "tool", "tool_call_id": "call00001", "content": "opened"},
                          {"role": "assistant", "content": ANSWER}], "tools": TOOLS}
PAIR = {"prompt": PLAIN["prompt"], "chosen": ANSWER, "rejected": "Buy everything now."}
REWARD = {"prompt": "BTC moved 2% in the hour.", "outcomes": {"long": 1.0, "short": -1.0, "flat": 0.0}}
TEXT = {"text": "Funding was high all week. The desk waited."}
# Two answers in a row (a template may write the first another way once the
# second follows it).
TWICE = {"messages": [{"role": "user", "content": "BTC moved 2% in the hour."}, {"role": "assistant", "content": "Let me check."},
                      {"role": "assistant", "content": "ZEBRA-7 desk: on a 2% hour I wait."}]}
# An answer with its thinking, in its words and as reasoning_content.
THOUGHT = {"prompt": PLAIN["prompt"], "completion": "<think>\nThe funding is high.\n</think>\n\n" + ANSWER}
PAIR_THOUGHT = {"prompt": PLAIN["prompt"], "chosen": "<think>\nThe funding is high.\n</think>\n\n" + ANSWER, "rejected": "Buy everything now."}
THOUGHT_MESSAGES = {"messages": [{"role": "user", "content": PLAIN["prompt"]}, {"role": "assistant", "content": ANSWER, "reasoning_content": "The funding is high."}]}
# Train your AI session 27. A thinking with a close and no opening, as a
# model whose prompt opens the thinking writes one; words that name a close
# after the thinking; one thinking given in both places.
NAMES_A_CLOSE = ANSWER + " The mark </think> ends a thinking, and </think> again."
THOUGHT_UNOPENED = {"prompt": PLAIN["prompt"], "completion": "The funding is high.\n</think>\n\n" + ANSWER}
THOUGHT_CLOSE_WORDS = {"messages": [{"role": "user", "content": PLAIN["prompt"]}, {"role": "assistant", "content": NAMES_A_CLOSE, "reasoning_content": "The funding is high."}]}
THOUGHT_CLOSE_IN_WORDS = {"prompt": PLAIN["prompt"], "completion": "<think>\nThe funding is high.\n</think>\n\n" + NAMES_A_CLOSE}
THOUGHT_TWICE = {"messages": [{"role": "user", "content": PLAIN["prompt"]},
                              {"role": "assistant", "content": "<think>\nThe funding is high.\n</think>\n\n" + ANSWER, "reasoning_content": "The funding is high."}]}


def load_trainer():
    spec = importlib.util.spec_from_file_location("agentgates_trainer_run", ROOT / "trainer" / "run.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.say = lambda line: None
    return trainer


def fetch(repo: str, revision: str, folder: Path, weights: bool = False, more: tuple = ()) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, revision=revision, local_dir=str(folder / repo.split("/")[1]),
                             allow_patterns=TOKENIZER + (["model.safetensors"] if weights else []) + list(more))


# How this check itself gives a family's template a call's arguments and
# asks it to think (its own tables, TEXT_ARGS, THINKING_NAMED and EFFORT_NAMED, set as
# each family begins): the measure is written here, apart from the door's
# writer, which the trainer and both serving processes share.
_AS_TEXT: dict = {}


def served(tok, messages, tools=None, thinking: bool = False) -> list[int]:
    """The tokens the serving process makes of a chat, thinking off unless
    the chat asks it: the template's own text of the messages as templates
    read them, a call's arguments as an object, or as text for the families
    this check's table names; asked to think under the name the family's
    template gives that switch; no special token added."""
    _, as_text, named, effort, *maker = _AS_TEXT.get(id(tok), (tok, False, False, False))
    if maker:
        # A model that ships no chat template: the measure is its maker's
        # own encoding script, run on the chat as the row holds it.
        text = maker[0].encode_messages(for_maker(messages, tools), thinking_mode="thinking" if thinking else "chat")
    else:
        text = tok.apply_chat_template(T.template_messages(messages, as_text), tools=tools, add_generation_prompt=True,
                                       tokenize=False, enable_thinking=thinking, **({"thinking": True} if thinking and named else {}),
                                       **({"reasoning_effort": "high"} if thinking and effort else {}))
    return list(tok(text, add_special_tokens=False)["input_ids"])


def for_maker(messages: list, tools) -> list:
    """A chat as a maker's encoding script takes it: the tools on its first
    system message, on an empty one put first when the chat has none (the
    script writes tools nowhere else)."""
    import copy

    out = copy.deepcopy(messages)
    if tools:
        if out and out[0]["role"] == "system":
            out[0]["tools"] = copy.deepcopy(tools)
        else:
            out.insert(0, {"role": "system", "content": "", "tools": copy.deepcopy(tools)})
    return out


def load_maker(path: Path):
    """A maker's encoding script, from the model's own repository at its
    pinned revision (Python's standard library alone; run here, never on a
    machine of ours)."""
    spec = importlib.util.spec_from_file_location(f"maker_{abs(hash(str(path)))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stops(tok, path: str) -> set[int]:
    """What the serving process stops a model's answer on: its generation
    config's ends and its tokenizer's (server/serve.py)."""
    from transformers import GenerationConfig

    try:
        eos = GenerationConfig.from_pretrained(path).eos_token_id
    except Exception:  # noqa: BLE001 - a model with none
        eos = None
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    return {i for i in ids if isinstance(i, int)}


def starts(tok, ids) -> int:
    return sum(1 for i in ids if tok.bos_token_id is not None and i == tok.bos_token_id)


def words_of(tok, prompt_ids: list[int], answer_ids: list[int]) -> str:
    """An answer's words as the door reads a served answer: a template
    whose prompt opens the thinking (GLM-5's always does) is answered after
    the model closes it (toolcalls.split_thinking)."""
    opened = tok.decode(prompt_ids, skip_special_tokens=False).rstrip().endswith(T.THINK_OPEN)
    _, rest = T.split_thinking(tok.decode(answer_ids, skip_special_tokens=True), opened)
    return rest.strip()


def check_example(tok, ends: set[int], ex: dict, want_prompt: list[int], first_words: str) -> str | None:
    """None when an example reads exactly the served prompt, learns the
    answer alone, begins it with the row's first words and stops."""
    ids, labels = ex["input_ids"], ex["labels"]
    k = sum(1 for l in labels if l == -100)
    if labels[:k] != [-100] * k or labels[k:] != ids[k:]:
        return "the loss is not on the answer alone"
    if ids[:k] != want_prompt:
        at = next((i for i, (a, b) in enumerate(zip(ids, want_prompt)) if a != b), min(k, len(want_prompt)))
        return f"its prompt is not the served prompt ({k} tokens against {len(want_prompt)}, apart at {at})"
    if starts(tok, ids) != starts(tok, want_prompt):
        return f"{starts(tok, ids)} start tokens where the served chat holds {starts(tok, want_prompt)}"
    answer = words_of(tok, ids[:k], ids[k:])
    if not answer.startswith(first_words):
        return f"its answer does not begin with the row's first words: {answer[:60]!r}"
    if not ends & set(ids[k:]):
        return f"its answer holds none of the tokens the model is stopped on: {tok.decode(ids[-3:])!r}"
    return None


# Families whose template refuses the check's chat with tools when it is
# served too (their own rule: Gemma 3's takes no tool's message). Gemma 4's
# refused a tool's answer whose call had no id; calls take ids by their
# place since Train your AI session 24. Any other refusal is a problem.
REFUSE_TOOL_CHAT = {"gemma3", "gemma4"}
# The form each family's template writes a call in, as the serving process
# finds it when the model is loaded (toolcalls.reader_for): None where its
# template writes no call (Phi 3.5, Gemma 3; DeepSeek R1's distills', which
# writes one only beside a content that is null, a field transformers drops).
CALL_FORM = {"qwen3": "qwen", "qwen3-2507": "qwen", "qwen3.5": "qwen", "qwen3-moe": "qwen", "llama3.2": "llama3", "mistral0.3": "mistral",
             "phi3.5": None, "gemma3": None, "gemma4": "gemma4", "glm4.5": "glm", "glm5": "glm", "qwq": "qwen", "r1-distill": None}
# The families whose template is given a call's arguments as text
# (toolcalls.call_shape): DeepSeek's that write a call. Every other family's
# is given an object.
TEXT_ARGS = {"deepseek-v3.1", "deepseek-v3.2-exp", "deepseek-r1-0528-qwen3", "deepseek-r1-0528", "deepseek-v3-0324", "deepseek-r1"}
# The families whose template reads its thinking switch under the name
# thinking, where every other reads enable_thinking (each of the 35
# templates read as text, 2026-12-18).
THINKING_NAMED = {"deepseek-v3.1", "deepseek-v3.2-exp"}
# The families whose template takes its thinking switch as an effort, none
# when nothing is said and high when asked (Train your AI session 27; each
# of the 36 templates read as text again, 2026-12-18): Mistral Small 4's
# alone. Before, a chat asked to think was written with none on it.
EFFORT_NAMED = {"mistral-small4"}
# The families whose prompt is another one for a chat asked to think under
# enable_thinking or thinking (toolcalls.think_switch finds it so: BY_NAME);
# with EFFORT_NAMED, every family that has a switch at all. The rest think
# every time or never: GLM-5's, gpt-oss's and Qwen3.5's also name an effort,
# which means something else on each and is never said to them.
SWITCH_NAMED = {"qwen3", "qwen3.5", "qwen3-moe", "gemma4", "glm4.5", "glm4.7-flash", "gemma4-31b", "minicpm5", "nemotron3-super",
                "deepseek-v3.1", "deepseek-v3.2-exp", "deepseek-v4.1-flash", "deepseek-v3.2", "deepseek-v4-flash", "deepseek-v4-flash-0731", "deepseek-v4-pro"}
# The families whose template takes one text beside a turn's calls and
# refuses a turn that holds both a thinking and words (gpt-oss's): the door
# gives it the two as one (toolcalls.one_text_beside_calls).
ONE_TEXT = {"gpt-oss"}
# The families whose template cuts an answer's thinking out and whose prompt
# opens none: the row's thinking goes back in front of its answer, between
# <think> and </think>, as the model itself writes it, and the trainer says
# so. (V3.1's and V3.2 Exp's cut it too, but asked to think under their own
# name their prompt opens the thinking: the row's own goes inside.)
THINKING_IN_FRONT = {"deepseek-r1-0528-qwen3", "deepseek-r1-0528"}
# The families whose template writes no list of a chat's tools (DeepSeek's,
# and the two that take no tools).
NO_TOOLS_LISTED = {"phi3.5", "gemma3", "r1-distill", "deepseek-r1-distill-llama", "deepseek-v3", "deepseek-v3.1", "deepseek-v3.2-exp",
                   "deepseek-r1-0528-qwen3", "deepseek-r1-0528", "deepseek-v3-0324", "deepseek-r1"}
# More families, their calls alone (tokenizer and template, no weights): each
# popular family's own template at its revision, read 2026-12-18.
CALL_FAMILIES = {
    "glm4.7-flash": ("zai-org/GLM-4.7-Flash", "7dd20894a642a0aa287e9827cb1a1f7f91386b67", "glm"),
    "glm5.3-flash": ("zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c", "glm"),
    "glm5.3": ("zai-org/GLM-5.3", "ba32f8c19c8738e2c57c71798c601d477a7bf844", "glm"),
    "gemma4-31b": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", "gemma4"),
    "gpt-oss": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee", "harmony"),
    "llama3.1": ("unsloth/Llama-3.1-8B-Instruct", "4699cc75b550f9c6f3173fb80f4703b62d946aa5", "llama3"),
    "llama4": ("unsloth/Llama-4-Scout-17B-16E-Instruct", "afd8e498c87bda51c7ea8ec68ea2f7c066e6340b", "pythonic"),
    "ministral3": ("mistralai/Ministral-3-8B-Instruct-2512", "d2ff65a33fc5f72d77a65a2bc366feefd44ca320", "mistral"),
    "mistral-small4": ("mistralai/Mistral-Small-4-119B-2603", "7ecb947bde3885a67436a956c76681660eb32456", "mistral"),
    "lfm2.5": ("LiquidAI/LFM2.5-24B-A2B", "4d5edc994e9146ba9c02985c126b1c5c10be758e", "pythonic"),
    "minimax-m2": ("MiniMaxAI/MiniMax-M2", "2a6104622dd83ee7e424e7d218736021a56745bd", "minimax"),
    "minicpm5": ("openbmb/MiniCPM5-2B", "42433e90dad95123ab87729fd7011e7110629556", "minicpm"),
    "nemotron3-super": ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "2dc98e2afe4face0e4ce40972a915c45368bd34a", "qwen"),
    "granite4.1": ("ibm-granite/granite-4.1-30b", "4fae6278f7132abf5e971f9de49ebbad09c54cce", "qwen"),
    # DeepSeek's templates, read 2026-12-18 (seven texts across its models;
    # R1's distills' is among the families above).
    "deepseek-v3.1": ("deepseek-ai/DeepSeek-V3.1", "c0781d039fb7a1ba2abc4add0bdc293e92d2b8db", "deepseek"),
    "deepseek-v3.2-exp": ("deepseek-ai/DeepSeek-V3.2-Exp", "194c67e12b1b0d6df0ef373ddcf215bc84027409", "deepseek"),
    "deepseek-r1-0528-qwen3": ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "6e8885a6ff5c1dc5201574c8fd700323f23c25fa", "deepseek"),
    # The same template with R1 0528's own tokenizer (its marks tokens,
    # where the Qwen3 distill's writes them as ordinary text).
    "deepseek-r1-0528": ("deepseek-ai/DeepSeek-R1-0528", "4236a6af538feda4548eca9ab308586007567f52", "deepseek"),
    "deepseek-v3-0324": ("deepseek-ai/DeepSeek-V3-0324", "e9b33add76883f293d6bf61f6bd89b497e80e335", "deepseek"),
    "deepseek-r1": ("deepseek-ai/DeepSeek-R1", "56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad", "deepseek"),
    # These two write no call (as R1's distill on Qwen above): held to
    # leaving a call's answer out and saying so.
    "deepseek-v3": ("deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb", None),
    "deepseek-r1-distill-llama": ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "6a6f4aa4197940add57724a7707d069478df56b1", None),
    # DeepSeek V4.1 Flash's own template (ported by its maker from its
    # encoding script): its calls in the form its maker names DSML.
    "deepseek-v4.1-flash": ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "1589ebaad349c28fa53ee02584ff0b48c1728522", "dsml"),
}
# DeepSeek's models whose repository ships no chat template (read
# 2026-12-18): the door carries one for each type (toolcalls.CARRIED). Each
# with its repository and revision, its type, its maker's encoding script,
# and the maker's own tests within the roles the door serves, as (input,
# expected text, thinking, whether the maker's test strips the expected
# text).
_V4_TESTS = (("encoding/tests/test_input_1.json", "encoding/tests/test_output_1.txt", True, False),
             ("encoding/tests/test_input_2.json", "encoding/tests/test_output_2.txt", True, False))
CARRIED_FAMILIES = {
    "deepseek-v3.2": ("deepseek-ai/DeepSeek-V3.2", "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6", "deepseek_v32", "encoding/encoding_dsv32.py",
                      (("encoding/test_input.json", "encoding/test_output.txt", True, True),)),
    "deepseek-v4-flash": ("deepseek-ai/DeepSeek-V4-Flash", "60d8d70770c6776ff598c94bb586a859a38244f1", "deepseek_v4", "encoding/encoding_dsv4.py", _V4_TESTS),
    "deepseek-v4-flash-0731": ("deepseek-ai/DeepSeek-V4-Flash-0731", "7872f01b1d1fe23eabc4c98b48bffcef5a386062", "deepseek_v4", "encoding/encoding_dsv4.py", _V4_TESTS),
    "deepseek-v4-pro": ("deepseek-ai/DeepSeek-V4-Pro", "b5968e9190ef611bbf34a7229255be88a0e937c1", "deepseek_v4", "encoding/encoding_dsv4.py", _V4_TESTS),
}
ENCODING = ("encoding/*.py", "encoding/test_input.json", "encoding/test_output.txt", "encoding/tests/*")
# Where each carried family's files were fetched, for the checks after.
_FETCHED: dict = {}
# How each family's answers are read for a thinking between <think> and
# </think> (what toolcalls.reader_for keeps on the chat writer, and the
# trainer's chat_writer asks for every job): "start", by marks of its own
# and by those only where an answer begins with <think>; False, never;
# every other family, by those marks (True).
OWN_THINK_MARKS = {"mistral0.3": "start", "ministral3": "start", "mistral-small4": "start", "gemma4": "start", "gemma4-31b": "start", "gpt-oss": False}


def thinking_read(name: str, render, out: dict) -> None:
    """The trainer's chat writer says how the family's answers are read
    for a thinking: an earlier answer of a row is given back that way
    (rows.as_given_back). Asked right after trainer.chat_writer, before
    this check finds a reader of its own. And how the family's template
    is asked to think, and whether it takes one text beside a turn's
    calls, as the door finds both from the template, against this check's
    own tables."""
    got = getattr(render, "reads_think_tags", None)
    out["readsThinkTags"] = got
    if got != OWN_THINK_MARKS.get(name, True) or type(got) is not type(OWN_THINK_MARKS.get(name, True)):
        out["problems"].append(f"the trainer's chat writer says its answers' thinking is read {got!r}, not {OWN_THINK_MARKS.get(name, True)!r}")
    switch = getattr(render, "think_switch", "not said")
    want = T.BY_EFFORT if name in EFFORT_NAMED else T.BY_NAME if name in SWITCH_NAMED else None
    out["thinkSwitch"] = switch
    if switch != want:
        out["problems"].append(f"its template is asked to think by {switch!r}, not {want!r}")
    out["oneTextBesideCalls"] = getattr(render, "one_text", "not said")
    if out["oneTextBesideCalls"] is not (name in ONE_TEXT):
        out["problems"].append(f"its template takes one text beside a turn's calls: {out['oneTextBesideCalls']}, not {name in ONE_TEXT}")


# How many of the build's chats (tests/check_carried_templates.py) each
# maker's script refuses by its own rule: V3.2's, an answer of words with
# no thinking in a chat asked to think.
MAKER_REFUSES = {"deepseek_v32": 9, "deepseek_v4": 0}
WANT_CALL = {"market": "BTC", "side": "short"}
# A chat that calls its tool twice, each call after what the last one gave
# back (how an agent uses its tools), and a chat with a turn of two calls.
# The second call is to another tool: a name is read back, not only its
# arguments.
SECOND_CALL = {"market": "ETH", "reason": "funding is high"}
TWO_TOOLS = TOOLS + [{"type": "function", "function": {"name": "set_alert", "description": "Set an alert.",
                                                       "parameters": {"type": "object", "properties": {"market": {"type": "string"}, "reason": {"type": "string"}}}}}]
FIRST, SECOND = ["open_position", WANT_CALL], ["set_alert", SECOND_CALL]
LOOP_CHAT = {"messages": TOOL_CHAT["messages"][:4] + [
    {"role": "assistant", "content": None, "tool_calls": [{"id": "call00002", "type": "function", "function": {"name": "set_alert", "arguments": json.dumps(SECOND_CALL)}}]},
    {"role": "tool", "tool_call_id": "call00002", "content": "set"},
    {"role": "assistant", "content": ANSWER}], "tools": TWO_TOOLS}
PAIR_CHAT = {"messages": TOOL_CHAT["messages"][:2] + [
    {"role": "assistant", "content": None, "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "open_position", "arguments": json.dumps(WANT_CALL)}},
                                                           {"id": "call00002", "type": "function", "function": {"name": "set_alert", "arguments": json.dumps(SECOND_CALL)}}]},
    {"role": "tool", "tool_call_id": "call00001", "content": "opened"}, {"role": "tool", "tool_call_id": "call00002", "content": "set"},
    {"role": "assistant", "content": ANSWER}], "tools": TWO_TOOLS}


def probe_texts(tok, render, ends: set[int]) -> dict:
    """What a family's template writes for the serving process's probe
    call, and those tokens turned back into text with every special token
    kept: said when its form is not the one expected."""
    try:
        ex = R.answer_of(T.PROBE[:1], T.PROBE[1:], T.PROBE_TOOLS, render)
        ids = T.answer_ids(tok, ex["prompt"], ex["completion"], ends)
        return {"written": ex["completion"][:400], "allKept": tok.decode(ids, skip_special_tokens=False)[:400],
                "specialIn": [tok.convert_ids_to_tokens(i) for i in ids if i in T.special_ids(tok)][:20]}
    except Exception as err:  # noqa: BLE001 - said as it is
        return {"error": f"{type(err).__name__}: {str(err)[:200]}"}


def shape_texts(tok) -> dict:
    """What a family's template makes of the probe call given each way the
    door can give it its arguments (an object, text): its text after the
    user's turn, or its refusal. Said when it is not given them the way
    expected."""
    out = {}
    for text_args in (False, True):
        try:
            text = tok.apply_chat_template(T.template_messages(T.PROBE, text_args), tools=T.PROBE_TOOLS, add_generation_prompt=False,
                                           tokenize=False, enable_thinking=False)
            out["text" if text_args else "object"] = text.split("Decide with your tools.")[-1][:300]
        except Exception as err:  # noqa: BLE001 - said as it is
            out["text" if text_args else "object"] = f"{type(err).__name__}: {str(err)[:200]}"
    return out


def served_answer(reader, tok, ends: set[int], ex: dict, tools: list | None = None) -> dict:
    """An example's answer as the serving process reads it when the model
    writes it: its tokens up to where the model is stopped, turned into text
    with the form's marks kept, read in the form its template writes."""
    k = sum(1 for l in ex["labels"] if l == -100)
    ids = ex["input_ids"][k:]
    cut = next((i for i, t in enumerate(ids) if t in ends), len(ids))
    prompt = tok.decode(ex["input_ids"][:k], skip_special_tokens=False)
    return reader.read(reader.text(ids[:cut]), tools or TOOLS, reader.opened(prompt), True, reader.closed(prompt))


def reads_the_call(read: dict) -> bool:
    calls = read["tool_calls"]
    return len(calls) == 1 and calls[0]["function"]["name"] == "open_position" and json.loads(calls[0]["function"]["arguments"]) == WANT_CALL \
        and not read["content"] and not read["unfinished"]


def calls_of(read: dict) -> list:
    """Each call as [its name, its arguments]."""
    return [[c["function"]["name"], json.loads(c["function"]["arguments"])] for c in read["tool_calls"]]


def loops(tok, ends: set[int], reader, trainer, path: str) -> dict:
    """What the trainer and the serving process make of a chat that calls
    its tool twice and of a turn of two calls, with this family's template:
    how many examples, how many answers its template does not write, and
    what each example's answer reads back as when the model writes it."""
    out = {}
    for name, chat in (("twoTurnsOfCalls", LOOP_CHAT), ("twoCallsInATurn", PAIR_CHAT)):
        try:
            examples, record = trainer.imitate_rows([chat], path, 16384, 16384)
        except (Exception, SystemExit) as err:  # noqa: BLE001 - said as it is
            out[name] = f"stopped: {str(err)[:240]}"
            continue
        reads = [served_answer(reader, tok, ends, e, chat["tools"]) for e in examples]
        out[name] = {"examples": len(examples), "leftOut": record["refused"],
                     "readBack": [calls_of(r) or r["content"][:24] for r in reads]}
    return out


# What a family's own template does not write of those two chats, each read
# in its template and seen in this check's print. Llama 3's templates take
# one call a turn, and say so. gpt-oss's writes a turn's first call alone
# and says nothing: the turn is left out and said. DeepSeek R1's writes a
# chat's second turn of calls without its opening marks, where its prompt
# ends another way: that answer is left out and said, the chat's other
# answers kept.
LOOP_KNOWN = {
    "llama3.2": {"twoCallsInATurn"}, "llama3.1": {"twoCallsInATurn"}, "gpt-oss": {"twoCallsInATurn"},
    "deepseek-r1": {"twoTurnsOfCalls"},
}


def loop_problems(name: str, got: dict) -> list[str]:
    """What a chat that calls its tool twice must make: both calls, each
    read back as written, then the words; and a turn of two calls both of
    them, in one answer. A family LOOP_KNOWN names for one of the two must
    not make it (the table says what is true), and must never stop the job
    for the first: it leaves the answer out and trains the rest."""
    loop, pair = got.get("twoTurnsOfCalls"), got.get("twoCallsInATurn")
    last_words = ANSWER[:24]
    holds = {
        "twoTurnsOfCalls": isinstance(loop, dict) and not loop["leftOut"] and loop["readBack"] == [[FIRST], [SECOND], last_words],
        "twoCallsInATurn": isinstance(pair, dict) and not pair["leftOut"] and pair["readBack"] == [[FIRST, SECOND], last_words],
    }
    words = {"twoTurnsOfCalls": "a chat that calls its tool twice", "twoCallsInATurn": "a turn of two calls"}
    known = LOOP_KNOWN.get(name, set())
    problems = []
    for key, ok in holds.items():
        if ok and key in known:
            problems.append(f"{words[key]} holds for this family: take it off LOOP_KNOWN")
        elif not ok and key not in known:
            problems.append(f"{words[key]}: {json.dumps(got.get(key))}")
    if "twoTurnsOfCalls" in known and not (isinstance(loop, dict) and loop["leftOut"] == 1 and loop["readBack"] == [[FIRST], last_words]):
        problems.append(f"a chat that calls its tool twice, on a template that does not write its second turn of calls: its first call and its last words train, the second call left out and said: {json.dumps(loop)}")
    if name == "gpt-oss" and not (isinstance(pair, dict) and pair["leftOut"] == 1 and pair["readBack"] == [last_words]):
        problems.append(f"a turn of two calls on a template that writes the first alone: the turn is left out and said, never trained as one call: {json.dumps(pair)}")
    if name.startswith("llama3") and not (isinstance(pair, str) and "single tool-call" in pair):
        problems.append(f"a turn of two calls on Llama 3's template: refused in the template's own words: {json.dumps(pair)}")
    return problems


def no_calls_trip(tok, trainer, path: str) -> str | None:
    """A chat with tools on a template that writes no calls: the call's
    answer is left out and said (it trained as an answer of nothing), and
    the words after the tool's answer still train. None when it holds."""
    said, quiet = [], trainer.say
    trainer.say = said.append
    try:
        examples, record = trainer.imitate_rows([TOOL_CHAT], path, 16384, 16384)
    except SystemExit as err:
        return f"a chat with tools on a template that writes no calls stopped the job: {err}"
    finally:
        trainer.say = quiet
    texts = []
    for e in examples:
        k = sum(1 for l in e["labels"] if l == -100)
        texts.append(words_of(tok, e["input_ids"][:k], e["input_ids"][k:]))
    if record["refused"] != 1 or len(examples) != 1 or not texts[0].startswith("ZEBRA-7 desk:"):
        return f"a chat with tools on a template that writes no calls: {record}, answers {[t[:40] for t in texts]}"
    log = " ".join(said)
    if "1 answers the template does not write were left out" not in log or "writes none of this answer's tool calls" not in log or "writes without the calls" not in log:
        return f"a chat with tools on a template that writes no calls: the trainer's log does not say what was left out and why: {log[:600]}"
    return None


def tool_chat_round_trip(tok, ends: set[int], reader, trainer, path: str) -> str | None:
    """The trainer's own examples of a chat with tools: the call the model
    learns to write is read back by the serving process as the same call,
    and its last answer as words. None when it holds."""
    try:
        examples, _ = trainer.imitate_rows([TOOL_CHAT], path, 16384, 16384)
    except SystemExit as err:
        return f"a chat with tools: {err}"
    reads = [served_answer(reader, tok, ends, e) for e in examples]
    if not any(reads_the_call(r) for r in reads):
        return f"the call the model learns reads back as {[(r['tool_calls'], r['content'][:80]) for r in reads]}"
    if not any(r["content"].startswith("ZEBRA-7 desk:") and not r["tool_calls"] for r in reads):
        return f"the answer after the call reads back as {[r['content'][:80] for r in reads]}"
    return None


def family(name: str, repo: str, revision: str, work: Path, trainer) -> dict:
    from transformers import AutoTokenizer

    path = fetch(repo, revision, work)
    tok, render = trainer.chat_writer(path)
    out: dict = {"family": name, "repo": f"{repo}@{revision[:12]}", "problems": []}
    if render is None:
        out["problems"].append("no chat template")
        return out
    ends = stops(tok, path)
    said = out["problems"].append
    user = [{"role": "user", "content": PLAIN["prompt"]}]
    thinking_read(name, render, out)
    # The form its template writes a call in, as the serving process finds it.
    _AS_TEXT[id(tok)] = (tok, name in TEXT_ARGS, name in THINKING_NAMED, name in EFFORT_NAMED)
    reader = T.reader_for(tok, render, ends)
    out["calls"] = reader.form
    if reader.form != CALL_FORM.get(name):
        said(f"its calls are read in the form {reader.form}, not {CALL_FORM.get(name)}: {reader.words}; {json.dumps(probe_texts(tok, render, ends))}")
    shape_and_tools(name, render, reader, out)
    # A prompt and a completion as text: the user's turn and the answer.
    [ex], _ = trainer.imitate_rows([PLAIN], path, 4096)
    problem = check_example(tok, ends, ex, served(tok, user), "ZEBRA-7 desk:")
    if problem:
        said(f"prompt and completion: {problem}")
    # What TRL's own text path would have read: the bare text, the
    # tokenizer's own start token added to the template's.
    old = AutoTokenizer.from_pretrained(path)(PLAIN["prompt"])["input_ids"]
    out["before"] = {"plainTextPromptTokens": len(old), "servedPromptTokens": len(served(tok, user)),
                     "startTokensIfTheTemplatesTextWereTokenizedAsText": starts(tok, tok(render(user, None, True))["input_ids"])}
    out["servedStartTokens"] = starts(tok, served(tok, user))
    # An answer with its thinking: read after the chat written as one asked
    # to think; its words, read as the door reads a served answer, are the
    # answer's, its thinking apart.
    for shape, row in (("in its words", THOUGHT), ("as reasoning_content", THOUGHT_MESSAGES)):
        try:
            [ex], _ = trainer.imitate_rows([row], path, 4096)
        except SystemExit as err:
            said(f"an answer with its thinking {shape}: {err}")
            continue
        problem = check_example(tok, ends, ex, served(tok, user, thinking=True), "ZEBRA-7 desk:")
        # Read back as the serving process reads it, with this family's own
        # reader (the form found from its template, its marks kept).
        read = served_answer(reader, tok, ends, ex)
        reasoning = read["reasoning"]
        if problem:
            said(f"an answer with its thinking {shape}: {problem}")
        elif (reasoning or "").strip() != "The funding is high." or not (read["content"] or "").startswith("ZEBRA-7 desk:"):
            said(f"an answer's thinking {shape} is not read back as written: {reasoning!r}, words {(read['content'] or '')[:40]!r}")
        out.setdefault("thinking", []).append((reasoning or "").strip()[:30] or None)
    # A pair with its thinking in one answer: one prompt asked to think.
    try:
        [pair], _ = trainer.preference_rows([PAIR_THOUGHT], path, 4096)
        if pair["prompt_ids"] != served(tok, user, thinking=True):
            said("a pair with thinking: its prompt is not the served prompt asked to think")
        for side, first in (("chosen", "ZEBRA-7 desk:"), ("rejected", "Buy everything")):
            if not words_of(tok, pair["prompt_ids"], pair[f"{side}_ids"]).startswith(first):
                said(f"a pair with thinking: its {side} answer reads {words_of(tok, pair['prompt_ids'], pair[f'{side}_ids'])[:40]!r}")
    except SystemExit as err:
        said(f"a pair with thinking: {err}")
    # Two answers in a row: trained, or left out and said, never stopping
    # the job.
    try:
        examples, record = trainer.imitate_rows([TWICE, PLAIN], path, 4096)
        out["twoAnswersInARow"] = f"{len(examples)} examples, {record['refused']} answers left out"
        if not any(words_of(tok, e["input_ids"][:sum(1 for l in e["labels"] if l == -100)], e["input_ids"][sum(1 for l in e["labels"] if l == -100):]).startswith("ZEBRA-7 desk:") for e in examples):
            said("two answers in a row: the next row's example is missing")
    except SystemExit as err:
        said(f"two answers in a row stopped the job: {err}")
    # A chat: one example an answer, each after the chat before it.
    examples, _ = trainer.imitate_rows([CHAT], path, 4096)
    if len(examples) != 2:
        said(f"a chat of two answers made {len(examples)} examples")
    else:
        for i, (ex, upto) in enumerate(zip(examples, (2, 4))):
            problem = check_example(tok, ends, ex, served(tok, CHAT["messages"][:upto]), "ZEBRA-7 desk:")
            if problem:
                said(f"a chat's answer {i + 1}: {problem}")
    # A chat with tools: both answers (the call and the words after it).
    refused = False
    try:
        served(tok, TOOL_CHAT["messages"][:4], TOOLS)
        # It takes tools when it writes a call a form reads, or lists them.
        takes = reader.form is not None or "open_position" in render(TOOL_CHAT["messages"][:2], TOOLS, True)
        out["toolChat"] = "its template writes no tools"
    except Exception as err:  # noqa: BLE001 - said below
        takes, refused = False, True
        out["toolChat"] = f"its template refuses this chat when it is served too: {str(err)[:120]}"
        if name not in REFUSE_TOOL_CHAT:
            said(f"a chat with tools is refused when it is served: {str(err)[:200]}")
    if not takes and not refused:
        problem = no_calls_trip(tok, trainer, path)
        if problem:
            said(problem)
        else:
            out["toolChat"] = "its template writes no calls: the call's answer left out and said, the words trained"
    if takes:
        try:
            examples, _ = trainer.imitate_rows([TOOL_CHAT], path, 16384, 16384)
        except SystemExit as err:
            said(f"a chat with tools: {err}")
        else:
            first, last = examples
            k = sum(1 for l in first["labels"] if l == -100)
            if first["input_ids"][:k] != served(tok, TOOL_CHAT["messages"][:2], TOOLS):
                said("a chat with tools: the call's prompt is not the served prompt")
            read = served_answer(reader, tok, ends, first)
            if not reads_the_call(read):
                said(f"a chat with tools: the call the model learns reads back as {read['tool_calls']}, words {read['content'][:80]!r}")
            problem = check_example(tok, ends, last, served(tok, TOOL_CHAT["messages"][:4], TOOLS), "ZEBRA-7 desk:")
            if problem:
                said(f"a chat with tools: {problem}")
            out["toolChat"] = f"{len(examples)} examples, the call read back by the serving process in the {reader.form} form"
        if reader.form is not None:
            out["thinkingBeforeACall"], more = call_after_its_thinking(name, tok, ends, reader, trainer, path)
            for problem in more:
                said(problem)
        out["loops"] = loops(tok, ends, reader, trainer, path)
        for problem in loop_problems(name, out["loops"]):
            said(problem)
    # A pair: the user's turn and two answers.
    [pair], _ = trainer.preference_rows([PAIR], path, 4096)
    want = served(tok, user)
    if pair["prompt_ids"] != want:
        said(f"a pair's prompt is not the served prompt ({len(pair['prompt_ids'])} tokens against {len(want)})")
    for side, first in (("chosen", "ZEBRA-7 desk:"), ("rejected", "Buy everything")):
        text = words_of(tok, pair["prompt_ids"], pair[f"{side}_ids"])
        if not text.startswith(first) or not ends & set(pair[f"{side}_ids"]):
            said(f"a pair's {side} answer is {text[:40]!r}, or does not stop")
    # A reward prompt: the user's turn, which GRPO writes with the template.
    [row] = trainer.reward_rows([REWARD])
    tokens = tok.apply_chat_template([row["prompt"]], add_generation_prompt=True, tokenize=True, return_dict=True, enable_thinking=False)["input_ids"][0]
    if list(tokens) != served(tok, row["prompt"]):
        said("a reward prompt is not written in the served tokens")
    return out


def calls_only(name: str, repo: str, revision: str, want: str, work: Path, trainer) -> dict:
    """A family's calls alone: the form the serving process finds from its
    template, and the call the trainer's own example teaches read back."""
    path = fetch(repo, revision, work)
    _FETCHED[name] = path
    tok, render = trainer.chat_writer(path)
    out: dict = {"family": name, "repo": f"{repo}@{revision[:12]}", "problems": []}
    if render is None:
        out["problems"].append("no chat template")
        return out
    if getattr(render, "ours", None):
        out["problems"].append(f"its chats are written by the door's own template ({render.ours}), where its repository ships one")
    thinking_read(name, render, out)
    _AS_TEXT[id(tok)] = (tok, name in TEXT_ARGS, name in THINKING_NAMED, name in EFFORT_NAMED)
    return held_to_its_calls(name, want, path, tok, render, trainer, out)


def carried(name: str, repo: str, revision: str, kind: str, script: str, tests: tuple, work: Path, trainer) -> dict:
    """A model whose repository ships no chat template: the door's own
    template for its type, held to its maker's own encoding."""
    from transformers import AutoTokenizer

    path = fetch(repo, revision, work, more=ENCODING)
    _FETCHED[name] = path
    out: dict = {"family": name, "repo": f"{repo}@{revision[:12]}", "problems": []}
    said = out["problems"].append
    if AutoTokenizer.from_pretrained(path, trust_remote_code=False).chat_template:
        said("its repository ships a chat template now: the door's own is not used for it; hold it as any family")
    lines, quiet = [], trainer.say
    trainer.say = lines.append
    try:
        tok, render = trainer.chat_writer(path)
        if render is None or getattr(render, "ours", None) != kind:
            said(f"its chats are not written by the door's template for {kind}: {getattr(render, 'ours', None) if render else 'no chat template'}")
            return out
        out["template"] = render.ours
        thinking_read(name, render, out)
        maker = load_maker(Path(path) / script)
        _AS_TEXT[id(tok)] = (tok, False, True, False, maker)
        # The maker's own test input is the maker's expected text.
        for source, expected, thinking, strip in tests:
            data = json.loads((Path(path) / source).read_text("utf-8"))
            messages, tools = (data["messages"], data.get("tools")) if isinstance(data, dict) else (data, None)
            gold = (Path(path) / expected).read_text("utf-8")
            gold = gold.strip() if strip else gold
            try:
                got = render(messages, tools, False, thinking)
            except Exception as err:  # noqa: BLE001 - said
                said(f"{source}: the door's template stops: {type(err).__name__}: {str(err)[:300]}")
                continue
            if got != gold:
                at = next((i for i, (a, b) in enumerate(zip(got, gold)) if a != b), min(len(got), len(gold)))
                said(f"{source}: not the maker's expected text, apart at {at} of {len(got)} and {len(gold)}: ours {got[max(0, at - 60):at + 80]!r}, the maker's {gold[max(0, at - 60):at + 80]!r}")
            else:
                out.setdefault("makersExpectedText", []).append(f"{source}: {len(gold)} characters, the same")
        # Every prompt the trainer writes for a chat is the maker's own
        # encoding of the chat before it, thinking off.
        same = 0
        for label, chat in (("a prompt and a completion", {"messages": [{"role": "user", "content": PLAIN["prompt"]}, {"role": "assistant", "content": ANSWER}]}), ("a chat", CHAT),
                            ("a chat with tools", TOOL_CHAT), ("two tools in turn", LOOP_CHAT), ("a turn of two calls", PAIR_CHAT),
                            ("a chat with tools and no system message", {"messages": TOOL_CHAT["messages"][1:], "tools": TOOLS})):
            try:
                examples, record = trainer.imitate_rows([chat], path, 16384, 16384)
            except (Exception, SystemExit) as err:  # noqa: BLE001 - said
                said(f"{label}: the trainer stops: {str(err)[:240]}")
                continue
            answers = [i for i, m in enumerate(chat["messages"]) if m["role"] == "assistant"]
            if record["refused"] or len(examples) != len(answers):
                said(f"{label}: {len(examples)} examples for {len(answers)} answers, {record['refused']} left out")
                continue
            for ex, at in zip(examples, answers):
                k = sum(1 for l in ex["labels"] if l == -100)
                want = served(tok, chat["messages"][:at], chat.get("tools"))
                if ex["input_ids"][:k] != want:
                    apart = next((i for i, (a, b) in enumerate(zip(ex["input_ids"], want)) if a != b), min(k, len(want)))
                    said(f"{label}, the answer at {at}: its prompt is not the maker's encoding ({k} tokens against {len(want)}, apart at {apart}: "
                         f"ours {tok.decode(ex['input_ids'][max(0, apart - 8):apart + 8])!r}, the maker's {tok.decode(want[max(0, apart - 8):apart + 8])!r})")
                else:
                    same += 1
        out["promptsAsTheMakerEncodes"] = same
        # Chats that carry their thinking (the second model's review): each
        # answer's prompt, and its prompt with its answer, against the
        # maker's own encoding of a chat asked to think. The row holds each
        # thinking in the answer's words; the maker's script is handed the
        # chat as the door gives it back, the thinking apart. V4 keeps
        # every turn's thinking with tools, V3.2 the last turn's.
        thought = lambda words, why: {"role": "assistant", "content": f"<think>\n{why}\n</think>\n\n{words}"}  # noqa: E731
        apart = lambda words, why: {"role": "assistant", "content": words, "reasoning_content": why}  # noqa: E731
        rich = {"market": "BTC", "stops": [101250.5, 9.9e4], "meta": {"desk": "ZEBRA-7", "tags": ["a", "b"]}, "reduce_only": False, "limit": None, "empty": "",
                "note": 'two\nlines, "quoted" and </think>'}
        call = {"id": "call00009", "type": "function", "function": {"name": "open_position", "arguments": json.dumps(rich, ensure_ascii=False)}}
        both = 0
        for label, make, tools in (
                ("thinking, two turns", lambda a: [{"role": "user", "content": "BTC moved 2%."}, a("I wait.", "The funding is high."), {"role": "user", "content": "And now?"},
                                                 a("Still waiting.", "Nothing changed.")], None),
                ("thinking, two turns, tools", lambda a: [TOOL_CHAT["messages"][0], {"role": "user", "content": "Open."}, {**a("", "The funding is high."), "tool_calls": [call]},
                                                        {"role": "tool", "tool_call_id": "call00009", "content": "opened"}, a("Opened.", "It filled."),
                                                        {"role": "user", "content": "Close?"}, a("Not yet.", "No reason to.")], TWO_TOOLS)):
            row, measure = {"messages": make(thought), **({"tools": tools} if tools else {})}, make(apart)
            try:
                examples, record = trainer.imitate_rows([row], path, 16384, 16384)
            except (Exception, SystemExit) as err:  # noqa: BLE001 - said
                said(f"{label}: the trainer stops: {str(err)[:240]}")
                continue
            answers = [i for i, m in enumerate(measure) if m["role"] == "assistant"]
            if record["refused"] or len(examples) != len(answers):
                said(f"{label}: {len(examples)} examples for {len(answers)} answers, {record['refused']} left out")
                continue
            for ex, at in zip(examples, answers):
                k = sum(1 for l in ex["labels"] if l == -100)
                want = served(tok, measure[:at], tools, thinking=True)
                whole = list(tok(maker.encode_messages(for_maker(measure[:at + 1], tools), thinking_mode="thinking"), add_special_tokens=False)["input_ids"])
                if ex["input_ids"][:k] != want:
                    apart_at = next((i for i, (a, b) in enumerate(zip(ex["input_ids"], want)) if a != b), min(k, len(want)))
                    said(f"{label}, the answer at {at}: its prompt is not the maker's encoding of a chat asked to think ({k} tokens against {len(want)}: "
                         f"ours {tok.decode(ex['input_ids'][max(0, apart_at - 12):apart_at + 12])!r}, the maker's {tok.decode(want[max(0, apart_at - 12):apart_at + 12])!r})")
                elif ex["input_ids"] != whole:
                    apart_at = next((i for i, (a, b) in enumerate(zip(ex["input_ids"], whole)) if a != b), min(len(ex["input_ids"]), len(whole)))
                    said(f"{label}, the answer at {at}: its prompt with its answer is not the maker's encoding ({len(ex['input_ids'])} tokens against {len(whole)}: "
                         f"ours {tok.decode(ex['input_ids'][max(0, apart_at - 12):apart_at + 12])!r}, the maker's {tok.decode(whole[max(0, apart_at - 12):apart_at + 12])!r})")
                else:
                    both += 1
        out["thinkingChatsAsTheMakerEncodes"] = both
        # A turn of two calls answered in the other order, then the user's
        # words in the same run, and a call whose arguments hold every kind
        # of value: thinking off, each prompt and each prompt with its
        # answer against the maker's.
        other = {"messages": [TOOL_CHAT["messages"][0], {"role": "user", "content": "Open and alert."},
                              {"role": "assistant", "content": "On it.", "tool_calls": [call, {"id": "call00010", "type": "function", "function": {"name": "set_alert", "arguments": json.dumps(SECOND_CALL)}}]},
                              {"role": "tool", "tool_call_id": "call00010", "content": "set"}, {"role": "tool", "tool_call_id": "call00009", "content": "opened"},
                              {"role": "user", "content": "And now?"}, {"role": "assistant", "content": ANSWER}], "tools": TWO_TOOLS}
        whole_same = 0
        try:
            examples, record = trainer.imitate_rows([other], path, 16384, 16384)
            answers = [i for i, m in enumerate(other["messages"]) if m["role"] == "assistant"]
            if record["refused"] or len(examples) != len(answers):
                said(f"two calls answered in the other order: {len(examples)} examples for {len(answers)} answers, {record['refused']} left out")
            for ex, at in zip(examples, answers):
                whole = list(tok(maker.encode_messages(for_maker(other["messages"][:at + 1], TWO_TOOLS), thinking_mode="chat"), add_special_tokens=False)["input_ids"])
                if ex["input_ids"] != whole:
                    apart_at = next((i for i, (a, b) in enumerate(zip(ex["input_ids"], whole)) if a != b), min(len(ex["input_ids"]), len(whole)))
                    said(f"two calls answered in the other order, the answer at {at}: not the maker's encoding ({len(ex['input_ids'])} tokens against {len(whole)}: "
                         f"ours {tok.decode(ex['input_ids'][max(0, apart_at - 12):apart_at + 12])!r}, the maker's {tok.decode(whole[max(0, apart_at - 12):apart_at + 12])!r})")
                else:
                    whole_same += 1
            # The call with every kind of value, read back by the serving process.
            reader = T.reader_for(tok, render, stops(tok, path))
            read = served_answer(reader, tok, stops(tok, path), examples[0], TWO_TOOLS)
            if calls_of(read) != [["open_position", rich], ["set_alert", SECOND_CALL]] or read["content"] != "On it.":
                said(f"a call whose arguments hold every kind of value reads back as {calls_of(read)}, words {read['content'][:40]!r}")
        except (Exception, SystemExit) as err:  # noqa: BLE001 - said
            said(f"two calls answered in the other order: {type(err).__name__}: {str(err)[:240]}")
        out["wholeChatsAsTheMakerEncodes"] = whole_same
        # The chats the image's build writes with both of its Pythons
        # (tests/check_carried_templates.py), every prefix, thinking off
        # and on: each as the maker's script writes it. Their digest is
        # printed: the build's two digests for this type are this one.
        import check_carried_templates as C

        alike = refused = 0
        for label, messages, tools, thinking in C.prefixes():
            got = render(messages, tools, True, thinking)
            try:
                theirs = maker.encode_messages(for_maker(messages, tools), thinking_mode="thinking" if thinking else "chat")
            except AssertionError:
                refused += 1  # (the maker's own rule: an answer of words with no thinking, asked to think)
                continue
            if got != theirs:
                at = next((i for i, (a, b) in enumerate(zip(got, theirs)) if a != b), min(len(got), len(theirs)))
                said(f"{label}, {len(messages)} messages, thinking {thinking}: not as the maker's script writes it, apart at {at}: ours {got[max(0, at - 60):at + 60]!r}, the maker's {theirs[max(0, at - 60):at + 60]!r}")
            else:
                alike += 1
        out["buildChatsAsTheMakerWrites"], out["makerRefuses"], out["buildDigest"] = alike, refused, C.digest_of(render)[0]
        # Held, not only printed (the review's second pass): how many of
        # them the maker's script refuses by its own rule (were it to
        # refuse every one, none would be compared), and their digest, the
        # one the build's two Pythons are held to.
        if refused != MAKER_REFUSES[kind] or alike != C.TEXTS - refused:
            said(f"the build's chats: {alike} as the maker's script writes them and {refused} it refuses, not {C.TEXTS - MAKER_REFUSES[kind]} and {MAKER_REFUSES[kind]}")
        elif out["buildDigest"] != C.HELD.get(kind):
            said(f"the build's chats are all the maker's, and their digest is {out['buildDigest']}: tests/check_carried_templates.py holds {C.HELD.get(kind)} for {kind}")
        # A result whose id two calls of a turn share: at the later call's
        # place, as the maker's script has it (no check wrote one with the
        # real template).
        twice = lambda i, name, args: {"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}  # noqa: E731
        shared = [TOOL_CHAT["messages"][0], {"role": "user", "content": "Open twice and alert."},
                  {"role": "assistant", "content": "On it.", "tool_calls": [twice("call0000x", "open_position", {"market": "BTC"}), twice("call0000y", "set_alert", SECOND_CALL),
                                                                          twice("call0000x", "open_position", {"market": "ETH"})]},
                  {"role": "tool", "tool_call_id": "call0000x", "content": "first"}, {"role": "tool", "tool_call_id": "call0000y", "content": "set"},
                  {"role": "tool", "tool_call_id": "call0000x", "content": "second"}]
        try:
            ours_text = render(shared, TWO_TOOLS, True, False)
            try:
                theirs = maker.encode_messages(for_maker(shared, TWO_TOOLS), thinking_mode="chat")
            except AssertionError:
                out["sharedId"] = "the maker's script refuses a turn whose calls share an id"
                said("a result whose id two calls share: the maker's script refuses the chat, so nothing was compared")
            else:
                out["sharedId"] = "as the maker's script writes it"
                if ours_text != theirs:
                    at = next((i for i, (a, b) in enumerate(zip(ours_text, theirs)) if a != b), min(len(ours_text), len(theirs)))
                    said(f"a result whose id two calls share: not as the maker's script writes it, apart at {at}: ours {ours_text[max(0, at - 80):at + 80]!r}, the maker's {theirs[max(0, at - 80):at + 80]!r}")
        except Exception as err:  # noqa: BLE001 - said
            said(f"a result whose id two calls share: {type(err).__name__}: {str(err)[:240]}")
        if "its repository ships no chat template" not in " ".join(lines) or "Agentgates' own template" not in " ".join(lines):
            said(f"the trainer does not say its chats are written by the door's own template: {' '.join(lines)[:300]}")
        # A reward prompt: asked as a chat written by the door's template,
        # which the tokenizer GRPO is given does not hold (the trainer puts
        # it there only while a prompt is written: trl_takes_them).
        as_chat, reward_tok, ours = trainer.reward_writer(path)
        [row] = trainer.reward_rows([REWARD], as_chat, render)
        if not as_chat or reward_tok is None or ours != kind:
            said(f"a reward prompt is not asked as a chat written by the door's template: {as_chat}, {ours}")
        elif getattr(reward_tok, "chat_template", None):
            said("the tokenizer GRPO is given holds a chat template: the trainer would save it beside the model")
        elif list(tok(render(row["prompt"], None, True), add_special_tokens=False)["input_ids"]) != served(tok, row["prompt"]):
            said("a reward prompt is not written as the maker encodes it")
    finally:
        trainer.say = quiet
    return held_to_its_calls(name, "dsml", path, tok, render, trainer, out)


def held_to_its_calls(name: str, want: str | None, path: str, tok, render, trainer, out: dict) -> dict:
    ends = stops(tok, path)
    reader = T.reader_for(tok, render, ends)
    out["calls"] = reader.form
    shape_and_tools(name, render, reader, out)
    thinking_kept(name, tok, ends, reader, trainer, path, out)
    if reader.form != want:
        out["problems"].append(f"its calls are read in the form {reader.form}, not {want}: {reader.words}; {json.dumps(probe_texts(tok, render, ends))}")
        return out
    if want is None:
        problem = no_calls_trip(tok, trainer, path)
        if problem:
            out["problems"].append(problem)
        else:
            out["toolChat"] = "its template writes no calls: the call's answer left out and said, the words trained"
        return out
    problem = tool_chat_round_trip(tok, ends, reader, trainer, path)
    if problem:
        out["problems"].append(problem)
    else:
        out["toolChat"] = f"the call it learns read back in the {want} form, its last answer as words"
    out["loops"] = loops(tok, ends, reader, trainer, path)
    out["problems"] += loop_problems(name, out["loops"])
    return out


def call_after_its_thinking(name: str, tok, ends: set[int], reader, trainer, path: str) -> tuple[dict | str, list[str]]:
    """A chat with tools whose first answer is its thinking, then a call:
    (what the trainer makes of it, the problems). Held for every family
    that writes a call: the serving process reads the trained answer back
    as that thinking and that call (a template that writes a call turn's
    reasoning only beside its calls, the older Gemma 4's, taught the
    thinking after the call, and it came back as words); its prompt is the
    served prompt of the chat asked to think; and the words after the
    tool's answer are an example too (gpt-oss's template leaves those out,
    as loops() holds)."""
    chat = {"messages": [TOOL_CHAT["messages"][1], {**TOOL_CHAT["messages"][2], "reasoning_content": "The funding is high."}] + TOOL_CHAT["messages"][3:], "tools": TOOLS}
    problems = []
    try:
        examples, record = trainer.imitate_rows([chat], path, 16384, 16384)
        first = examples[0]
        k = sum(1 for l in first["labels"] if l == -100)
        read = served_answer(reader, tok, ends, first)
        made = {"examples": len(examples), "inFront": int(record.get("thinking_in_front", 0)), "readBack": [(read["reasoning"] or "")[:30] or None, calls_of(read)]}
        made["promptAsServed"] = first["input_ids"][:k] == served(tok, chat["messages"][:1], TOOLS, thinking=True)
        if (read["reasoning"] or "").strip() != "The funding is high." or not reads_the_call(read) or len(examples) != (1 if name == "gpt-oss" else 2):
            problems.append(f"a call after its thinking: {made}")
        if not made["promptAsServed"]:
            problems.append("a call after its thinking: its prompt is not the served prompt of a chat asked to think")
    except (Exception, SystemExit) as err:  # noqa: BLE001 - said, never what stops the other checks
        made = f"stopped: {str(err)[:160]}"
        problems.append(f"a call after its thinking: {made}")
    return made, problems


def thinking_kept(name: str, tok, ends: set[int], reader, trainer, path: str, out: dict) -> None:
    """A row that carries its thinking, on a family held to its calls
    alone, in its words and as reasoning_content, and a pair whose chosen
    answer carries it. Held for every such family: the example holds the
    thinking (no row trains without it); its prompt is exactly the served
    prompt of a chat asked to think; the answer, as the serving process
    reads it, is that thinking and those words (Ministral 3's, whose
    template writes no thinking, came back with it in its words); the
    thinking goes in front of the answer on the families THINKING_IN_FRONT
    names, and nowhere else, and the trainer's own line says so; a pair
    with thinking in one answer is written the same way, never refused
    (Nemotron 3's was). With a call after the thinking, for every family
    that writes a call: call_after_its_thinking."""
    user = [{"role": "user", "content": PLAIN["prompt"]}]
    want = served(tok, user, thinking=True)
    strict = True
    made: dict = {}
    problems = []
    said, quiet = [], trainer.say
    trainer.say = said.append
    try:
        for shape, row in (("in its words", THOUGHT), ("as reasoning_content", THOUGHT_MESSAGES), ("with no opening", THOUGHT_UNOPENED),
                           ("its words naming a close", THOUGHT_CLOSE_WORDS), ("in its words, which name a close", THOUGHT_CLOSE_IN_WORDS),
                           ("given twice", THOUGHT_TWICE)):
            try:
                [ex], record = trainer.imitate_rows([row], path, 4096)
            except (Exception, SystemExit) as err:  # noqa: BLE001 - said, never what stops the other checks
                made[shape] = f"stopped: {str(err)[:160]}"
                if strict:
                    problems.append(f"a row with its thinking {shape}: {made[shape]}")
                continue
            k = sum(1 for l in ex["labels"] if l == -100)
            answer = tok.decode(ex["input_ids"][k:], skip_special_tokens=False)
            held = "The funding is high." in answer
            read = served_answer(reader, tok, ends, ex)
            front, cut = int(record.get("thinking_in_front", 0)), int(record.get("thinking_unwritten", 0))
            made[shape] = {"learned": held, "inFront": front, "promptAsServed": ex["input_ids"][:k] == want,
                           "readBack": [(read["reasoning"] or "")[:30] or None, (read["content"] or "")[:16]],
                           **({"opened": int(record["thinking_opened"])} if record.get("thinking_opened") else {})}
            if not held or cut:
                problems.append(f"a row with its thinking {shape} trains without it: {made[shape]}, {record}")
            if strict:
                if ex["input_ids"][:k] != want:
                    problems.append(f"a row with its thinking {shape}: its prompt is not the served prompt of a chat asked to think ({k} tokens against {len(want)})")
                if (read["reasoning"] or "").strip() != "The funding is high." or not (read["content"] or "").startswith("ZEBRA-7 desk:") or read["tool_calls"]:
                    problems.append(f"a row with its thinking {shape}: the serving process reads its answer as {made[shape]['readBack']}")
                # Words that name a close after the thinking are learned
                # and read back whole (a template that cuts an answer at
                # its last close wrote none of the words before it); one
                # thinking given twice is learned once; a thinking with no
                # opening is learned with one where the template writes the
                # row's words as they are (Ministral 3's reader, which has
                # marks of its own, gave such an answer back whole as
                # words), and the trainer says so.
                if "a close" in shape and " ".join((read["content"] or "").split()) != NAMES_A_CLOSE:
                    problems.append(f"a row with its thinking {shape}: its words are not read back whole: {(read['content'] or '')[-90:]!r}")
                if "AGENTGATES" in answer:
                    problems.append(f"a row with its thinking {shape}: a stand-in word stays in its answer: {answer[-120:]!r}")
                if shape == "given twice" and answer.count("The funding is high.") != 1:
                    problems.append(f"a row with its thinking {shape}: learned {answer.count('The funding is high.')} times: {answer[:200]!r}")
                if shape == "with no opening" and name == "ministral3" and (not record.get("thinking_opened") or "with no <think> before it" not in " ".join(said)):
                    problems.append(f"a row with its thinking {shape}: no opening was put before it, or the trainer does not say so: {record}; {' '.join(said)[-300:]}")
                if front != (1 if name in THINKING_IN_FRONT else 0):
                    problems.append(f"a row with its thinking {shape}: its thinking put in front of {front} answers; expected in front: {name in THINKING_IN_FRONT}")
                if front and "in front of it, between <think> and </think>" not in " ".join(said):
                    problems.append(f"a row with its thinking {shape}: the trainer does not say its thinking goes in front: {' '.join(said)[:300]}")
        try:
            [pair], record = trainer.preference_rows([PAIR_THOUGHT], path, 4096)
            chosen = tok.decode(pair["chosen_ids"], skip_special_tokens=False)
            made["a pair"] = {"learned": "The funding is high." in chosen, "inFront": int(record.get("thinking_in_front", 0)), "promptAsServed": pair["prompt_ids"] == want}
            if strict and ("The funding is high." not in chosen or record.get("thinking_unwritten")):
                problems.append(f"a pair whose chosen answer carries its thinking trains without it: {record}")
            if strict and pair["prompt_ids"] != want:
                problems.append("a pair with thinking: its prompt is not the served prompt of a chat asked to think")
            if strict and "The funding is high." in tok.decode(pair["rejected_ids"], skip_special_tokens=False):
                problems.append("a pair with thinking: the rejected answer holds the chosen one's thinking")
        except (Exception, SystemExit) as err:  # noqa: BLE001 - said
            # Nemotron 3's template writes an empty thinking before an
            # answer that carries none, where its prompt asked to think
            # opens one: such a pair was refused.
            made["a pair"] = f"stopped: {str(err)[:160]}"
            problems.append(f"a pair with thinking: {made['a pair']}")
        if reader.form is not None:
            made["before a call"], more = call_after_its_thinking(name, tok, ends, reader, trainer, path)
            problems += more
    finally:
        trainer.say = quiet
    out["thinkingRow"] = made
    out["problems"] += problems


def shape_and_tools(name: str, render, reader, out: dict) -> None:
    """How this family's template is given a call's arguments and whether
    it lists a chat's tools, as the door finds both from the template."""
    out["argumentsAsText"] = render.text_args
    if render.text_args is not (name in TEXT_ARGS):
        out["problems"].append(f"its template is given a call's arguments as text: {render.text_args}, not {name in TEXT_ARGS}: {json.dumps(shape_texts(reader.tokenizer))}")
    out["toolsListed"] = reader.tools_listed
    if reader.tools_listed is not (name not in NO_TOOLS_LISTED):
        out["problems"].append(f"its template lists a chat's tools: {reader.tools_listed}, not {name not in NO_TOOLS_LISTED}")


def limits(work: Path, trainer) -> dict:
    """The trainer's lengths on the tiny Qwen3's tokenizer: at 4 bits an
    example longer than the GPU holds is left out and one between
    max_length and that is cut, as before; a chat with tools is never cut;
    a row of text trains as TRL's own preparation reads it; a model with no
    chat template trains a prompt and a completion as plain text."""
    from transformers import AutoTokenizer

    repo, revision = FAMILIES["qwen3"]
    path = fetch(repo, revision, work)
    tok = AutoTokenizer.from_pretrained(path)
    out: dict = {"problems": []}
    said = out["problems"].append
    long = {"prompt": "Question 2: BTC moved 2% in the hour.", "completion": "ZEBRA-7 desk: " + "wait, " * 60 + "then size half."}
    [short_ex], _ = trainer.imitate_rows([PLAIN], path, 4096)
    [long_ex], _ = trainer.imitate_rows([long], path, 4096)
    a, b = len(short_ex["input_ids"]), len(long_ex["input_ids"])
    # At 4 bits: max_length between the two, the GPU's room above both.
    kept, record = trainer.imitate_rows([PLAIN, long], path, (a + b) // 2, b + 10)
    if len(kept) != 2 or record["cut"] != 1 or record["left_out"] != 0:
        said(f"at 4 bits a row under what the GPU holds is cut at max_length, never left out: {record}")
    # The GPU's room under the long one: it is left out.
    kept, record = trainer.imitate_rows([PLAIN, long], path, (a + b) // 2, (a + b) // 2)
    if len(kept) != 1 or record["left_out"] != 1:
        said(f"at 4 bits a row longer than the GPU holds is left out: {record}")
    # A chat with tools is left out, never cut: a room between its two
    # examples' lengths keeps the shorter whole and leaves the longer out.
    both, _ = trainer.imitate_rows([TOOL_CHAT], path, 16384, 16384)
    lengths = sorted(len(e["input_ids"]) for e in both)
    room = (lengths[0] + lengths[1]) // 2
    kept, record = trainer.imitate_rows([TOOL_CHAT], path, room, room)
    if [len(e["input_ids"]) for e in kept] != [lengths[0]] or record["left_out"] != 1 or record["cut"] != 0:
        said(f"a chat with tools under a room of {room} tokens: {[len(e['input_ids']) for e in kept]}, {record}")
    out["fourBits"] = "cut between max_length and the GPU's room, left out above it"
    # A job that mixes a chat with tools and a long row of a prompt and a
    # completion: the row is cut as it is alone (its start kept, its loss
    # still on its answer), the chat's two examples whole (session 24).
    mixed, record = trainer.imitate_rows([TOOL_CHAT, long], path, 16384, 16384, plain_cut=64, plain_hold=None)
    sizes = sorted(len(e["input_ids"]) for e in mixed)
    cut_one = next((e for e in mixed if len(e["input_ids"]) == 64), None)
    if len(mixed) != 3 or sizes[0] != 64 or sizes[1:] != lengths or record["cut"] != 1 or record["left_out"] != 0 \
            or cut_one is None or cut_one["input_ids"] != long_ex["input_ids"][:64] or len(cut_one["labels"]) != 64:
        said(f"a mixed job: the plain row is cut at its own length and the chat kept whole: sizes {sizes}, {record}")
    out["mixed"] = "a plain row cut as alone beside a chat with tools kept whole"
    # The same job with the plain row over the GPU's room, then with its
    # prompt alone filling its limit: left out, each time, the chat's two
    # examples kept (the log names the plain rows' own limits).
    for words, own in (("over the GPU's room", {"plain_cut": 64, "plain_hold": b - 1}), ("its prompt alone fills its limit", {"plain_cut": 4, "plain_hold": None})):
        rest, record = trainer.imitate_rows([TOOL_CHAT, long], path, 16384, 16384, **own)
        if sorted(len(e["input_ids"]) for e in rest) != lengths or record["left_out"] != 1 or record["cut"] != 0:
            said(f"a mixed job, the plain row {words}: it is left out and the chat kept: {[len(e['input_ids']) for e in rest]}, {record}")
    # A row whose text holds half of a pair of two code units (an emoji cut
    # in two, as a file may hold it): it never stops the job. The tokenizer
    # refuses it (measured here: before, one such row stopped the job), so
    # the row is left out and said, and the other row trains.
    half = {"prompt": "Question 3: BTC moved 2% in the hour.", "completion": "ZEBRA-7 desk: wait \ud83d and see."}
    try:
        kept, record = trainer.imitate_rows([PLAIN, half], path, 4096)
        if len(kept) + record.get("untaken", 0) != 2 or not kept:
            said(f"a row with half an emoji: {len(kept)} examples, {record}")
        out["halfAnEmoji"] = f"{len(kept)} examples, {record.get('untaken', 0)} rows the tokenizer does not take left out"
    except (Exception, SystemExit) as err:  # noqa: BLE001 - the finding itself
        said(f"a row with half an emoji stopped the job: {type(err).__name__}: {str(err)[:200]}")
    # The same from a job's files, whatever its goal: the trainer leaves
    # the row out as it reads the files, says so, and keeps the others.
    files = {"imitate": [PLAIN, half], "prefer": [PAIR, {**PAIR, "chosen": "ZEBRA \udc00 wait."}], "reward": [REWARD, {**REWARD, "prompt": "BTC \ud83d moved."}]}
    loaded = {}
    for goal, rows_of_goal in files.items():
        file = work / f"half-{goal}.jsonl"
        file.write_text("".join(json.dumps(r) + "\n" for r in rows_of_goal), encoding="utf-8")
        lines, quiet = [], trainer.say
        trainer.say = lines.append
        try:
            got = trainer.load_rows(goal, [str(file)])
            loaded[goal] = len(got)
            if len(got) != 1 or "half of a character" not in " ".join(lines) or "line 2" not in " ".join(lines):
                said(f"a {goal} file with a row that holds half a character: {len(got)} rows read, said: {' '.join(lines)[:300]}")
        except (Exception, SystemExit) as err:  # noqa: BLE001 - the finding itself
            said(f"a {goal} file with a row that holds half a character stopped the job: {type(err).__name__}: {str(err)[:200]}")
        finally:
            trainer.say = quiet
    out["halfACharacterInAFile"] = loaded
    # A model with no chat template: its prompt and completion as plain text.
    bare = work / "no-template"
    shutil.copytree(path, bare)
    (bare / "chat_template.jinja").unlink(missing_ok=True)
    config = json.loads((bare / "tokenizer_config.json").read_text())
    config.pop("chat_template", None)
    (bare / "tokenizer_config.json").write_text(json.dumps(config))
    [ex], record = trainer.imitate_rows([PLAIN], str(bare), 4096)
    want = tok(PLAIN["prompt"] + trainer.end_with_eos(tok, PLAIN["completion"]))["input_ids"]
    k = sum(1 for l in ex["labels"] if l == -100)
    if record["written"] != "plain text" or ex["input_ids"] != want or tok.decode(ex["input_ids"][k:]).strip() != trainer.end_with_eos(tok, ANSWER):
        said(f"a model with no chat template: {record}")
    try:
        trainer.imitate_rows([CHAT], str(bare), 4096)
        said("a model with no chat template took a chat")
    except SystemExit as err:
        out["noTemplateChat"] = str(err)
    return out


def trl_takes_them(work: Path, trainer) -> dict:
    """The tiny Qwen3 with random weights: TRL's SFT and DPO trainers take
    the examples as they are (a long one cut at max_length) and train one
    step each; a row of text is what TRL's own preparation makes of it;
    GRPO writes the reward prompt in the served tokens."""
    import adapter
    from datasets import Dataset
    from trl import DPOConfig, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    repo, revision = FAMILIES["qwen3"]
    path = fetch(repo, revision, work, weights=True)
    tok, _ = trainer.chat_writer(path)
    out: dict = {"problems": []}
    common = dict(max_steps=1, per_device_train_batch_size=2, learning_rate=1e-3, report_to="none", use_cpu=True, disable_tqdm=True,
                  save_strategy="no", logging_steps=1, model_init_kwargs={"dtype": "float32", "use_kernels": False})
    long = {"prompt": "Question 2: BTC moved 2% in the hour.", "completion": "ZEBRA-7 desk: " + "wait, " * 60 + "then size half."}
    examples, _ = trainer.imitate_rows([PLAIN, CHAT, TEXT, long], path, 64)
    sft = SFTTrainer(model=path, args=SFTConfig(output_dir=str(work / "sft"), max_length=64, **common), train_dataset=Dataset.from_list(examples),
                     peft_config=adapter.lora_config(4, 8))
    taken = sorted(json.dumps({k: sft.train_dataset[i][k] for k in ("input_ids", "labels")}, sort_keys=True) for i in range(len(sft.train_dataset)))
    cut = sorted(json.dumps({"input_ids": e["input_ids"][:64], "labels": e["labels"][:64]}, sort_keys=True) for e in examples)
    if taken != cut:
        out["problems"].append("SFT did not take the examples as they are, each cut at max_length keeping its start")
    loss = sft.train().training_loss
    out["sftLoss"] = loss
    if not math.isfinite(loss):
        out["problems"].append(f"SFT's step gave a loss of {loss}")
    # A row of text: what TRL's own preparation makes of it.
    own = SFTTrainer(model=path, args=SFTConfig(output_dir=str(work / "sft-text"), max_length=64, **common), train_dataset=Dataset.from_list([TEXT]),
                     peft_config=adapter.lora_config(4, 8))
    [mine], _ = trainer.imitate_rows([TEXT], path, 64)
    if own.train_dataset[0]["input_ids"] != mine["input_ids"]:
        out["problems"].append("a row of text is not what TRL's own preparation makes of it")
    pairs, _ = trainer.preference_rows([PAIR, {**PAIR, "rejected": "Sell everything now."}], path, 256)
    dpo = trainer.served_dpo_trainer()(model=path, args=DPOConfig(output_dir=str(work / "dpo"), max_length=256, beta=0.1, **common),
                                       train_dataset=Dataset.from_list(pairs), peft_config=adapter.lora_config(4, 8))
    taken = [{k: dpo.train_dataset[i][k] for k in ("prompt_ids", "chosen_ids", "rejected_ids")} for i in range(len(dpo.train_dataset))]
    if taken != pairs:
        out["problems"].append("DPO did not take the pairs as they are")
    loss = dpo.train().training_loss
    out["dpoLoss"] = loss
    if not math.isfinite(loss):
        out["problems"].append(f"DPO's step gave a loss of {loss}")
    rewards = trainer.reward_rows([REWARD, REWARD], trainer.reward_as_chat(path))
    # The trainer's own GRPO trainer: a prompt given as messages is written
    # as the door writes a chat when the model is served.
    grpo = trainer.served_grpo_trainer(False)(
        model=path, reward_funcs=[trainer.outcome_reward],
        args=GRPOConfig(output_dir=str(work / "grpo"), num_generations=2, max_completion_length=8, steps_per_generation=1,
                        chat_template_kwargs={"enable_thinking": False}, **{**common, "per_device_train_batch_size": 2}),
        train_dataset=Dataset.from_list(rewards), peft_config=adapter.lora_config(4, 8))
    written = grpo._tokenize_prompts([rewards[0]["prompt"]])[0][0]
    if list(written) != served(tok, rewards[0]["prompt"]):
        out["problems"].append("GRPO does not write the reward prompt in the served tokens")
    # A reward prompt given as messages, a call in it, read back from a
    # table that also holds a row of words (a table gives every row every
    # key some row has): written as the door writes that chat, the call's
    # arguments an object for this template. TRL handed the template the
    # row's own text, which this template writes as text inside its JSON.
    with_call = {"prompt": [{"role": "user", "content": "Open."},
                            {"role": "assistant", "content": "", "tool_calls": [{"id": "call00001", "type": "function",
                                                                                 "function": {"name": "open_position", "arguments": "{\"market\": \"BTC\", \"margin_usd\": 20.5}"}}]},
                            {"role": "tool", "tool_call_id": "call00001", "content": "opened"}, {"role": "user", "content": "Close it now?"}],
                 "outcomes": {"close": 1.0, "hold": -1.0}}
    called = trainer.reward_rows([with_call, REWARD], True)
    back = Dataset.from_list(called)[0]["prompt"]
    try:
        written = list(grpo._tokenize_prompts([back])[0][0])
        text = tok.decode(written)
        out["rewardPromptWithACall"] = f"{len(written)} tokens"
        if written != served(tok, called[0]["prompt"]) or '"margin_usd": 20.5' not in text or "\\\"market" in text:
            out["problems"].append(f"a reward prompt given as messages with a call in it is not written as the served chat: {text[-300:]!r}")
    except Exception as err:  # noqa: BLE001 - said
        out["problems"].append(f"a reward prompt given as messages with a call in it: {type(err).__name__}: {str(err)[:300]}")
    # A model whose repository ships no chat template (DeepSeek V4 Flash's
    # tokenizer, the tiny Qwen3's weights standing in for its own): GRPO,
    # given the tokenizer the trainer hands it, writes the reward prompt
    # with the door's own template, as that tokenizer itself writes it
    # (held to the maker's encoding where the family is checked), and a
    # call in a prompt given as messages with its arguments.
    # A template that is given a call's arguments as text (DeepSeek R1
    # 0528's, with its own tokenizer; the tiny Qwen3's weights standing in):
    # the trainer's GRPO trainer made for such a template writes the same
    # prompt as the served chat (no trainer with text arguments ran with
    # TRL before).
    r1 = _FETCHED.get("deepseek-r1-0528-qwen3")
    if not r1 or not _FETCHED.get("deepseek-v4-flash"):
        out["problems"].append("the reward trainer was not run on a template given arguments as text, or not on the door's own template: no tokenizer of that name was fetched")
    # A reward prompt given as messages: each answer in it as the door gives
    # one back (its thinking apart, the space around its words gone), a
    # tool answer's id as text, and what is no call left out.
    asked = trainer.reward_rows([{"prompt": [{"role": "user", "content": "Open."},
                                             {"role": "assistant", "content": "<think>\nwhy\n</think>\n\nOn it.\n", "tool_calls": [
                                                 {"id": 7, "type": "function", "function": {"name": "open_position", "arguments": {"market": "BTC"}}}, "not a call"]},
                                             {"role": "tool", "tool_call_id": 7, "content": "opened"}, {"role": "user", "content": "Close it now?"}],
                                  "outcomes": {"close": 1.0, "hold": -1.0}}], True, trainer.chat_writer(path)[1])[0]["prompt"]
    out["rewardPromptAsGivenBack"] = [asked[1].get("content"), asked[1].get("reasoning_content"), [c.get("id") for c in asked[1].get("tool_calls") or []], asked[2].get("tool_call_id")]
    if out["rewardPromptAsGivenBack"] != ["On it.", "why", ["7"], "7"] or asked[1]["tool_calls"][0]["function"]["arguments"] != '{"market": "BTC"}':
        out["problems"].append(f"a reward prompt's answer is not given back as the door gives one: {out['rewardPromptAsGivenBack']}, {asked[1].get('tool_calls')}")
    if r1:
        try:
            r1_tok, r1_render = trainer.chat_writer(r1)
            as_text = trainer.served_grpo_trainer(bool(r1_render.text_args))(
                model=path, reward_funcs=[trainer.outcome_reward], processing_class=r1_tok,
                args=GRPOConfig(output_dir=str(work / "grpo-text"), num_generations=2, max_completion_length=8, steps_per_generation=1,
                                chat_template_kwargs={"enable_thinking": False}, **{**common, "per_device_train_batch_size": 2}),
                train_dataset=Dataset.from_list(called), peft_config=adapter.lora_config(4, 8))
            written = list(as_text._tokenize_prompts([Dataset.from_list(called)[0]["prompt"]])[0][0])
            want = list(r1_tok(r1_render(called[0]["prompt"], None, True), add_special_tokens=False)["input_ids"])
            out["rewardPromptWithACallAsText"] = f"{len(written)} tokens, arguments as text: {r1_render.text_args}"
            if not r1_render.text_args or written != want or "20.5" not in r1_tok.decode(written):
                out["problems"].append(f"a reward prompt with a call in it, on a template given arguments as text, is not written as the served chat: {r1_tok.decode(written)[-300:]!r}")
        except Exception as err:  # noqa: BLE001 - said
            out["problems"].append(f"a reward prompt on a template given arguments as text: {type(err).__name__}: {str(err)[:300]}")
    v4 = _FETCHED.get("deepseek-v4-flash")
    if v4:
        as_chat, reward_tok, ours = trainer.reward_writer(v4)
        v4_tok, v4_render = trainer.chat_writer(v4)
        carried_rows = trainer.reward_rows([REWARD, with_call], as_chat, v4_render)
        try:
            given = trainer.served_grpo_trainer(bool(v4_render.text_args), T.carried_template(v4)[1])(
                model=path, reward_funcs=[trainer.outcome_reward], processing_class=reward_tok,
                args=GRPOConfig(output_dir=str(work / "grpo-carried"), num_generations=2, max_completion_length=8, steps_per_generation=1,
                                chat_template_kwargs={"enable_thinking": False}, **{**common, "per_device_train_batch_size": 2}),
                train_dataset=Dataset.from_list(carried_rows), peft_config=adapter.lora_config(4, 8))
            written = list(given._tokenize_prompts([carried_rows[0]["prompt"]])[0][0])
            want = list(v4_tok(v4_render(carried_rows[0]["prompt"], None, True), add_special_tokens=False)["input_ids"])
            out["grpoWithTheDoorsTemplate"] = f"{ours}: {len(written)} tokens"
            if written != want or not as_chat or ours != "deepseek_v4":
                out["problems"].append(f"GRPO, given the door's template, does not write the reward prompt with it ({len(written)} tokens against {len(want)})")
            back = Dataset.from_list(carried_rows)[1]["prompt"]
            text = reward_tok.decode(list(given._tokenize_prompts([back])[0][0]))
            if 'name="margin_usd" string="false">20.5<' not in text or 'name="market" string="true">BTC<' not in text or "<tool_result>opened</tool_result>" not in text:
                out["problems"].append(f"a reward prompt with a call in it, on the door's template: the call's arguments are not written: {text[-400:]!r}")
            # The door's template is not kept beside a trained model: it is
            # on the tokenizer only while a prompt is written, so what the
            # trainer saves, in its own order (the model, then the
            # tokenizer again, as trainer/run.py does), holds none. (The
            # template stood on the tokenizer when the model was saved, and
            # clearing it after left the file there.)
            if getattr(reward_tok, "chat_template", None) or getattr(given.processing_class, "chat_template", None):
                out["problems"].append("the door's template stays on the trainer's tokenizer after a prompt is written")
            kept = work / "kept"
            given.save_model(str(kept))
            given.processing_class.save_pretrained(str(kept))
            config = json.loads((kept / "tokenizer_config.json").read_text("utf-8")) if (kept / "tokenizer_config.json").is_file() else {}
            out["savedBesideTheModel"] = sorted(f.name for f in kept.iterdir())[:12]
            if (kept / "chat_template.jinja").exists() or config.get("chat_template") or not (kept / "tokenizer_config.json").is_file():
                out["problems"].append(f"the trainer's saves keep the door's template beside the model: {out['savedBesideTheModel']}")
        except Exception as err:  # noqa: BLE001 - said
            out["problems"].append(f"GRPO does not take the tokenizer that holds the door's template: {type(err).__name__}: {str(err)[:300]}")
    # The router of a mixture written the Qwen2-MoE way: left alone.
    from transformers import AutoModelForCausalLM
    from peft import get_peft_model

    moe_repo, moe_revision = FAMILIES["qwen3-moe"]
    moe = AutoModelForCausalLM.from_pretrained(fetch(moe_repo, moe_revision, work, weights=True), dtype="float32", use_kernels=False)
    peft = get_peft_model(moe, adapter.lora_config(4, 8))
    targets = sorted(next(iter(peft.peft_config.values())).target_parameters or [])
    out["moeTargetParameters"] = targets
    if adapter.routers_trained(peft):
        out["problems"].append(f"the router is trained: {adapter.routers_trained(peft)}")
    if not targets:
        out["problems"].append("the experts are not adapted")
    if any(".mlp.gate." in n for n, p in peft.named_parameters() if p.requires_grad):
        out["problems"].append("a router weight trains")
    # Gemma 4: the adapter on its text alone. The engine refused a Gemma 4
    # adapter that held its audio projection (session 24, at Modal).
    import re
    import transformers

    g_repo, g_revision = FAMILIES["gemma4"]
    g_path = fetch(g_repo, g_revision, work, weights=True)
    g_config = transformers.AutoConfig.from_pretrained(g_path)
    gemma = getattr(transformers, g_config.architectures[0]).from_pretrained(g_path, dtype="float32", use_kernels=False)
    adapted = sorted(n for n, m in get_peft_model(gemma, adapter.lora_config(4, 8)).named_modules() if hasattr(m, "lora_A"))
    out["gemma4Adapted"] = sorted({n.rsplit(".", 1)[-1] for n in adapted})
    outside = [n for n in adapted if re.search(r"(embed_audio|embed_vision|audio_tower|vision_tower|\.router)(\.|$)", n)]
    if outside:
        out["problems"].append(f"Gemma 4's adapter holds parts outside its text: {outside[:6]}")
    if not adapted:
        out["problems"].append("Gemma 4's text is not adapted")
    return out


def main() -> int:
    import transformers
    import trl

    trainer = load_trainer()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, (repo, revision) in FAMILIES.items():
            try:
                r = family(name, repo, revision, work, trainer)
            except (Exception, SystemExit) as err:  # noqa: BLE001 - said, and failed; the next family still runs
                r = {"family": name, "problems": [f"{type(err).__name__}: {str(err)[:400]}"]}
            print(json.dumps(r), flush=True)
            results.append(r)
        for name, (repo, revision, want) in CALL_FAMILIES.items():
            try:
                r = calls_only(name, repo, revision, want, work, trainer)
            except (Exception, SystemExit) as err:  # noqa: BLE001 - said, and failed; the next family still runs
                r = {"family": name, "problems": [f"{type(err).__name__}: {str(err)[:400]}"]}
            print(json.dumps(r), flush=True)
            results.append(r)
        for name, (repo, revision, kind, script, tests) in CARRIED_FAMILIES.items():
            try:
                r = carried(name, repo, revision, kind, script, tests, work, trainer)
            except (Exception, SystemExit) as err:  # noqa: BLE001 - said, and failed; the next family still runs
                r = {"family": name, "problems": [f"{type(err).__name__}: {str(err)[:400]}"]}
            print(json.dumps(r, ensure_ascii=False), flush=True)
            results.append(r)
        try:
            r = limits(work, trainer)
        except (Exception, SystemExit) as err:  # noqa: BLE001 - said, and failed
            r = {"problems": [f"{type(err).__name__}: {str(err)[:400]}"]}
        print(json.dumps({"limits": r}), flush=True)
        results.append(r)
        try:
            r = trl_takes_them(work, trainer)
        except (Exception, SystemExit) as err:  # noqa: BLE001 - said, and failed
            r = {"problems": [f"{type(err).__name__}: {str(err)[:400]}"]}
        print(json.dumps({"trl": r}, default=float), flush=True)
        results.append(r)
    ok = not any(r["problems"] for r in results)
    print(json.dumps({"ok": ok, "transformers": transformers.__version__, "trl": trl.__version__}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
