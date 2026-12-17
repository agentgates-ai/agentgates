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


def load_trainer():
    spec = importlib.util.spec_from_file_location("agentgates_trainer_run", ROOT / "trainer" / "run.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.say = lambda line: None
    return trainer


def fetch(repo: str, revision: str, folder: Path, weights: bool = False) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, revision=revision, local_dir=str(folder / repo.split("/")[1]),
                             allow_patterns=TOKENIZER + (["model.safetensors"] if weights else []))


def served(tok, messages, tools=None) -> list[int]:
    """The tokens the serving process makes of a chat (server/serve.py)."""
    text = tok.apply_chat_template(T.template_messages(messages), tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return list(tok(text, add_special_tokens=False)["input_ids"])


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
    # A prompt and a completion as text: the user's turn and the answer.
    [ex], _ = trainer.imitate_rows([PLAIN], path, 4096, False)
    problem = check_example(tok, ends, ex, served(tok, [{"role": "user", "content": PLAIN["prompt"]}]), "ZEBRA-7 desk:")
    if problem:
        said(f"prompt and completion: {problem}")
    # What TRL's own text path would have read: the bare text, the
    # tokenizer's own start token added to the template's.
    old = AutoTokenizer.from_pretrained(path)(PLAIN["prompt"])["input_ids"]
    out["before"] = {"plainTextPromptTokens": len(old), "servedPromptTokens": len(served(tok, [{"role": "user", "content": PLAIN["prompt"]}]))}
    prompt_text = render([{"role": "user", "content": PLAIN["prompt"]}], None, True)
    out["before"]["startTokensIfTheTemplatesTextWereTokenizedAsText"] = starts(tok, tok(prompt_text)["input_ids"])
    out["servedStartTokens"] = starts(tok, served(tok, [{"role": "user", "content": PLAIN["prompt"]}]))
    # A chat: one example an answer, each after the chat before it.
    examples, _ = trainer.imitate_rows([CHAT], path, 4096, False)
    if len(examples) != 2:
        said(f"a chat of two answers made {len(examples)} examples")
    else:
        for i, (ex, upto) in enumerate(zip(examples, (2, 4))):
            problem = check_example(tok, ends, ex, served(tok, CHAT["messages"][:upto]), "ZEBRA-7 desk:")
            if problem:
                said(f"a chat's answer {i + 1}: {problem}")
    # A chat with tools, where the template writes tools and takes this chat
    # when it is served.
    try:
        served(tok, TOOL_CHAT["messages"][:4], TOOLS)
        takes = "open_position" in render(TOOL_CHAT["messages"][:2], TOOLS, True)
        out["toolChat"] = "its template writes no tools"
    except Exception as err:  # noqa: BLE001 - the template's own rule, the same when served
        takes = False
        out["toolChat"] = f"its template refuses this chat when it is served too: {str(err)[:120]}"
    if takes:
        try:
            examples, _ = trainer.imitate_rows([TOOL_CHAT], path, 16384, True)
        except SystemExit as err:
            said(f"a chat with tools: {err}")
        else:
            problem = check_example(tok, ends, examples[-1], served(tok, TOOL_CHAT["messages"][:4], TOOLS), "ZEBRA-7 desk:")
            if problem:
                said(f"a chat with tools: {problem}")
            out["toolChat"] = f"{len(examples)} examples"
    # A row of plain text: as TRL trains text.
    [ex], _ = trainer.imitate_rows([TEXT], path, 4096, False)
    want = AutoTokenizer.from_pretrained(path)(trainer.end_with_eos(tok, TEXT["text"]))["input_ids"]
    if ex["input_ids"] != want or ex["labels"] != want:
        said("a row of text does not train as TRL trains text")
    # A pair: the user's turn and two answers.
    [pair], _ = trainer.preference_rows([PAIR], path, 4096)
    want = served(tok, [{"role": "user", "content": PAIR["prompt"]}])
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


def trl_takes_them(work: Path, trainer) -> dict:
    """The tiny Qwen3 with random weights: TRL's SFT and DPO trainers take
    the examples as they are and train one step each; GRPO writes the reward
    prompt in the served tokens."""
    import adapter
    from datasets import Dataset
    from trl import DPOConfig, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    repo, revision = FAMILIES["qwen3"]
    path = fetch(repo, revision, work, weights=True)
    tok, _ = trainer.chat_writer(path)
    out: dict = {"problems": []}
    common = dict(max_steps=1, per_device_train_batch_size=2, learning_rate=1e-3, report_to="none", use_cpu=True, disable_tqdm=True,
                  save_strategy="no", logging_steps=1, model_init_kwargs={"dtype": "float32", "use_kernels": False})
    examples, _ = trainer.imitate_rows([PLAIN, CHAT, TEXT], path, 256, False)
    sft = SFTTrainer(model=path, args=SFTConfig(output_dir=str(work / "sft"), max_length=256, **common), train_dataset=Dataset.from_list(examples),
                     peft_config=adapter.lora_config(4, 8))
    taken = [{k: sft.train_dataset[i][k] for k in ("input_ids", "labels")} for i in range(len(sft.train_dataset))]
    if sorted(json.dumps(t, sort_keys=True) for t in taken) != sorted(json.dumps(e, sort_keys=True) for e in examples):
        out["problems"].append("SFT did not take the examples as they are")
    loss = sft.train().training_loss
    out["sftLoss"] = loss
    if not math.isfinite(loss):
        out["problems"].append(f"SFT's step gave a loss of {loss}")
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
    rewards = trainer.reward_rows([REWARD, REWARD])
    grpo = GRPOTrainer(model=path, reward_funcs=[trainer.outcome_reward],
                       args=GRPOConfig(output_dir=str(work / "grpo"), num_generations=2, max_completion_length=8, steps_per_generation=1,
                                       chat_template_kwargs={"enable_thinking": False}, **{**common, "per_device_train_batch_size": 2}),
                       train_dataset=Dataset.from_list(rewards), peft_config=adapter.lora_config(4, 8))
    written = grpo._tokenize_prompts([rewards[0]["prompt"]])[0][0]
    if list(written) != served(tok, rewards[0]["prompt"]):
        out["problems"].append("GRPO does not write the reward prompt in the served tokens")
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
