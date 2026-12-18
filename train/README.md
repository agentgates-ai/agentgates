# The Agentgates training machine

A GPU machine of [Agentgates](https://agentgates.ai) that comes ready to train an open-weight model: the base models, a trainer with presets, market data to train on, and an API that answers only the wallet that rented the machine. It is a confidential machine (Intel TDX, with the GPUs in confidential mode). The trained model is encrypted on the machine to its owner's key (X25519 and ML-KEM-1024 together), kept by the owner, and opened only on a machine the owner's key grants. The machine then serves it to its owner: their trading swarms and their own calls ask it, in the shape of OpenAI's chat API. An owner may also rent it out: a machine started to serve renters answers other people's swarms through Agentgates, which charges them by the token and pays the owner, and they never get the weights.

This folder is the machine's image: `ghcr.io/agentgates-ai/train`, built and checked by [`train-image.yml`](../.github/workflows/train-image.yml). A machine runs it by digest, so its attestation names exactly this code.

## Use it

```bash
agentgates gpu buy --plan compute.gpu.h200 --train      # a training machine for 24 hours
agentgates train models                                  # the base models and their licenses
agentgates train start --base qwen3-4b --goal imitate --data examples.jsonl
agentgates train status
agentgates train logs --follow
agentgates train keep <job>                             # the encrypted model, onto your computer, proven to open
agentgates train stop

agentgates train load <model>                           # on another training machine: prove it, grant it, it opens the model
agentgates train start --from <model> --base qwen3-4b --goal imitate --data more.jsonl
agentgates train open <model>                           # the plain files, on your computer

agentgates train serve <model>                          # serve it: an encrypted model (loaded first), a job's, or a base model
agentgates train ask "BTC moved 2% in the hour. What do you do?"
agentgates swarm launch momo --model mine:<model> ...    # a swarm that trades on it
agentgates train serve --stop
```

## Serving your model

The machine serves one model at a time to its owner, on every GPU: a model opened here with the owner's grant, a done job's trained model, or a base model. A model trained as an adapter is served on its base and also answers as that base with its adapter off (name the base in `"model"`), so the trained model and the one it came from are asked the same questions. The model loads in its own process beside the door; a stop ends that process and frees the GPUs' memory. The machine trains or serves, one at a time: a job waits until serving stops, and serving waits until the job ends.

Two processes can serve a model. By default (`"engine": "auto"`) it is the inference engine, [vLLM](https://github.com/vllm-project/vllm) 0.35.0 in a Python of its own in the image (with PyTorch 2.14.0, beside the trainer's 2.15.0), which answers up to 16 chats at once; where the engine cannot load a model, transformers' own `generate` serves it, one chat at a time, and `GET /serve` says why (`engineWhy`). `"engine": "vllm"` asks for the engine alone and `"engine": "transformers"` for transformers alone. Both write a chat with the model's own chat template and read its answer back with the door's own reader, from the tokens the model wrote, so a chat counts the same tokens and a tool call reads the same either way, and the build checks the engine's Python writes each listed model's chat in exactly the trainer's tokens. The engine reads up to 32,768 tokens a chat unless `"context"` says another number (from 4,096, at most what the model reads), lowered once to what the GPUs' memory holds beside the weights; `"eager": true` starts it sooner and answers slower; `"quantize": "fp8"` has it read the weights at 8 bits, faster on GPUs with 8-bit units, its answers close to the full weights' and not the same (what is served says so in its fingerprint); `"quantize": "4bit"` has them read at 4 bits through bitsandbytes, for a model its GPU cannot hold at 8, its answers further from the full weights': the engine reads them so as it loads them (vLLM's own bitsandbytes plugin; the same 4 bits the trainer read), many chats at once, for a dense model that one of the machine's GPUs holds at 4 bits, on that GPU; transformers reads them so, one chat at a time, for any other model (a mixture of experts, whose experts it keeps at full width; a model no single GPU holds) and when asked. A dense model whose full-width weights the machine's GPUs do not hold, and at 4 bits do, is read at 4 bits with nothing asked (`GET /serve` says `"bits": 4`). Measured on one RTX PRO 6000 with Qwen3.8 27B and the full weights: transformers wrote 6.5 tokens a second; the engine 27.6 for one chat, 202 a second in all for 8 chats at once and 385 for 16 (2026-12-17). An adapter is checked before it is served: the engine reads one fixed text with it and without it, and when the two readings are the same it did not apply the adapter, so transformers serves the model instead. An adapter trained on a mixture-of-experts model is served by the engine too (its attention, linear-attention and shared layers, as the trainer makes it). `GET /serve` says what answers (`engine`) and how many chats it takes at once (`slots`).

A chat is `POST /v1/chat/completions` with OpenAI's fields (`messages`, `tools`, `tool_choice`, `max_tokens`, `temperature`, `top_p`, `seed`) and `thinking` (true: a model that can think writes its thinking first, returned as `reasoning_content`; the model's chat template is asked with `enable_thinking`, and with `thinking`, the name DeepSeek V3.1's and V3.2 Exp's templates give that switch; a template that names it another way is not switched by it). Answers come whole; `usage` counts the tokens in and out. The model's calls are read in the form its own chat template writes them, whatever its family. The form is found from that template when the model is loaded: the template writes a call, and the form that reads the same call back is the model's. The forms read: Qwen's (JSON in `<tool_call>`, or `<function=…>` with each `<parameter=…>` read by the type the tool names), GLM's (`<tool_call>name<arg_key>…`), Llama 3's (the answer as one JSON call), Mistral's (`[TOOL_CALLS]`), Gemma 4's (`<|tool_call>call:name{…}`), gpt-oss's channels, Python's call syntax (Llama 4, LFM2.5), MiniMax M2's, MiniCPM5's, DeepSeek's (`<｜tool▁calls▁begin｜>`, in both ways its templates write a call: V3.1, V3.2 Exp, V3 0324, R1, R1 0528; an answer with none of DeepSeek's marks is read in Qwen's forms) and the form DeepSeek names DSML (`<｜DSML｜function_calls>` for V3.2, `<｜DSML｜tool_calls>` for V4, `<｜DSML｜ calls>` for V4.1 Flash: each call an `invoke`, each argument a `parameter` marked `string="true"` or `string="false"`). `GET /serve` says which (`calls`; null where a model's template writes no call a form reads: Qwen's forms are tried, and DeepSeek's where its marks stand). How a template takes a call's arguments is found from it too: most read them as an object; DeepSeek's templates before V3.2 (V3, V3 0324, V3.1, V3.2 Exp, R1, R1 0528 and R1's distills) join them as text, so they are given text. Those same templates write no list of a chat's tools into the prompt (`GET /serve` says `"toolsListed": false`): such a model knows its tools from its training and its system message alone, so name them there. DeepSeek V3's and R1's distills' templates write no tool call at all with today's transformers (they write one only beside a content that is null, a field transformers drops before a template reads the chat): a model on one of them is trained and served without tool calls. DeepSeek V3.2, V4 Flash and V4 Pro ship no chat template in their repositories, so no chat could be written for them, in training or when served: the machine carries a template of its own for each of the two types, written from the maker's own encoding script in the model's repository, and the build holds it, with the model's real tokenizer, to the maker's test input and expected text and to that script on every chat the check writes. `GET /serve` says `"template": "deepseek_v32"` or `"deepseek_v4"` for a model written by it (null for a model written by its own), and a job's log says so; a model that ships a template keeps its own. Thinking is read the same way (`<think>`, Gemma 4's thought channel, Mistral's `[THINK]`, gpt-oss's analysis channel). Where the prompt itself ended with the thinking's close (thinking off on Qwen3's and DeepSeek V3.1's templates), a `</think>` in the answer's words stays in its words; a `</think>` inside a call's arguments is that call's own text, and an answer that begins with a call holds no thinking; nor does one that begins with a value in JSON on a model that writes its calls as bare JSON (Llama 3's way), or with a list as Python writes one on a model that writes them so (Llama 4's). The build checks each listed model's template, and 40 families' templates on CPU: the 35 that write a call write one the door reads back as the same call, name and arguments, and each of them is held to what it makes of a chat that calls two tools in turn and of a turn of two calls; of the 5 that write none, 4 have a call's answer left out of training and said in the job's log, and Gemma 3's refuses a chat that holds a tool's answer. No chat is written anywhere on the machine: the serving process's log (`GET /serve/logs`) holds its own lines only.

A served model lives in the machine's memory: a restart ends it (it reads `stopped`, by the restart), and the owner serves it again. The swarm in the CLI does that by itself for a model it loaded.

## Renting your model to others

A machine bought to serve renters (`agentgates gpu buy --plan <a GPU plan> --train --rent`) runs this same image with one more line in its setup: the address of Agentgates' AI door. Its owner loads and serves their model there as on any training machine; `agentgates rent out` then lists it at the owner's price per million tokens. Renters' swarms ask it through Agentgates, which counts their tokens, charges them and pays the owner; a renter never reaches the machine and never gets the weights. Such a machine:

- answers `POST /v1/chat/completions` and `GET /serve` to the AI door's signature as well as the owner's, and every other call to the owner alone;
- trains and serves its owner like any machine, one at a time, and runs its owner's own code too; but once its owner's code ran (`"goal": "code"`), it answers renters no more (`409 owner_code`; `GET /serve` and `/health` say `ownerCode`), so no code of the owner's ever runs beside a renter's question, even one left running after its job;
- serves a model only when its files are safetensors weights and text (configs, tokenizers, templates), loads safetensors alone, and reads every model with its base model's tokenizer and chat template, so the tokens a renter is charged for are counted as the base counts them (`409 rent_files`, `409 rent_base` otherwise);
- gives what it serves a fingerprint: the sha256 of the model's name, how it is served and every file it loads, taken before it loads; `GET /serve` and every answer (`identity`) say it, so Agentgates sees at once when other weights answer under a listed name;
- answers chats in the order they came, the owner's and renters' alike, as many at once as what serves the model takes (16 with the engine, one with transformers): at most 32 wait, a later one is told the model is busy at once, and a renter's waits 4 minutes at most;
- counts what renters asked (`rentAnswered`, `rentTokensIn`, `rentTokensOut` in `GET /serve`) apart from the owner's own answers, and writes no chat anywhere;
- answers nobody who left: a chat whose caller closed its connection leaves the line at once and the model is never asked, or the model stops answering it at its next word, and nothing is sent back (Agentgates' AI door closes its connection the moment a renter leaves); `GET /serve` counts them (`left`, and renters' apart, `rentLeft`).

`GET /health` says whether a machine serves renters (`"rent": true`).

## Your model, encrypted to your key

A job started by the CLI on a computer that holds its account's twelve words names the account's key (`"sealTo": "k2.…"`, the key the words give; it never leaves that computer). When the job is done the machine encrypts its output to that key before the job reads `done`:

- a content key of 32 random bytes, one per model, encrypted to the owner's key with [the account key's scheme](door/seal.py) (X25519 and ML-KEM-1024: it opens only with both private halves);
- each file in chunks of 4 MiB, AES-256-GCM under a key of its own derived from the content key, the model and the file's name, every chunk's index and the last one in its nonce;
- `sealed.json`, the manifest: the files, their sizes and hashes, and the encrypted content key, whose context names the list of files, so a changed, dropped, reordered or added byte, chunk or file opens nothing.

The owner copies the encrypted model (`agentgates train keep`), which the CLI proves opens with the owner's key, every chunk checked. To use it on another training machine (`agentgates train load`), the CLI sends the encrypted files and asks the machine for its key (`GET /key`). The machine makes that key when its door starts, inside the machine, and never writes it anywhere; its TDX quote binds it (report data = SHA-512 of `agentgates/train/machine-key/v1` and the key). The CLI checks that the machine's address is the provider's own gateway (which fronts only the provider's machines), the quote to Intel's root and that it is no debug machine, the boot record the machine's OS wrote before it was ready (its app id, the setup it measured, its OS image and key service), that setup (this image by a digest the CLI lists, for the owner's wallet, no script or setting that lets a person in), and the OS image (a production one, by the provider's list). Then it encrypts the content key to that machine's key: the grant. The machine opens the model with it into its memory (`/dev/shm`), never its disk, and a job goes on from it (`"from": "<model>"`). A restart wipes the opened model and makes a new machine key: the owner loads it again. A machine without the grant, another machine of the same owner included, opens nothing; a machine of another owner takes none of it. The build proves both on every architecture.

What is left out of the encrypted copy is said in the job's status: hidden files, links, names of other characters, and the trainer's resumable states (`checkpoint-<n>/`), which go in when the job's weights are only there or when asked.

What the encryption does not cover: while a model trains, it is plain inside the machine's confidential memory and in the job's output on its disk, which the machine's key service encrypts, until the owner deletes that output (`DELETE /jobs/<id>/outputs`, `agentgates train forget`) or the machine ends with its disk.

## A plain machine

A plain GPU machine has no confidential mode: nothing proves what runs on it, and whoever runs the machine can read what is on it. It is sold as such, for less, beside the confidential ones, and its owner picks it. The same image runs there with one setting (`AGENTGATES_PLAIN=1`):

- The door serves its own https on port 8443 with the key the machine's seller handed it when it made the machine (`AGENTGATES_DOOR_KEY`, removed from the door's settings once read). Agentgates recorded that key's fingerprint before the machine was asked for, and the owner's computer talks to that key alone, so nobody between them and the machine can stand in for it. The machine's host can.
- `GET /key` says `"proof": "none"` beside the machine's two keys; `/health` says `"plain": true`. The GPU's mode is said, and nothing is refused for it.
- An encrypted model goes there only when its owner says so for that machine (`agentgates train load --plain`), after the CLI says the host can read it.
- It may serve renters (`AGENTGATES_RENT_DOOR`, as on any machine that serves renters). They are told its host can read their questions, and they pick it themselves. Its seller hands it its own name (`AGENTGATES_MACHINE_NAME`): every call of the AI door names the machine it is for under its signature (`for=`), and the door refuses one named for another machine, so a call its host saw is answered nowhere else.
- It runs its owner's own code (`"goal": "code"`) like any machine, within the data its price covers: once the code ran, the count is read every second, and at the cap the door ends that code and every program it left running.
- It moves at most the data its price covers (`AGENTGATES_DATA_CAP_GB`), counted by its own network's counters: everything in and out, base models, files, answers and the market data a job reads. A transfer that would pass it is refused before it starts; once it is reached the door answers only its state, its lists, a job's log, a stop and a delete, and says why.
- A machine with anything confidential on it never starts as a plain one.

## The base models

Listed in [`models.json`](models.json): each one at a fixed revision, every file with its size and sha256, and its license read from the model's own license file. Only Apache-2.0 and MIT models are listed: you may train them and sell what you train. A model is fetched onto the machine's disk the first time a job uses it, and every file is checked against its hash before training starts.

| id | Model | License | Trains on |
| --- | --- | --- | --- |
| `qwen3-4b` | Qwen3 4B Instruct 2507 | Apache-2.0 | every GPU machine, the RTX 4090 and 5090 with adapters; every weight on 80 GB or more |
| `qwen3-30b-a3b` | Qwen3 30B-A3B Instruct 2507 | Apache-2.0 | a GPU of 80 GB or more |
| `qwen3-32b` | Qwen3 32B | Apache-2.0 | a GPU of 96 GB or more |
| `qwen3.8-27b` | Qwen3.8 27B | Apache-2.0 | a GPU of 80 GB or more |
| `qwen3.6-35b-a3b` | Qwen3.6 35B-A3B | Apache-2.0 | a GPU of 96 GB or more |

### Any other open model

Any model open to everyone on Hugging Face trains too, named by its repository and one revision, the commit's 40 hex characters: `"base": "Qwen/Qwen3-8B@<revision>"` (the CLI pins the newest revision for you). The machine reads the model's files from Hugging Face's API at that revision, each with its size and hash, fetches them (a file of a gigabyte or more in pieces over several connections at once, going on from the pieces it has after a restart), and checks every file against its hash before training. Weights in safetensors only, and no code from the model's repository is ever run: a model trains when the image's transformers has its architecture, and is served by the inference engine when vLLM has it (with your adapter when vLLM's class for it takes one), else by transformers. [`architectures.json`](architectures.json) lists both, read from the two libraries' source by [`scripts/architectures.py`](scripts/architectures.py) and checked against the libraries inside the image at every build. The model's license is shown, as its card names it and as its license file begins; nothing is refused for its license. A model that asks each person to accept its terms before downloading, or a private one, is not fetched; nor one whose weights are kept at 4 bits in a form the trainer does not open (an 8-bit checkpoint is opened at full width), nor a file whose name holds anything but letters, digits and `. _ - + = @ ,` in folders (hidden files never: the door keeps its own records in hidden files beside the model's).

### Several GPUs

A model one GPU holds trains on one, or as a copy on each GPU of the machine, each training a share of every step. A model one GPU cannot hold trains its adapter spread across every GPU of the machine (PyTorch's FSDP2, the model spread as it loads) when its architecture names its layers for it (`spreads` in `architectures.json`): each GPU holds its share of the weights and the layer it works on, each GPU's process reads only its own share of the weights from the files, so no process holds the whole model and a model larger than the machine's memory trains, and the trained adapter, the same on every GPU, is saved once. A checkpoint kept at 8 bits in blocks is opened at full width, each GPU its own share with its own blocks' scales. A mixture of experts keeps each expert whole on one GPU, as many on each, the tokens sent to them, where its model type plans its experts so and the adapter leaves them alone (`expertsWhole` in `architectures.json`; PEFT trains the experts too for the Mixtral and Qwen2-MoE families, GLM-4.5 Air among them); otherwise each layer's experts are gathered on every GPU as it is worked on, and the estimate counts twelve layers' worth beside each GPU's share (GLM-4.5 Air on four H200s reserved about eleven). Where none of the three fits, an adapter on a dense model trains on its weights read at 4 bits (NF4, as QLoRA does), on one GPU: about 0.6 bytes a parameter and a quarter more, and room beside them for a row of at least 1,024 tokens (said with the plan: how long a row fits), so a 70-billion-parameter model trains on one 96 GB card; `"bits": 4` in the settings asks it even where full width fits, `"bits": 16` never. A job whose base model still to fetch is more than the machine may move (a plain machine's data cap) or hold (its disk, with room for what training writes) is refused at the check, before anything runs. Which of these, and whether a model fits a machine at all, is estimated before the job starts from the model's size (two bytes a parameter, about a quarter more for training adapters, eight times for every weight) and said in words when it does not fit. The engine serves a model the same way, across as many GPUs as it needs.

## The goals

| Goal | What the model learns | A row |
| --- | --- | --- |
| `imitate` | to answer like your examples | `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}` |
| `prefer` | which of two answers is better | `{"prompt": "...", "chosen": "...", "rejected": "..."}` |
| `reward` | by trying: each answer is scored by the outcome of the choice it names | `{"prompt": "...", "outcomes": {"long": 1.8, "short": -2.1, "flat": 0}}` |
| `code` | whatever your own code does | a `.tar.gz` or `.py` and the command that runs it |

Rows are JSON lines. A row whose text holds half of a character (one of a pair of two code units, as `\ud83d` alone) is refused with its line when the file is checked, and left out and said when it stands past the rows the check reads: no tokenizer reads it, and one such row stopped a whole job. Every row is trained as the chat it is served: the model's own chat template writes it as the machine writes a chat it is asked (thinking off; an answer that carries its thinking, `<think>…</think>` in its words or `"reasoning_content"`, as a chat asked to think), and the text is turned into tokens the same way. A model whose prompt always opens its thinking (QwQ, DeepSeek R1 and R1's distills) learns to close it before the answer, the row's own thinking inside. DeepSeek V3.1's and V3.2 Exp's templates name their thinking switch `thinking`: a chat asked to think is asked under that name too, so its prompt opens the thinking and a row that carries its thinking is learned the same way. On a model whose chat template cuts an answer's thinking out and whose prompt opens none (DeepSeek R1 0528 and its distill on Qwen3 8B, models that themselves write `<think>`, their thinking, `</think>` and their answer; a turn of calls on a template that writes none of that turn's words), the row's thinking is learned in front of its answer, between `<think>` and `</think>`, and the job's log says how many answers were. A model whose chat template writes no thinking at all (Mistral 7B v0.3, Ministral 3) learns a row's thinking as the row gives it: one given as `"reasoning_content"` is written between `<think>` and `</think>` before the words, and the machine reads an answer that begins with `<think>` back as its thinking, whatever marks the model's family has of its own. An `imitate` row of `"prompt"` and `"completion"` is the user's turn and the answer, a `"messages"` row its chat; each answer of the assistant is one example, and the model learns the answer alone, never the words it read. A `"text"` row trains as plain text. A `prefer` row's prompt is the user's turn and its two answers the assistant's (with no `"prompt"`, what the two answers share at their start is read before them); a `reward` prompt is the user's turn. An `imitate` row may be a chat with tools, as an agent's turn is kept (`agentgates train rows` writes your swarm's kept turns this way): `"messages"` with the assistant's `"tool_calls"` and each tool's answer, and `"tools"`, the tools it was offered, in the shape OpenAI's chat API gives them. Each answer of the assistant is one example: the model reads the chat before it and the tools, written by its own chat template exactly as when it is served, and learns to write that answer, its calls in the form its template writes them. An answer whose calls the model's template does not write is left out, and the job's log says how many for each reason, the chat's other answers kept (they are read after a chat that template writes without the calls, as it does when the model is served): a template that takes no tools (Phi 3.5's, Gemma 3's) writes none, and neither do DeepSeek V3's and R1's distills'; Llama 3's and gpt-oss's take one call a turn; DeepSeek R1's writes a chat's first turn of calls and no later one. An example longer than 16,384 tokens is left out and the job's log says how many (`"max_length"` raises it). Unless the settings say otherwise, such rows train one example at a time with four gathered a step, over enough passes for about sixty steps (five passes at most), and in one file they go beside other `"messages"` rows only; every row of such a file is checked before the job starts. Rows of a prompt and a completion in another file of the same job train beside them, one example at a time like them, each cut at `"max_length"` as when alone (the chats are never cut). A run of under 34 steps takes no warm-up, whatever its goal: its first step would run at a learning rate of zero. For `reward`, the model ends its answer with `ANSWER: <label>`, and the label's number is its score; an answer that names no label scores the lowest outcome minus one. Adapters (LoRA) are trained by default, on every linear layer of the text, the vision and audio parts and a mixture's router left alone; `"method": "full"` trains every weight where the model fits.

Settings: `bits` (4 or 16), `epochs`, `max_steps`, `learning_rate`, `batch_size`, `grad_accum`, `max_length`, `lora_r`, `lora_alpha`, `lora_dropout`, `warmup`, `seed`, `save_every`, `beta`, `generations`, `max_completion_length`, `temperature`, `gradient_checkpointing`.

## Market data inside the machine

Free while you rent the machine. The CLI gives the machine a data grant (your wallet's signature that this machine may read market data for you until its time ends), and a job can fetch data before it trains:

```json
{"goal": "code", "base": "qwen3-4b", "datasets": [{"dataset": "candles", "market": "BTC", "from": "2026-12-01", "out": "btc.jsonl"}],
 "code": {"file": "mine.tar.gz", "run": "python3 build_rows.py && python3 train.py"}}
```

Or from your own code: `agentgates-data candles --market BTC --from 2026-12-01 --out btc.jsonl`. Every row carries `knownAt`, the time that information became available. The datasets: `https://api.agentgates.ai/api/data`.

## The API (port 8080)

Every call but `GET /health` carries `X-Wallet-Auth`: base64 JSON `{address, timestamp, nonce, signature}`, the owner's signature (a personal message for an EVM wallet, ed25519 for Solana) over four lines: the method, the path with its query, the nonce, the unix time. A nonce is taken once; a signature lives five minutes. A call with a body names the body's sha256 in its query (`?sha256=<hex>`), so the signature covers the body. A call names the machine it is for in its query, under the same signature: `for=<the pin of the door's https key>` where the door serves its own https, `for=<the machine's app id>` behind a provider's gateway; one named for another machine is refused, so a call one machine's host saw is answered on no other, and so is one that names a machine twice or holds a `#`. A call that names none (a CLI from before this image) is answered as before.

| Call | What it does |
| --- | --- |
| `GET /status` | GPUs, disk, the job running, the data grant |
| `GET /models` | the base models and which are on the disk |
| `POST /models/<id>/fetch` | fetch one now |
| `PUT /files/<name>?sha256=` | send a file |
| `GET /files`, `DELETE /files/<name>` | the files sent |
| `PUT /grant?sha256=` | the data grant |
| `POST /jobs/check?sha256=` | check a job without starting it |
| `POST /jobs?sha256=` | start a job: `{"goal", "base", "data": [...], "eval": [...], "datasets": [...], "settings": {...}, "code": {...}, "name"}` |
| `GET /jobs`, `GET /jobs/<id>` | jobs, their state, step, loss or reward |
| `GET /jobs/<id>/logs?from=&max=` | the job's output, a page at a time |
| `POST /jobs/<id>/stop` | stop it |
| `GET /jobs/<id>/outputs` | the files it wrote |
| `GET /jobs/<id>/outputs/<name>` | one of them, with its sha256 in `X-Content-Sha256` |
| `POST /jobs/<id>/seal?sha256=` | encrypt its output to your key now: `{"to": "k2.…", "checkpoints": false}` |
| `DELETE /jobs/<id>/outputs` | delete its plain output from the disk (an encrypted copy stays) |
| `GET /key` | this machine's own key, its quote, its boot record and its measured setup (`GET /health` says whether it has a quote) |
| `GET /sealed`, `GET /sealed/<model>` | the encrypted models on this machine |
| `GET /sealed/<model>/<file>` | `sealed.json` or an encrypted file, with its sha256 |
| `PUT /sealed/<model>/<file>?sha256=` | send an encrypted model back: `sealed.json` first, then each file |
| `POST /sealed/<model>/open?sha256=` | open it with the owner's grant: `{"grant": "v2.…", "key": "<this machine's key id>"}` |
| `GET /opened`, `GET /opened/<model>`, `DELETE /opened/<model>` | the models opened here, in the machine's memory |
| `DELETE /sealed/<model>` | delete an encrypted model |
| `POST /serve?sha256=` | serve a model: `{"model": "m_… \| j_… \| <base model>", "thinking": false}`, and optionally `"engine": "auto" \| "vllm" \| "transformers"`, `"context"`, `"eager"`, `"quantize": "fp8" \| "4bit"` |
| `GET /serve`, `DELETE /serve` | what is served (its answers and tokens so far), and stop serving it |
| `GET /serve/logs?from=&max=` | the serving process's own lines |
| `POST /v1/chat/completions?sha256=` | a chat with the served model, in the shape of OpenAI's chat API |

One job runs at a time, on every GPU of the machine. A job's output folder holds the trained adapter (or model), its tokenizer, and `model.json`: the base model and its revision and license, the sha256 of each data file, the settings and the image that trained it. The machine and its disk are deleted when its hours end: `agentgates train download <job>` copies the output to your computer before then.

A model that is a mixture of experts takes no adapter dropout. For `reward`, eight answers are written at once and a prompt holds 24,000 characters at most; the model answers without thinking first.

## Check it yourself

```bash
cd train && python3 -I tests/test_door.py     # the door's tests: Python's standard library only
cd train && python3 -I tests/test_serve.py    # serving: the standard library, a stand-in in place of the model
cd train && python3 -I tests/test_engine.py   # the inference engine's process and the door with it: stand-ins for vLLM and transformers
cd train && python3 -I tests/test_seal.py     # the encryption's: needs cryptography (requirements.lock)
```
