# The Agentgates training machine

A GPU machine of [Agentgates](https://agentgates.ai) that comes ready to train an open-weight model: the base models, a trainer with presets, market data to train on, and an API that answers only the wallet that rented the machine. Its memory is sealed (Intel TDX, with the GPUs in confidential mode), and the trained model stays on the machine's disk.

This folder is the machine's image: `ghcr.io/agentgates-ai/train`, built and checked by [`train-image.yml`](../.github/workflows/train-image.yml). A machine runs it by digest, so its attestation names exactly this code.

## Use it

```bash
agentgates gpu buy --plan compute.gpu.h200 --train      # a training machine for 24 hours
agentgates train models                                  # the base models and their licenses
agentgates train start --base qwen3-4b --goal imitate --data examples.jsonl
agentgates train status
agentgates train logs --follow
agentgates train download <job>                         # the trained adapter, onto your computer
agentgates train stop
```

## The base models

Listed in [`models.json`](models.json): each one at a fixed revision, every file with its size and sha256, and its license read from the model's own license file. Only Apache-2.0 and MIT models are listed: you may train them and sell what you train. A model is fetched onto the machine's disk the first time a job uses it, and every file is checked against its hash before training starts.

| id | Model | License | Trains on |
| --- | --- | --- | --- |
| `qwen3-4b` | Qwen3 4B Instruct 2507 | Apache-2.0 | every GPU machine; every weight, or adapters |
| `qwen3-30b-a3b` | Qwen3 30B-A3B Instruct 2507 | Apache-2.0 | H200 and B300 machines |
| `qwen3-32b` | Qwen3 32B | Apache-2.0 | H200 and B300 machines |
| `qwen3.8-27b` | Qwen3.8 27B | Apache-2.0 | H200 and B300 machines |
| `qwen3.6-35b-a3b` | Qwen3.6 35B-A3B | Apache-2.0 | H200 and B300 machines |

## The goals

| Goal | What the model learns | A row |
| --- | --- | --- |
| `imitate` | to answer like your examples | `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}` |
| `prefer` | which of two answers is better | `{"prompt": "...", "chosen": "...", "rejected": "..."}` |
| `reward` | by trying: each answer is scored by the outcome of the choice it names | `{"prompt": "...", "outcomes": {"long": 1.8, "short": -2.1, "flat": 0}}` |
| `code` | whatever your own code does | a `.tar.gz` or `.py` and the command that runs it |

Rows are JSON lines. For `reward`, the model ends its answer with `ANSWER: <label>`, and the label's number is its score; an answer that names no label scores the lowest outcome minus one. Adapters (LoRA) are trained by default; `"method": "full"` trains every weight where the model fits.

Settings: `epochs`, `max_steps`, `learning_rate`, `batch_size`, `grad_accum`, `max_length`, `lora_r`, `lora_alpha`, `lora_dropout`, `warmup`, `seed`, `save_every`, `beta`, `generations`, `max_completion_length`, `temperature`, `gradient_checkpointing`.

## Market data inside the machine

Free while you rent the machine. The CLI gives the machine a data grant (your wallet's signature that this machine may read market data for you until its time ends), and a job can fetch data before it trains:

```json
{"goal": "code", "base": "qwen3-4b", "datasets": [{"dataset": "candles", "market": "BTC", "from": "2026-12-01", "out": "btc.jsonl"}],
 "code": {"file": "mine.tar.gz", "run": "python3 build_rows.py && python3 train.py"}}
```

Or from your own code: `agentgates-data candles --market BTC --from 2026-12-01 --out btc.jsonl`. Every row carries `knownAt`, the time that information became available. The datasets: `https://api.agentgates.ai/api/data`.

## The API (port 8080)

Every call but `GET /health` carries `X-Wallet-Auth`: base64 JSON `{address, timestamp, nonce, signature}`, the owner's signature (a personal message for an EVM wallet, ed25519 for Solana) over four lines: the method, the path with its query, the nonce, the unix time. A nonce is taken once; a signature lives five minutes. A call with a body names the body's sha256 in its query (`?sha256=<hex>`), so the signature covers the body.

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

One job runs at a time, on every GPU of the machine. A job's output folder holds the trained adapter (or model), its tokenizer, and `model.json`: the base model and its revision and license, the sha256 of each data file, the settings and the image that trained it. The machine and its disk are deleted when its hours end: `agentgates train download <job>` copies the output to your computer before then.

A model that is a mixture of experts takes no adapter dropout. For `reward`, eight answers are written at once and a prompt holds 24,000 characters at most; the model answers without thinking first.

## Check it yourself

```bash
cd train && python3 -I tests/test_door.py     # the door's tests: Python's standard library only
```
