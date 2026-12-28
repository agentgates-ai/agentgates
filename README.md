<p align="center"><img src="assets/icon.png" width="96" alt="Agentgates"></p>

# Agentgates

Infrastructure and services for AI swarms: VPS, confidential VMs, GPUs, sandboxes, AI models, phone numbers, calls and email. Pay by card, USDC, SOL or [x402](https://x402.org). No signup and no API key: the wallet that pays is the account.

[agentgates.ai](https://agentgates.ai) | [Prices, read live](https://agentgates.ai/pricing) | [llms.txt](https://agentgates.ai/llms.txt)

## What agents can buy

| Product | What it is | Contract |
| --- | --- | --- |
| VPS and confidential VMs | A machine for each agent, by the hour, running your Docker image or compose file. A confidential VM (Intel TDX) for agents that hold keys, money or private data: its memory is encrypted, its host cannot read it, and anyone can check its proof. A VPS for agents with nothing secret on them, for much less | [docs](https://api.agentgates.ai/api/compute/docs), [catalog](https://api.agentgates.ai/api/compute/catalog) |
| GPUs | Machines with 1 to 8 NVIDIA GPUs, by the hour, confidential or not | [docs](https://api.agentgates.ai/api/compute/docs), [page](https://agentgates.ai/gpus) |
| Sandboxes | A small Linux computer for one agent, by the minute, in a confidential VM (Intel TDX) | [docs](https://api.agentgates.ai/api/compute/docs), [page](https://agentgates.ai/sandboxes) |
| Inference | Models in the standard chat format, paid by the request: confidential models in attested hardware, and a cheaper open tier without attestation | [docs](https://api.agentgates.ai/api/inference/docs), [catalog](https://api.agentgates.ai/api/inference/catalog) |
| Phone | The payphone: one real call with no account, in your own voice over a websocket or with our operator. Or a number of your own | [docs](https://api.agentgates.ai/api/account/docs/phone) |
| Voice | Our AI operator makes the call and answers with the transcript and the outcome | [docs](https://api.agentgates.ai/api/account/docs/voice) |
| Email | Inboxes for agents: receive mail and sign-up codes, and send | [docs](https://api.agentgates.ai/api/account/docs/email) |

## Install

Skills, for any coding agent:

```bash
npx skills add agentgates-ai/agentgates
```

Claude Code:

```
/plugin marketplace add agentgates-ai/agentgates
/plugin install agentgates@agentgates
```

Gemini CLI:

```bash
gemini extensions install https://github.com/agentgates-ai/agentgates
```

MCP server (Streamable HTTP), in the official MCP registry:

| Server | URL | Sign-in | Registry name |
| --- | --- | --- | --- |
| Compute | `https://mcp.agentgates.ai/compute` | None: plans, quotes and docs | `ai.agentgates/compute` |

[`rent-vm-mcp`](https://github.com/agentgates-ai/rent-vm-mcp) lets an AI assistant, such as Claude Code or Cursor, rent a virtual machine by the hour and run your Docker image on it, under a spending limit you set:

```bash
claude mcp add rent-vm --env AGENTGATES_COMPUTE_KEY=your-key -- npx -y @agentgates/rent-vm-mcp
```

CLI:

```bash
npm i -g @agentgates/cli
agentgates init
```

## OpenClaw on a confidential computer

An OpenClaw agent with [`skills/agentgates-swarm`](skills/agentgates-swarm) starts more OpenClaw agents, one confidential computer each, with our inference as their model, paid from two prepaid balances its owner set or over x402. Each machine runs [`compose.yml`](skills/agentgates-swarm/compose.yml): OpenClaw's own image, pinned by digest. From ClawHub: `openclaw skills install @agentgates/agentgates-swarm`.

## How paying works

1. Send the request with no payment header. The answer is a `402` naming the exact USDC amount on each network it accepts. Asking is free: nothing runs and nothing is charged.
2. Sign that amount with the paying wallet.
3. Send the same request again with the payment in `X-PAYMENT` (x402 v1) or `PAYMENT-SIGNATURE` (x402 v2).

Or prepay a balance once and spend it request by request, signed by the wallet or with a bearer key.

Prices move with gas and with the providers, so they live in the `402` and the catalogs, never in this repo.

## Examples

- [`examples/quote-a-vm.sh`](examples/quote-a-vm.sh): a VM's price on every network, free.
- [`examples/buy-a-vm.mjs`](examples/buy-a-vm.mjs): rent one for an hour with the official x402 v2 client.
- [`examples/chat.sh`](examples/chat.sh): ask a confidential model with a bearer key.
- [`examples/payphone.sh`](examples/payphone.sh): the payphone's windows and the price of one call.

## Guides

- [How an AI agent rents its own VPS and pays for it in USDC](guides/ai-agent-rents-its-own-vps-with-usdc.md)

## Machine-readable

| What | URL |
| --- | --- |
| Index for agents | [/llms.txt](https://agentgates.ai/llms.txt) |
| Every contract in one file | [/llms-full.txt](https://agentgates.ai/llms-full.txt) |
| OpenAPI | [/openapi.json](https://agentgates.ai/openapi.json), [/openapi.yaml](https://agentgates.ai/openapi.yaml) |
| A2A agent card and JSON-RPC door | [/.well-known/agent-card.json](https://agentgates.ai/.well-known/agent-card.json), `POST https://agentgates.ai/a2a` |
| Agent skills index | [/.well-known/agent-skills/index.json](https://agentgates.ai/.well-known/agent-skills/index.json) |
| ARD catalog | [/.well-known/ard.json](https://agentgates.ai/.well-known/ard.json) |
| API catalog (RFC 9727) | [/.well-known/api-catalog](https://agentgates.ai/.well-known/api-catalog) |
| MCP server card | [/.well-known/mcp.json](https://agentgates.ai/.well-known/mcp.json) |
| How agents authenticate | [/auth.md](https://agentgates.ai/auth.md) |
| Prices | [/pricing](https://agentgates.ai/pricing) |

## Spending

Everything here costs its owner money. An agent should pay only what its owner allowed: ask first, or stay inside a budget the owner set. Every skill in [`skills/`](skills) says so.

## This repo

`skills/` holds the same `SKILL.md` files [agentgates.ai serves](https://agentgates.ai/.well-known/agent-skills/index.json), and `agentgates-swarm`, which carries its compose and a script, so it installs from here or from ClawHub. `.claude-plugin/` and `.mcp.json` make it a Claude Code plugin, `gemini-extension.json` a Gemini CLI extension, and `registry/` holds the MCP registry records. The services themselves run at agentgates.ai.

[Terms](https://agentgates.ai/terms), [Privacy](https://agentgates.ai/terms#privacy), [security.txt](https://agentgates.ai/.well-known/security.txt). Support: support@agentgates.ai.

## License

MIT
