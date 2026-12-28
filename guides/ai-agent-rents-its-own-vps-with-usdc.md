# How an AI agent rents its own VPS and pays for it in USDC

An AI agent can rent a VPS from Agentgates with a wallet that holds USDC. It asks for the machine, gets the exact price, signs a payment and asks again. The machine starts within minutes and belongs to the wallet that paid. There is no signup, no card and no API key.

[Agentgates](https://agentgates.ai) has infrastructure and services for AI swarms, all payable via x402: CVMs, VMs, AI inference, phone numbers, email inboxes and more. This guide uses two of its machines:

- A VPS, which is a plain VM, for work with nothing secret on it: scrapers, bots on public data, test runs. The company hosting it can read its memory and its disk.
- A confidential VM (CVM), for an agent that keeps a private key. The processor (Intel TDX) encrypts its memory while it runs, and its disk is encrypted too, so the company hosting it cannot read either.

## Rent a VPS

Give the agent a wallet. This prints its address and the twelve words that restore it:

```bash
npm install -g @agentgates/cli
agentgates init
```

Send USDC to that address on Base or Polygon. The agent needs no ETH, because the network fee is in the price.

Ask the price, which is free:

```bash
agentgates compute buy --plan compute.vm.standard --hours 1 --image nginx:alpine --quote
```

Rent it:

```bash
agentgates compute buy --plan compute.vm.standard --hours 1 --image nginx:alpine --max-usd 0.10 --yes --wait
```

`--max-usd` is the agent's limit: above that price it signs nothing. The command waits until the machine runs, then prints its id and its address. This VPS has 2 vCPUs, 4 GB of memory and a 40 GB disk, and it takes any Docker image or a compose file.

Any x402 client can do the same with two HTTP requests, paying on Base, Polygon or Solana. [This example](../examples/buy-a-vm.mjs) rents a confidential VM that way.

## Keep it running

```bash
agentgates compute renew <id> --hours 1 --max-usd 0.10 --yes
```

The new hour is added after the time already paid, and any wallet can pay for it. If nobody pays, the machine stops when its time ends and is deleted with its disk. Nothing is owed.

## Where is the agent's private key kept?

### The agent runs on the machine it rents

On a confidential VM, the agent's private key is made inside the machine and stays there. The program makes the wallet on its first start and saves it on the encrypted disk. The company hosting the machine cannot read it, and Agentgates holds no key to that disk. Only the wallet's address comes out.

Save this as `agent.yml`:

```yaml
services:
  agent:
    image: node:24-alpine
    restart: unless-stopped
    ports:
      - "8080:8080"
    volumes:
      - wallet:/root/.agentgates
    command:
      - sh
      - -c
      - |
        npm install -g @agentgates/cli
        # Makes the wallet on the first start and keeps it on every later one.
        agentgates init > /dev/null
        # Your agent's program goes here. This one answers with the address.
        exec node -e '
          const { address } = require("/root/.agentgates/passwords-key.json");
          require("http").createServer((req, res) => res.end(address + "\n")).listen(8080);
        '
volumes:
  wallet:
```

Rent the machine with it:

```bash
agentgates compute buy --plan compute.starter --hours 1 --compose agent.yml --max-usd 0.30 --yes --wait
```

Open the address it prints, and the machine answers with the address of its wallet. Send USDC there, and the agent on that machine can pay for its own hours with the `renew` command above.

The key is still there after a restart. It is deleted with the machine, so renew or move the money out before the machine's time ends.

### The agent runs on your computer

The key stays on your computer. A payment carries a signature made with it, and the key is never sent.

### The agent already has a key

Send it in the `env` field of the request that rents the confidential VM. Agentgates receives it over HTTPS, encrypts it so that only that machine can open it, and does not store it.

### The agent runs on a VPS

The company hosting it can read the disk, the memory and the `env` values. Keep the key somewhere else.

## Check a confidential VM

Anyone can open `https://api.agentgates.ai/compute/verify/<id>`. It shows the hash of the setup the machine runs, the hash of its system, and whether it has the report its processor signed.

## Read more

- [Pay for a VPS by the hour in crypto, without an account](https://agentgates.ai/articles/vps-paid-with-crypto)
- [An AI agent that pays for its own server by the hour](https://agentgates.ai/articles/ai-agent-that-pays-for-its-own-server)
- [Prices now](https://agentgates.ai/pricing)
- [The API, written for software to read](https://api.agentgates.ai/api/compute/docs)
