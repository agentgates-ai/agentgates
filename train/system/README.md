# The machine system

Most confidential GPU machines we sell run the [training image](../README.md) under a system their provider supplies. Some providers instead start a machine from a disk of the customer's own: the host runs the disk's kernel and start-up files directly, and the processor (AMD SEV-SNP) hashes the host's firmware, that kernel, those start-up files and the kernel command line into one number, the launch measurement, which it signs into every report the machine can ask for. Such a machine can prove every program it runs, if the disk is built for it. This folder builds that disk.

Built, started and measured by [`train-system.yml`](../../.github/workflows/train-system.yml), never by hand. A release `train-system-v<version>` holds the disk, what was built (`manifest.json`) and the launch measurement of each size of machine (`measurements.json`).

## What one measurement covers

| | Held by | Checked by |
| --- | --- | --- |
| the firmware, the kernel, the start-up files, the kernel command line | the launch measurement, signed by the processor | the owner's computer, against the list it holds |
| the system's files (this folder, a kernel's modules, the GPU driver) | a root hash in the start-up files | the kernel, block by block as they are read (dm-verity) |
| the training image's files | a root hash in the system's files | the same |
| whose machine it is, which API and AI door it obeys, what its GPU check found | the 64 bytes of each report | the owner's computer |

The disk itself is not measured, so nothing is ever run from it unchecked: the start-up files open the system's partition through dm-verity with the root hash written into them at the build, and the system opens the image's partition the same way. A block that does not check out stops the machine. Nothing is fetched when a machine starts.

## The starter

One program stands between the training image and the processor: [`starter/`](starter). It is the only program that can ask the processor for a report, and every report it gives carries the settings it started with. One launch measurement is the same number on every machine of a size, so it cannot say whose machine it is; the settings do. A job's own code runs inside the image's container, which is given no way to the processor (no device rule names it, and the container may make no device node), so no one can have a report written that names another owner.

At a start, in order:

1. the network, from the machine's config disk or DHCP;
2. the settings, off the config disk: one line, `agentgates-machine-settings-v1 <base64url JSON>`, with the owner's wallet, the API, the AI door (a machine that serves renters) and the watcher. Read as bytes, never run. The host that carries them is not trusted: they are written into every report;
3. the GPUs: the driver's confidential mode on and developer mode off, each GPU's own signed report checked with its maker's attestation tool, and only then their ready state. A GPU that did not pass is not given to the image at all;
4. `/data`, on a second disk opened with a key of 64 random bytes made at this start and kept in memory: a restart keeps nothing;
5. the training image's container, with `/data`, the starter's socket, the GPUs that passed and the machine's network. No capability to make devices, load kernel code or mount, and no way to gain any.

The door asks the starter for a report over its socket (`POST /v1/report {"nonces": [...]}`) and gets the report, the settings document and the chip's certificate. The 64 bytes the processor signs are

```
SHA-512("agentgates/starter/report/v1" 00 <settings document> 00 <nonce> 00 <nonce>)
```

and the door's two nonces name its own keys: the machine's key for encrypted models, and the https key it serves. So one report says: a machine that started from exactly this disk, for this owner, holds these two keys.

## What the owner's computer checks

Before it sends the machine anything (`agentgates train`, in the CLI): the chip maker's certificate chain and the report's signature; that the machine is no debug machine, and that its firmware is at or above the level the chip maker gives as fixed; that the launch measurement is one the CLI lists for this system and this size of machine; the settings (its own wallet, the API it uses, the image); that the GPU check passed; and that the https key its connection really uses is the one the report names. Every later call goes over that key alone.

## What it does not cover

- The runner that builds the disk has no confidential processor and no GPU. The build starts the disk in a virtual machine and asks the door for its proof with a stand-in for the processor (a kernel command line word, `agentgates.test=1`, which changes the launch measurement, and a proof of a kind no owner's computer accepts). The processor's own signature and the GPUs' own reports are checked on real machines.
- `/data` is encrypted, not authenticated: the host cannot read it, and could damage it.
- The host's firmware is its own public build, pinned by its hash in the measurement, and the kernel command line is the one its host passes. We name no provider, so the workflow is given both privately and publishes the measurements alone; an owner who wants to compute one again asks us for them.

## Try it

```bash
python3 -I tests/test_starter.py
```
