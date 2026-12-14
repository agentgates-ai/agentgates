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
2. the settings, off the config disk: one line, `agentgates-machine-settings-v1 <base64url JSON>`, with the owner's wallet, the API and the watcher. Read as bytes, never run. The host that carries them is not trusted: they are written into every report. They are read once: the line is kept in memory that ends with the machine, and if the starter is ever started again before the machine stops, it takes the kept line and never looks at the config disk again, so the machine cannot change owner while its data disk holds the first owner's files. This system is the one built for training, where the owner's own code runs: settings that name an AI door (a machine that serves renters) are refused here, since such a machine needs a system with a launch measurement of its own;
3. the GPUs: the driver's confidential mode on and developer mode off, each GPU's own signed report checked with its maker's attestation tool (its measurements against the maker's reference values, and what the GPU itself signed: secure boot on, debug access disabled, this very request answered), and only then their ready state. A GPU that did not pass is not given to the image at all;
4. `/data`, on a second disk opened with a key of 64 random bytes made at this start and kept in memory: a restart keeps nothing;
5. the training image's container, with `/data`, the starter's socket, the GPUs that passed and the machine's network. No capability to make devices, load kernel code, mount or open raw sockets, no new namespace by any call (the machine allows no user namespace at all), and no way to gain any.

Before the starter runs, the system loads its firewall and reads it back: nothing comes in from outside but the door's port. A machine whose firewall did not load stops.

The door asks the starter for a report over its socket (`POST /v1/report {"nonces": [...]}`) and gets the report, the settings document and the chip's certificate. The 64 bytes the processor signs are

```
SHA-512("agentgates/starter/report/v1" 00 <settings document> 00 <nonce> 00 <nonce>)
```

and the door's two nonces name its own keys: the machine's key for encrypted models, and the https key it serves. So one report says: a machine that started from exactly this disk, for this owner, holds these two keys.

## What the owner's computer checks

Before it sends the machine anything (`agentgates train`, in the CLI): the chip maker's certificate chain and the report's signature; that the machine is no debug machine, that its firmware is at or above the level the chip maker gives as fixed, now and when the machine was launched, and that the platform verified that fix and completed its check for aliased memory; that the launch measurement is one the CLI lists for this system and this size of machine; the settings (its own wallet, the API it uses, the image); that the GPU check passed; and that the https key its connection really uses is the one the report names. Every later call goes over that key alone.

## What it does not cover

- The runner that builds the disk has no confidential processor and no GPU. The build starts the disk in a virtual machine and asks the door for its proof with a stand-in for the processor (a kernel command line word, `agentgates.test=1`, which changes the launch measurement, and a proof of a kind no owner's computer accepts). The processor's own signature and the GPUs' own reports are checked on real machines.
- `/data` is encrypted, not authenticated: the host cannot read it, and could damage it.
- What the host hands the kernel besides the measured files. The measurement covers the firmware file, the kernel, the start-up files and the command line. A machine's hardware description tables (ACPI) come from its host when it starts, the kernel runs the code in them, and they are in no measurement. Published research on confidential machines uses exactly that. Whether a host's firmware builds those tables itself is a question for that host, and is open here.
- A read of the system's disk that fails. A block that reads wrong stops the machine; a read the host makes fail outright only fails the program that asked. Each step of a start is written to stop there and not go on without what it could not read (the firewall, the settings, the GPU check, the image), and this has not been tried on a machine whose disk fails on purpose.
- The build of this system is not yet shown to give the same bytes twice: the GPU driver's kernel modules are compiled at the build, and the tools that pack the disk are the build machine's own. The launch measurement of a release is computed from that release's own kernel and start-up files, which are published with it and carry the build's signed statement; rebuilding them from this source and getting the same number is not proven.
- Machines that serve renters. A training machine runs its owner's code as the container's root, so the wall between that code and the processor's device is the container. A machine that serves other people's chats must not rest on that wall: it needs a system of its own measurement, which is not built.
- The host's firmware is its own public build, pinned by its hash in the measurement, and the kernel command line is the one its host passes. We name no provider, so the workflow is given both privately and publishes the measurements alone; an owner who wants to compute one again asks us for them.

## Try it

```bash
python3 -I tests/test_starter.py
```
