# The Agentgates training machine: a GPU machine's image, with the door (an
# HTTP API on 8080 that answers only the machine's owner), the trainer and
# its presets, the processes that serve a model to its owner and renters (the
# inference engine, vLLM, many chats at once; transformers, one at a time),
# and the list of base models it fetches and checks.
#
# Built and checked by .github/workflows/train-image.yml, never by hand: the
# door's tests, then a short training run of every preset on a tiny model of
# each listed architecture, on CPU, inside this image.

ARG BASE=pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime@sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5
FROM ${BASE}

ARG VERSION=dev
# USE_HUB_KERNELS=0: transformers 5 swaps some of a model's layers for kernels
# it downloads from Hugging Face whenever the model loads on a GPU. Training
# and serving run offline, so that download fails and no model loads on any
# GPU (the first GPU machine, 2026-12-16; a CPU never asks for them, so the
# build's tests could not see it). PyTorch's own layers are used instead.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/data/hf \
    USE_HUB_KERNELS=0 \
    AGENTGATES_TRAIN_DATA=/data \
    AGENTGATES_TRAIN_VERSION=${VERSION}
# Where a container system hands the GPU's driver to its one container as two
# folders of the host's (a machine with no gateway in front of it), instead of
# through a container runtime of NVIDIA's: its programs and its libraries are
# found there. Folders that do not exist change nothing.
ENV PATH=/usr/local/nvidia/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib

COPY requirements.lock /opt/train/requirements.lock
# The base ships `spin`, a tool for building packages that this image never
# runs, which wants an older click than the hub's client: it goes.
RUN pip uninstall -y spin && pip install --no-deps --require-hashes -r /opt/train/requirements.lock && pip check

# The inference engine (server/engine.py): vLLM in a Python of its own, with
# the PyTorch it was built for (2.14.0), beside the trainer's (2.15.0, on which
# training was proven on a GPU), made without pip (this base's Python has no
# venv bootstrap) and filled by this base's own pip: exact files by sha256
# and address (engine.lock, written by the workflow's lock job inside this
# base). Triton
# builds some of its GPU kernels on the machine, and wants a C compiler; the
# image holds no CUDA compiler, so vLLM serves with its own compiled kernels.
# libibverbs, its cards' drivers and librdmacm: NCCL loads them when it
# starts, and without them machines of a cluster talk over TCP, many times
# slower, with no word of it.
COPY engine.lock /opt/train/engine.lock
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ libc6-dev libibverbs1 ibverbs-providers librdmacm1 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv --without-pip /opt/engine \
 && python3 -m pip --python /opt/engine/bin/python3 install --no-deps --require-hashes -r /opt/train/engine.lock \
 && python3 -m pip --python /opt/engine/bin/python3 check

COPY door /opt/train/door
COPY trainer /opt/train/trainer
COPY server /opt/train/server
COPY models.json /opt/train/models.json
COPY architectures.json /opt/train/architectures.json
COPY tools/agentgates-data /usr/local/bin/agentgates-data
# The engine's own 4-bit loader for a mixture of experts
# (server/fourbit_engine.py), a vLLM general plugin: the image's code on the
# engine's path, and its entry point, so every process the engine starts
# registers it in the bitsandbytes plugin's place.
RUN chmod 0755 /usr/local/bin/agentgates-data && python3 -m compileall -q /opt/train \
 && site="$(/opt/engine/bin/python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
 && echo /opt/train > "$site/agentgates_train.pth" \
 && mkdir -p "$site/agentgates_four_bits-1.dist-info" \
 && printf 'Metadata-Version: 2.1\nName: agentgates-four-bits\nVersion: 1\n' > "$site/agentgates_four_bits-1.dist-info/METADATA" \
 && printf '[vllm.general_plugins]\nagentgates_four_bits = server.fourbit_engine:register\n' > "$site/agentgates_four_bits-1.dist-info/entry_points.txt" \
 && : > "$site/agentgates_four_bits-1.dist-info/RECORD"

LABEL org.opencontainers.image.source="https://github.com/agentgates-ai/agentgates" \
      org.opencontainers.image.title="Agentgates training machine" \
      org.opencontainers.image.description="Train an open-weight model on a GPU machine, confidential or plain: base models ready, a trainer with presets, and an API that answers only the machine's owner." \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${VERSION}"

# The settings whoever starts this image on a machine with no gateway may
# pass it, and no other: who owns the machine, which API it reads, the AI
# door it serves renters for, and who else may read its proof. The machine's
# proof names each one as it was passed, so the owner's computer checks them.
# Its command cannot be changed, and its output is sent nowhere.
LABEL tee.launch_policy.allow_env_override="AGENTGATES_OWNER,AGENTGATES_API,AGENTGATES_RENT_DOOR,AGENTGATES_WATCH" \
      tee.launch_policy.allow_cmd_override="false" \
      tee.launch_policy.log_redirect="never"

WORKDIR /opt/train
# 8080: the door behind a provider's gateway. 8443: the door's own https.
EXPOSE 8080 8443
CMD ["python3", "-m", "door"]
