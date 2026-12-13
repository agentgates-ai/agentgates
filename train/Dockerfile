# The Agentgates training machine: a sealed GPU machine's image, with the
# door (an HTTP API on 8080 that answers only the machine's owner), the
# trainer and its presets, the serving process that answers the owner's
# chats with a trained model, and the list of base models it fetches and
# checks.
#
# Built and checked by .github/workflows/train-image.yml, never by hand: the
# door's tests, then a short training run of every preset on a tiny model of
# each listed architecture, on CPU, inside this image.

ARG BASE=pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime@sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5
FROM ${BASE}

ARG VERSION=dev
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/data/hf \
    AGENTGATES_TRAIN_DATA=/data \
    AGENTGATES_TRAIN_VERSION=${VERSION}

COPY requirements.lock /opt/train/requirements.lock
# The base ships `spin`, a tool for building packages that this image never
# runs, which wants an older click than the hub's client: it goes.
RUN pip uninstall -y spin && pip install --no-deps --require-hashes -r /opt/train/requirements.lock && pip check

COPY door /opt/train/door
COPY trainer /opt/train/trainer
COPY server /opt/train/server
COPY models.json /opt/train/models.json
COPY tools/agentgates-data /usr/local/bin/agentgates-data
RUN chmod 0755 /usr/local/bin/agentgates-data && python3 -m compileall -q /opt/train

LABEL org.opencontainers.image.source="https://github.com/agentgates-ai/agentgates" \
      org.opencontainers.image.title="Agentgates training machine" \
      org.opencontainers.image.description="Train an open-weight model on a sealed GPU machine: base models ready, a trainer with presets, and an API that answers only the machine's owner." \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${VERSION}"

WORKDIR /opt/train
EXPOSE 8080
CMD ["python3", "-m", "door"]
