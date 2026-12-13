# A stand-in for the training image, for the workflow's own runs: the door
# and what it needs to start, with no trainer and no model library, so the
# machine system can be built and started on every change in a few minutes.
# Never published, and never on a disk that is.
FROM python:3.12-slim
ARG CRYPTOGRAPHY
ENV PYTHONUNBUFFERED=1 AGENTGATES_TRAIN_DATA=/data AGENTGATES_TRAIN_VERSION=standin \
    PATH=/usr/local/nvidia/bin:${PATH} LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib
RUN pip install --no-cache-dir "cryptography==${CRYPTOGRAPHY}"
COPY door /opt/train/door
COPY trainer /opt/train/trainer
COPY server /opt/train/server
COPY models.json /opt/train/models.json
WORKDIR /opt/train
EXPOSE 8443
CMD ["python3", "-m", "door"]
