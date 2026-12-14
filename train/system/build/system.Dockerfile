# The machine system's files: what a confidential GPU machine runs under the
# training image where it starts from a disk of our own (train/system).
#
# Built only by .github/workflows/train-system.yml (build/build.sh), which
# turns the last stage into the system's partition and writes its root hash
# into the start-up files. Nothing here is a container that runs anywhere: it
# is the way the system's files are put together from pinned packages.
#
# What is in the system, and nothing else:
#   - Ubuntu 24.04's kernel and its modules, at the archive's state of one
#     day (APT_SNAPSHOT), and the few tools the system calls;
#   - NVIDIA's GPU driver at the version of its release for confidential
#     computing (NVIDIA_DRIVER): its programs and libraries, and its open
#     kernel modules, built for that kernel in a stage of their own so that
#     no compiler is left in the system; and NVIDIA's attestation tool;
#   - the starter (train/system/starter) and the system's first program.
# No login, no remote shell.

# ── what both stages share: the kernel, the tools, NVIDIA's packages ────────
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS base

ARG APT_SNAPSHOT=20261210T000000Z
# NVIDIA's package signing key, as its repository publishes it (3bf863cc.pub).
ARG NVIDIA_KEY_SHA256=7eb71103e32e813ea3e1c06bdb01b143f36feb8d83ecac2b0c11c9273f9e6822
# The driver and the attestation tool, each at one version, for every stage
# below (a stage keeps its parent's environment, not its build arguments).
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C TZ=UTC \
    NVIDIA_DRIVER=595.58.03 \
    NVIDIA_DRIVER_DEB=595.58.03-1ubuntu1 \
    NVATTEST_DEB=2.1.0.1795211591-1

# Ubuntu's archive as it stood on one day: the same packages at every build.
# The base image holds no certificate authorities yet, and the archive of
# one day is served over https alone, so the first read does not check the
# connection: every package is still checked against the archive's own
# signature, as always. Every read after it checks both.
RUN printf 'APT::Snapshot "%s";\nAPT::Install-Recommends "false";\nAPT::Install-Suggests "false";\nAcquire::Retries "4";\n' "$APT_SNAPSHOT" > /etc/apt/apt.conf.d/50agentgates \
 && apt-get -o Acquire::https::Verify-Peer=false -o Acquire::https::Verify-Host=false update \
 && apt-get -o Acquire::https::Verify-Peer=false -o Acquire::https::Verify-Host=false install -y ca-certificates \
 && apt-get update \
 && apt-get install -y curl

# The kernel and its modules (no firmware for hardware a virtual machine
# does not have), and its version written down for the stages below.
RUN apt-get install -y linux-image-virtual kmod \
 && ls /lib/modules | sort -V | tail -1 > /etc/agentgates-kernel \
 && apt-get install -y "linux-modules-extra-$(cat /etc/agentgates-kernel)" \
 && test -f "/boot/vmlinuz-$(cat /etc/agentgates-kernel)"

# What the system itself calls while it runs.
RUN apt-get install -y busybox-static cryptsetup-bin python3 runc iproute2 nftables e2fsprogs util-linux pciutils \
 && ln -sf /usr/bin/busybox /usr/sbin/udhcpc \
 && ln -sf /usr/bin/busybox /usr/sbin/poweroff \
 && test -x /usr/sbin/nft

# NVIDIA's repository: its key checked against its hash, the driver held at
# one version.
RUN mkdir -p /etc/apt/keyrings \
 && curl -fsSL -o /etc/apt/keyrings/nvidia.asc https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/3bf863cc.pub \
 && echo "$NVIDIA_KEY_SHA256  /etc/apt/keyrings/nvidia.asc" | sha256sum -c - \
 && echo "deb [signed-by=/etc/apt/keyrings/nvidia.asc] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ /" > /etc/apt/sources.list.d/nvidia.list \
 && apt-get update \
 && apt-get install -y "nvidia-driver-pinning-${NVIDIA_DRIVER}"

# ── the driver's kernel modules, built for this kernel and no other ─────────
FROM base AS modules
RUN KVER="$(cat /etc/agentgates-kernel)" \
 && apt-get install -y "linux-headers-${KVER}" build-essential dkms \
 && apt-get install -y "nvidia-kernel-source-open=${NVIDIA_DRIVER_DEB}" "nvidia-kernel-common=${NVIDIA_DRIVER_DEB}" "nvidia-firmware=${NVIDIA_DRIVER_DEB}" "nvidia-modprobe=${NVIDIA_DRIVER_DEB}" "nvidia-dkms-open=${NVIDIA_DRIVER_DEB}" \
 && (dkms status | grep -q "nvidia/${NVIDIA_DRIVER}, ${KVER}.*installed" || { dkms build -m nvidia -v "${NVIDIA_DRIVER}" -k "${KVER}" && dkms install --force -m nvidia -v "${NVIDIA_DRIVER}" -k "${KVER}"; }) \
 && mkdir -p /out \
 && find "/lib/modules/${KVER}/updates" -name 'nvidia*.ko*' -exec cp {} /out/ \; \
 && ls -la /out \
 && ls /out | grep -q '^nvidia\.ko' && ls /out | grep -q '^nvidia-uvm\.ko'

# ── the system ───────────────────────────────────────────────────────────────
FROM base AS system
ARG SYSTEM_VERSION=dev

RUN apt-get install -y \
      "nvidia-kernel-common=${NVIDIA_DRIVER_DEB}" "nvidia-firmware=${NVIDIA_DRIVER_DEB}" "nvidia-modprobe=${NVIDIA_DRIVER_DEB}" \
      "nvidia-persistenced=${NVIDIA_DRIVER_DEB}" "libnvidia-cfg1=${NVIDIA_DRIVER_DEB}" "libnvidia-gpucomp=${NVIDIA_DRIVER_DEB}" \
      "libnvidia-compute=${NVIDIA_DRIVER_DEB}" "libnvat=${NVATTEST_DEB}" "nvattest=${NVATTEST_DEB}" \
 && apt-get purge -y curl \
 && rm -rf /var/lib/apt/lists/* /var/cache/apt/* /var/log/* /tmp/*

COPY --from=modules /out/ /tmp/nvidia-modules/
RUN KVER="$(cat /etc/agentgates-kernel)" \
 && mkdir -p "/lib/modules/${KVER}/updates/dkms" \
 && cp /tmp/nvidia-modules/* "/lib/modules/${KVER}/updates/dkms/" \
 && rm -rf /tmp/nvidia-modules \
 && depmod "${KVER}" \
 && modinfo -k "${KVER}" nvidia | grep -q "^version: *${NVIDIA_DRIVER}$" \
 && modinfo -k "${KVER}" nvidia-uvm >/dev/null

# The driver's programs and libraries as the training image's container is
# given them: two folders, mounted read-only into it (the image's PATH and
# library path name them).
RUN mkdir -p /usr/local/nvidia/bin /usr/local/nvidia/lib64 \
 && cp -a /usr/bin/nvidia-smi /usr/local/nvidia/bin/ \
 && for f in $(dpkg -L libnvidia-compute libnvidia-cfg1 libnvidia-gpucomp | grep -E '\.so(\.|$)'); do cp -a "$f" /usr/local/nvidia/lib64/; done \
 && test -e /usr/local/nvidia/lib64/libnvidia-ml.so.1 && test -e /usr/local/nvidia/lib64/libcuda.so.1

# The driver's own cryptography (the kernel's) is loaded before it, as its
# guide for confidential machines asks.
RUN printf 'install nvidia /sbin/modprobe -q ecdsa_generic; /sbin/modprobe -q ecdh_generic; /sbin/modprobe -q ecdh; /sbin/modprobe --ignore-install nvidia $CMDLINE_OPTS\n' > /etc/modprobe.d/nvidia-lkca.conf

# The system's own: its first program, the starter, the DHCP client's lease
# program, the firewall's rules, the modules it loads. No account has a
# password, and no remote shell is installed. The starter's files are
# checked for errors here and kept as source alone: a compiled file carries
# the date of its source, which differs from one copy of this repository to
# the next, and every byte of this system is under the hash the launch
# measurement covers.
COPY init/agentgates-init /sbin/agentgates-init
COPY starter /usr/local/lib/agentgates/starter
COPY init/firewall.nft /etc/agentgates/firewall.nft
COPY init/system-modules /etc/agentgates/system-modules
RUN chmod 0755 /sbin/agentgates-init \
 && mkdir -p /data /image /run/agentgates \
 && printf '#!/bin/sh\nexec /usr/bin/python3 -I -c '"'"'import sys; sys.path.insert(0, "/usr/local/lib/agentgates"); from starter.dhcp_lease import main; sys.exit(main(sys.argv))'"'"' "$@"\n' > /usr/local/lib/agentgates/dhcp-lease \
 && chmod 0755 /usr/local/lib/agentgates/dhcp-lease \
 && python3 -I -m py_compile /usr/local/lib/agentgates/starter/*.py \
 && find /usr/local/lib/agentgates -name __pycache__ -prune -exec rm -rf {} + \
 && printf '%s\n' "$SYSTEM_VERSION" > /etc/agentgates/system-version \
 && passwd -l root >/dev/null \
 && ! command -v sshd \
 && ! command -v gcc
