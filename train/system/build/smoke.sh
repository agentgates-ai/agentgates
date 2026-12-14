#!/usr/bin/env bash
# Starts the machine system as a host would, in a virtual machine on the
# workflow's own runner, and asks its door for its proof.
#
#   smoke.sh <out dir of build.sh> <static|dhcp>
#
# The disk's own kernel and start-up files are started directly, with a
# kernel command line that says agentgates.test=1: the runner has no
# confidential processor, and that word makes the starter use a stand-in for
# it (a machine started with that word has a launch measurement on no list,
# and its proof is of a kind no owner's computer accepts). The start-up files
# read nothing else of the command line. Everything else is the real path: the system's partition checked
# against the root hash in the start-up files, the network from a config
# disk (a fixed address, or DHCP), the settings off the same disk, /data on a
# second disk encrypted at this start, the training image's partition checked
# against the root hash the system holds, its container, its door on 8443
# with its own https key, and a proof that carries the settings.
set -euo pipefail

OUT="${1:?the out dir of build.sh}"
NET="${2:-static}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"   # train/
W="$(mktemp -d)"
PORT=18443
OWNER_KEY="1111111111111111111111111111111111111111111111111111111111111111"
WATCH_KEY="5555555555555555555555555555555555555555555555555555555555555555"

cleanup() {
  [ -n "${QEMU_PID:-}" ] && kill "$QEMU_PID" 2>/dev/null || true
  rm -rf "$W"
}
trap cleanup EXIT

addr() { PYTHONPATH="$ROOT" python3 -I -c "import sys; sys.path.insert(0, '$ROOT'); from door import agauth; print(agauth.evm_address_of(int('$1', 16)))"; }
OWNER="$(addr "$OWNER_KEY")"
WATCH="$(addr "$WATCH_KEY")"

# The config disk: the settings line inside a start-up text, and the network.
mkdir -p "$W/cidata"
LINE="$(python3 -I -c "import sys; sys.path.insert(0, '$ROOT/system'); from starter import settings; print(settings.encode({'owner': '$OWNER', 'api': 'https://api.agentgates.ai', 'watch': '$WATCH'}))")"
printf '#!/bin/sh\n# agentgates-machine-settings-v1 %s\nexit 0\n' "$LINE" > "$W/cidata/user-data"
printf 'instance-id: smoke\nlocal-hostname: smoke\n' > "$W/cidata/meta-data"
if [ "$NET" = static ]; then
  cat > "$W/cidata/network-config" <<'NET'
version: 2
ethernets:
  eth0:
    addresses:
      - "10.0.2.15/24"
    routes:
      - to: default
        via: 10.0.2.2
    nameservers:
      addresses:
        - 10.0.2.3
NET
else
  printf 'version: 2\nethernets:\n  eth0:\n    dhcp4: true\n' > "$W/cidata/network-config"
fi
genisoimage -quiet -output "$W/cidata.iso" -volid cidata -joliet -rock "$W/cidata"
truncate -s 12G "$W/data.img"

ACCEL="tcg"; CPU="max"
if [ -w /dev/kvm ]; then ACCEL="kvm"; CPU="host"; fi
echo "== starting the system ($NET network, $ACCEL)"
qemu-system-x86_64 \
  -machine q35,accel="$ACCEL" -cpu "$CPU" -smp 4 -m 6G -display none -no-reboot \
  -kernel "$OUT/vmlinuz" -initrd "$OUT/initrd.img" -append "console=ttyS0 agentgates.test=1" \
  -drive file="$OUT/disk.img",if=virtio,format=raw,snapshot=on \
  -drive file="$W/data.img",if=virtio,format=raw \
  -device virtio-scsi-pci,id=scsi0 -drive file="$W/cidata.iso",if=none,id=cd0,media=cdrom,readonly=on -device scsi-cd,drive=cd0,bus=scsi0.0 \
  -netdev user,id=n0,hostfwd=tcp:127.0.0.1:${PORT}-:8443 -device virtio-net-pci,netdev=n0 \
  -object rng-random,filename=/dev/urandom,id=rng0 -device virtio-rng-pci,rng=rng0 \
  -serial "file:$W/serial.log" &
QEMU_PID=$!

fail() {
  echo "== FAILED: $1"
  echo "== the machine's console:"
  tail -n 200 "$W/serial.log" || true
  exit 1
}

for i in $(seq 1 120); do
  if curl -sk -m 5 "https://127.0.0.1:${PORT}/health" -o "$W/health.json"; then break; fi
  kill -0 "$QEMU_PID" 2>/dev/null || fail "the machine ended before its door answered"
  sleep 5
done
[ -s "$W/health.json" ] || fail "the door did not answer in 10 minutes"
echo "== the door answers: $(cat "$W/health.json")"

PYTHONPATH="$ROOT" python3 -I "$HERE/smoke_check.py" "$ROOT" "127.0.0.1" "$PORT" "$OWNER_KEY" "$WATCH_KEY" "$OUT/manifest.json" || fail "the door's proof did not check out"
grep -q "the system partition checks out" "$W/serial.log" || fail "the start-up files did not say the system partition checked out"
grep -q "firewall: loaded, everything from outside is dropped but the door's port" "$W/serial.log" || fail "the firewall did not load"
grep -q "/data: .* encrypted with a key made at this start" "$W/serial.log" || fail "/data was not put on the encrypted disk"
grep -q "network: .*$( [ "$NET" = static ] && echo 'by the config disk' || echo 'by DHCP')" "$W/serial.log" || fail "the network did not come up the $NET way"
echo "== the machine's console (its last lines):"
tail -n 40 "$W/serial.log"
echo "== passed ($NET)"
