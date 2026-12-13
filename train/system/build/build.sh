#!/usr/bin/env bash
# Builds the machine system: one disk image a confidential machine starts
# from, and the files its launch measurement is computed over.
#
# Run only by .github/workflows/train-system.yml, as root, on the workflow's
# own runner. Never by hand: what a machine runs is what the workflow built
# from a commit of this repository, and the measurements it published.
#
#   build.sh <training image by digest> <its version> <system version> <out dir>
#
# The disk, in the layout a host that starts the disk's own kernel reads:
#
#   1 bios                 4 MiB, empty
#   2 esp                  128 MiB, empty
#   3 boot                 ext4 with a fixed id: the kernel and the start-up
#                          files (vmlinuz, initrd.img)
#   4 agentgates-system    the system's files (squashfs) and their hash tree
#                          (dm-verity); its root hash is in the start-up files
#   5 agentgates-image     the training image's files (squashfs) and their
#                          hash tree; its root hash is in the system's files
#
# So the one number a machine's processor signs (the launch measurement over
# its firmware, kernel, start-up files and kernel command line) pins every
# file the machine runs: the start-up files hold the system's root hash, and
# the system holds the image's.
set -euo pipefail

IMAGE="${1:?the training image, by digest}"
IMAGE_VERSION="${2:?the training image's version}"
SYSTEM_VERSION="${3:?the system's version}"
OUT="${4:?an output folder}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
WORK="${WORK:-$OUT/work}"
# One time for every file's date, so the same commit builds the same bytes.
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1765584000}"
export TZ=UTC LC_ALL=C

# STANDIN=1: the image is one the workflow just built on its runner (the
# door alone, to try the system on every change without the whole training
# image). A disk built so is never published.
case "$IMAGE" in
  ghcr.io/agentgates-ai/train@sha256:????????????????????????????????????????????????????????????????) ;;
  *) [ "${STANDIN:-}" = 1 ] || { echo "the training image is named by its digest: ghcr.io/agentgates-ai/train@sha256:<64 hex>" >&2; exit 1; } ;;
esac

# Fixed ids: the boot filesystem's (the kernel command line a host passes
# names it, and the command line is measured), the partitions' and the hash
# trees'.
BOOT_FS_UUID="5a4d1f0e-7c3b-4e2a-9d68-0b1c2d3e4f50"
DISK_GUID="6f1e2d3c-4b5a-4978-8a6b-5c4d3e2f1a01"
PART_GUID_PREFIX="6f1e2d3c-4b5a-4978-8a6b-5c4d3e2f1a1"
SYSTEM_VERITY_UUID="7a8b9c0d-1e2f-4a3b-8c4d-5e6f7a8b9c01"
IMAGE_VERITY_UUID="7a8b9c0d-1e2f-4a3b-8c4d-5e6f7a8b9c02"
SALT_SYSTEM="$(printf 'agentgates/system/verity/%s' "$SYSTEM_VERSION" | sha256sum | cut -d' ' -f1)"
SALT_IMAGE="$(printf 'agentgates/image/verity/%s' "$IMAGE" | sha256sum | cut -d' ' -f1)"

say() { echo "== $*"; }
mib() { echo $(( ($1 + 1048575) / 1048576 )); }

rm -rf "$WORK"; mkdir -p "$WORK" "$OUT"

# ── 1. The system's files, from its Dockerfile ───────────────────────────────
say "the system's files"
docker build --quiet --build-arg SYSTEM_VERSION="$SYSTEM_VERSION" --build-arg SOURCE_DATE_EPOCH="$SOURCE_DATE_EPOCH" -f "$HERE/system.Dockerfile" -t agentgates-system:build "$ROOT"
cid=$(docker create agentgates-system:build /bin/true)
mkdir -p "$WORK/sysroot"
docker export "$cid" | tar -x -C "$WORK/sysroot" --numeric-owner
docker rm "$cid" >/dev/null
rm -f "$WORK/sysroot/.dockerenv"
KVER=$(ls "$WORK/sysroot/lib/modules" | sort -V | tail -1)
test -f "$WORK/sysroot/boot/vmlinuz-$KVER" || { echo "the system's files hold no kernel $KVER" >&2; exit 1; }
say "kernel $KVER"

# ── 2. The training image's files, by its digest ─────────────────────────────
say "the training image $IMAGE"
if [ "${STANDIN:-}" != 1 ]; then
  docker pull --quiet "$IMAGE"
  docker inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$IMAGE" | grep -qxF "$IMAGE" || { echo "the registry did not give $IMAGE" >&2; exit 1; }
fi
docker inspect --format '{{json .Config}}' "$IMAGE" > "$WORK/image-config.json"
cid=$(docker create "$IMAGE")
# Straight from the image's files to the partition's: one squashfs, every
# file's date the same.
docker export "$cid" | sqfstar -quiet -no-progress -comp zstd -Xcompression-level 9 -b 1M -mkfs-time "$SOURCE_DATE_EPOCH" -all-time "$SOURCE_DATE_EPOCH" "$WORK/image.sqfs"
docker rm "$cid" >/dev/null

verity() { # <file> <uuid> <salt>: appends the hash tree, prints "<root hash> <hash offset>"
  local file="$1" size padded
  size=$(stat -c %s "$file")
  padded=$(( (size + 4095) / 4096 * 4096 ))
  truncate -s "$padded" "$file"
  local out
  out=$(veritysetup format --uuid="$2" --salt="$3" --hash=sha256 --data-block-size=4096 --hash-block-size=4096 --hash-offset="$padded" "$file" "$file")
  echo "$(echo "$out" | awk '/^Root hash:/{print $3}') $padded"
}

read -r IMAGE_ROOT_HASH IMAGE_HASH_OFFSET < <(verity "$WORK/image.sqfs" "$IMAGE_VERITY_UUID" "$SALT_IMAGE")
say "the image's root hash $IMAGE_ROOT_HASH"

# ── 3. What the system knows of the image, written into the system ───────────
mkdir -p "$WORK/sysroot/etc/agentgates"
python3 - "$WORK/image-config.json" "$IMAGE" "$IMAGE_VERSION" "$IMAGE_ROOT_HASH" "$IMAGE_HASH_OFFSET" "$SYSTEM_VERSION" > "$WORK/sysroot/etc/agentgates/image.json" <<'PY'
import json, sys
config, image, version, root_hash, offset, system = sys.argv[1:7]
c = json.load(open(config))
cmd = (c.get("Entrypoint") or []) + (c.get("Cmd") or [])
if not cmd:
    raise SystemExit("the training image names no command")
print(json.dumps({
    "image": image, "version": version, "system": system,
    "cmd": cmd, "env": c.get("Env") or [], "cwd": c.get("WorkingDir") or "/",
    "partition": "agentgates-image", "rootHash": root_hash, "hashOffset": int(offset),
}, indent=1, sort_keys=True))
PY
printf '%s\n' "$SYSTEM_VERSION" > "$WORK/sysroot/etc/agentgates/system-version"

# ── 4. The system's partition ────────────────────────────────────────────────
say "the system's partition"
mkdir -p "$WORK/boot"
cp "$WORK/sysroot/boot/vmlinuz-$KVER" "$WORK/boot/vmlinuz-$KVER"
# Left out of the system: the kernel file (it is on the boot filesystem),
# and what no running system reads.
printf '%s\n' boot var/lib/apt/lists var/cache/apt var/log usr/share/doc usr/share/man usr/share/info usr/src > "$WORK/system.exclude"
mksquashfs "$WORK/sysroot" "$WORK/system.sqfs" -quiet -no-progress -noappend -comp zstd -Xcompression-level 15 -b 1M \
  -mkfs-time "$SOURCE_DATE_EPOCH" -all-time "$SOURCE_DATE_EPOCH" -ef "$WORK/system.exclude"
read -r SYSTEM_ROOT_HASH SYSTEM_HASH_OFFSET < <(verity "$WORK/system.sqfs" "$SYSTEM_VERITY_UUID" "$SALT_SYSTEM")
say "the system's root hash $SYSTEM_ROOT_HASH"

# ── 5. The start-up files ────────────────────────────────────────────────────
say "the start-up files"
"$HERE/initrd.sh" "$WORK/sysroot" "$KVER" "$SYSTEM_ROOT_HASH" "$SYSTEM_HASH_OFFSET" "$ROOT/init/initrd-init" "$WORK/boot/initrd.img-$KVER"

# ── 6. The boot filesystem ───────────────────────────────────────────────────
ln -s "vmlinuz-$KVER" "$WORK/boot/vmlinuz"
ln -s "initrd.img-$KVER" "$WORK/boot/initrd.img"
# A host that looks for the disk's system looks for these, and for the
# kernel under /boot: this filesystem answers both ways.
ln -s . "$WORK/boot/boot"
mkdir -p "$WORK/boot/lib/systemd" "$WORK/boot/sbin"
: > "$WORK/boot/sbin/init"
find "$WORK/boot" -depth -exec touch -h -d "@$SOURCE_DATE_EPOCH" {} +
BOOT_MIB=$(( $(mib "$(du -sb "$WORK/boot" | cut -f1)") + 96 ))
truncate -s "${BOOT_MIB}M" "$WORK/boot.img"
E2FSPROGS_FAKE_TIME="$SOURCE_DATE_EPOCH" mke2fs -q -t ext4 -U "$BOOT_FS_UUID" -L boot -E "hash_seed=$BOOT_FS_UUID,root_owner=0:0" -O ^has_journal -m 0 -d "$WORK/boot" "$WORK/boot.img"

# ── 7. The disk ──────────────────────────────────────────────────────────────
say "the disk"
SYS_MIB=$(mib "$(stat -c %s "$WORK/system.sqfs")")
IMG_MIB=$(mib "$(stat -c %s "$WORK/image.sqfs")")
DISK_MIB=$(( 1 + 4 + 128 + BOOT_MIB + SYS_MIB + IMG_MIB + 2 ))
DISK="$OUT/disk.img"
rm -f "$DISK"; truncate -s "${DISK_MIB}M" "$DISK"
sgdisk --clear --disk-guid="$DISK_GUID" \
  --new=1:1M:+4M               --typecode=1:ef02 --change-name=1:bios              --partition-guid=1:"${PART_GUID_PREFIX}1" \
  --new=2:0:+128M              --typecode=2:ef00 --change-name=2:esp               --partition-guid=2:"${PART_GUID_PREFIX}2" \
  --new=3:0:+"${BOOT_MIB}M"    --typecode=3:8300 --change-name=3:boot              --partition-guid=3:"${PART_GUID_PREFIX}3" \
  --new=4:0:+"${SYS_MIB}M"     --typecode=4:8300 --change-name=4:agentgates-system --partition-guid=4:"${PART_GUID_PREFIX}4" \
  --new=5:0:+"${IMG_MIB}M"     --typecode=5:8300 --change-name=5:agentgates-image  --partition-guid=5:"${PART_GUID_PREFIX}5" \
  "$DISK" >/dev/null
place() { # <partition number> <file>
  local start
  start=$(sgdisk --info="$1" "$DISK" | awk '/^First sector:/{print $3}')
  dd if="$2" of="$DISK" bs=1M seek=$(( start * 512 / 1048576 )) conv=notrunc,sparse status=none
}
place 3 "$WORK/boot.img"
place 4 "$WORK/system.sqfs"
place 5 "$WORK/image.sqfs"

# ── 8. What was built ────────────────────────────────────────────────────────
cp "$WORK/boot/vmlinuz-$KVER" "$OUT/vmlinuz"
cp "$WORK/boot/initrd.img-$KVER" "$OUT/initrd.img"
python3 - "$OUT" "$IMAGE" "$IMAGE_VERSION" "$SYSTEM_VERSION" "$KVER" "$SYSTEM_ROOT_HASH" "$IMAGE_ROOT_HASH" "$BOOT_FS_UUID" "$DISK_MIB" > "$OUT/manifest.json" <<'PY'
import hashlib, json, os, sys
out, image, image_version, system, kver, sys_hash, img_hash, boot_uuid, disk_mib = sys.argv[1:10]
def sha(name):
    h = hashlib.sha256()
    with open(os.path.join(out, name), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
print(json.dumps({
    "system": system, "image": image, "imageVersion": image_version, "kernel": kver,
    "systemRootHash": sys_hash, "imageRootHash": img_hash, "bootFsUuid": boot_uuid,
    "diskMiB": int(disk_mib),
    "sha256": {name: sha(name) for name in ("vmlinuz", "initrd.img", "disk.img")},
}, indent=1, sort_keys=True))
PY
say "built: $(cat "$OUT/manifest.json" | tr -d '\n' | cut -c1-400)"
