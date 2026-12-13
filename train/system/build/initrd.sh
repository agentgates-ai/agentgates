#!/usr/bin/env bash
# Builds the start-up files (the initrd): the little the machine needs to
# open its system's partition and check it.
#
#   initrd.sh <the system's files> <kernel version> <system root hash> <hash offset> <its init> <out file>
#
# What goes in, all of it taken from the system's own files (built from
# pinned packages): a static busybox, the dm-verity tool and the module
# loader with the libraries they load, the kernel modules for the disk and
# the filesystems, the init script, and the system partition's root hash.
# The same input gives the same bytes: every file's date is one date, and
# the archive lists them in one order.
set -euo pipefail

SYSROOT="${1:?}"; KVER="${2:?}"; ROOT_HASH="${3:?}"; HASH_OFFSET="${4:?}"; INIT="${5:?}"; OUT="${6:?}"
: "${SOURCE_DATE_EPOCH:?}"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

mkdir -p "$T"/{bin,sbin,etc/agentgates,proc,sys,dev,run,lib,lib64,usr/bin,usr/sbin,usr/lib,lower,upper,newroot,tmp}

# busybox, static: the shell and the few tools the init script calls.
BB="$SYSROOT/usr/bin/busybox"
test -x "$BB" || BB="$SYSROOT/bin/busybox"
file "$BB" | grep -q "statically linked" || { echo "the system's busybox is not static" >&2; exit 1; }
cp "$BB" "$T/bin/busybox"
for applet in sh mount umount mkdir cat echo grep sleep sync poweroff switch_root ln ls; do
  ln -s busybox "$T/bin/$applet"
done

# A program of the system's and every library it loads, at the same paths.
copy_exec() {
  local src="$SYSROOT$1" dst="$T$1"
  test -x "$src" || { echo "the system's files hold no $1" >&2; exit 1; }
  mkdir -p "$(dirname "$dst")"
  cp "$src" "$dst"
  # The libraries, read from the program's own headers inside the system's
  # files (nothing of the build machine's is copied).
  chroot "$SYSROOT" /usr/bin/ldd "$1" 2>/dev/null | awk '{for (i = 1; i <= NF; i++) if ($i ~ /^\//) print $i}' | sort -u | while read -r lib; do
    local real
    real=$(chroot "$SYSROOT" /usr/bin/readlink -f "$lib")
    mkdir -p "$T$(dirname "$lib")" "$T$(dirname "$real")"
    cp -n "$SYSROOT$real" "$T$real"
    [ "$lib" = "$real" ] || ln -sf "$real" "$T$lib"
  done
}
copy_exec /usr/sbin/veritysetup
copy_exec /usr/bin/kmod
ln -s ../bin/kmod "$T/usr/sbin/modprobe"
ln -s ../usr/bin/kmod "$T/sbin/modprobe" 2>/dev/null || true
ln -s ../usr/sbin/veritysetup "$T/sbin/veritysetup" 2>/dev/null || true

# The kernel modules the start needs, and what each of them needs: the disk
# (virtio), dm-verity, squashfs, the overlay. One built into the kernel is
# simply not there to copy.
MODULES="virtio_pci virtio_blk virtio_scsi sd_mod nvme dm_mod dm_verity dm_bufio squashfs overlay zstd_decompress"
mkdir -p "$T/lib/modules/$KVER"
cp "$SYSROOT/lib/modules/$KVER/modules.builtin" "$SYSROOT/lib/modules/$KVER/modules.builtin.modinfo" "$SYSROOT/lib/modules/$KVER/modules.order" "$T/lib/modules/$KVER/" 2>/dev/null || true
: > "$T/etc/agentgates/modules"
for m in $MODULES; do
  if chroot "$SYSROOT" /usr/sbin/modprobe -S "$KVER" --show-depends "$m" > "$T/.deps" 2>/dev/null; then
    awk '$1 == "insmod" {print $2}' "$T/.deps" | while read -r ko; do
      mkdir -p "$T$(dirname "$ko")"
      cp -n "$SYSROOT$ko" "$T$ko"
    done
    echo "$m" >> "$T/etc/agentgates/modules"
  fi
done
rm -f "$T/.deps"
depmod -b "$T" "$KVER"

install -m 0755 "$INIT" "$T/init"
printf '%s\n' "$ROOT_HASH" > "$T/etc/agentgates/system.roothash"
printf '%s\n' "$HASH_OFFSET" > "$T/etc/agentgates/system.hashoffset"

find "$T" -depth -exec touch -h -d "@$SOURCE_DATE_EPOCH" {} +
( cd "$T" && find . -mindepth 1 -print0 | sort -z | cpio --null --create --format=newc --reproducible --owner=0:0 --quiet ) | gzip -9 -n > "$OUT"
echo "start-up files: $(stat -c %s "$OUT") bytes, sha256 $(sha256sum "$OUT" | cut -d' ' -f1)"
