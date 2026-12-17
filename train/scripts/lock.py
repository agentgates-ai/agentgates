"""Turns pip's install report into requirements.lock: every package the image
installs on top of its base, by exact version and the sha256 of the file pip
chose. The build installs exactly these files (--no-deps --require-hashes).

Run inside the base image (the CI's lock job does):
    pip install --dry-run --quiet --report report.json -r requirements.in
    python3 scripts/lock.py report.json requirements.in <base image> > requirements.lock
"""

from __future__ import annotations

import hashlib
import json
import sys


def main(report_path: str, requirements_in: str, base: str, urls: bool = False) -> None:
    """`urls`: each file by its own address (the engine's lock, whose files
    come from two indexes: PyTorch's and PyPI)."""
    report = json.load(open(report_path))
    lines = []
    for item in report.get("install", []):
        meta = item.get("metadata", {})
        name = meta.get("name")
        version = meta.get("version")
        info = item.get("download_info") or {}
        hashes = (info.get("archive_info") or {}).get("hashes") or {}
        sha = hashes.get("sha256")
        if not (name and version and sha):
            raise SystemExit(f"no exact file for {name} {version}: the lock needs a file with a sha256")
        if urls:
            url = info.get("url") or ""
            if not url.startswith("https://") or "#" in url:
                raise SystemExit(f"no plain https address for {name} {version}: {url[:120]}")
            lines.append((name.lower(), f"{name} @ {url} --hash=sha256:{sha}"))
        else:
            lines.append((name.lower(), f"{name}=={version} --hash=sha256:{sha}"))
    inputs = open(requirements_in, "rb").read()
    which = requirements_in.rsplit("/", 1)[-1]
    print(f"# {which.replace('.in', '.lock')}: what the training image installs, exact files.")
    print(f"# base: {base}")
    print(f"# from {which} sha256 {hashlib.sha256(inputs).hexdigest()}")
    for _, line in sorted(lines):
        print(line)


if __name__ == "__main__":
    args = sys.argv[1:]
    use_urls = "--urls" in args
    args = [a for a in args if a != "--urls"]
    main(*args[:3], urls=use_urls)
