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


def main(report_path: str, requirements_in: str, base: str) -> None:
    report = json.load(open(report_path))
    lines = []
    for item in report.get("install", []):
        meta = item.get("metadata", {})
        name = meta.get("name")
        version = meta.get("version")
        hashes = ((item.get("download_info") or {}).get("archive_info") or {}).get("hashes") or {}
        sha = hashes.get("sha256")
        if not (name and version and sha):
            raise SystemExit(f"no exact file for {name} {version}: the lock needs a file with a sha256")
        lines.append((name.lower(), f"{name}=={version} --hash=sha256:{sha}"))
    inputs = open(requirements_in, "rb").read()
    print("# requirements.lock: what the training image installs on its base, exact files.")
    print(f"# base: {base}")
    print(f"# from requirements.in sha256 {hashlib.sha256(inputs).hexdigest()}")
    for _, line in sorted(lines):
        print(line)


if __name__ == "__main__":
    main(*sys.argv[1:4])
