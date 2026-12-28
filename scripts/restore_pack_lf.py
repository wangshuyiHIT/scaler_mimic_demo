"""Restore Windows CRLF checkouts so the motion-pack hashes match."""

import hashlib
import json
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    base = (root / "data").resolve()
    manifest = json.loads((base / "manifest.json").read_bytes().replace(b"\r\n", b"\n"))
    restored = 0
    for name, digest in manifest["files"].items():
        path = (base / name).resolve()
        if not path.is_relative_to(base):
            raise SystemExit(f"bad path {name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == digest:
            continue
        fixed = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if hashlib.sha256(fixed).hexdigest() != digest:
            raise SystemExit(f"Pack input changed: {name}")
        path.write_bytes(fixed)
        restored += 1
    print(f"pack ok, restored {restored}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
