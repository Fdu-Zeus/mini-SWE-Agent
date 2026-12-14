"""Package source files only; does not import or execute the project."""

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    tracked = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                             cwd=root, check=True, capture_output=True).stdout.decode("utf-8").split("\0")
    files = sorted(set(p for p in tracked if p))
    hashes = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in files:
            path = root / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Unexpected non-regular source file: {name}")
            if any(p in {".git", ".venv", ".env", "__pycache__", "artifacts", ".runtime"} for p in Path(name).parts):
                raise ValueError(f"Unexpected private/runtime path: {name}")
            content = path.read_bytes()
            if name.endswith(".sh"):
                content = content.replace(b"\r\n", b"\n")
            hashes[name] = hashlib.sha256(content).hexdigest()
            archive.writestr(name, content)
        archive.writestr("SOURCE_MANIFEST.json", json.dumps({
            "upstream_commit": "a83fcae82d2a08f0ee0c688f9d137b3566c097f8",
            "mini_version": "2.4.6", "status": "development snapshot; see PROJECT_STATUS.md for server validation; no local project tests",
            "date": "2026-11-08", "files": hashes,
        }, indent=2))
    checksum = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.output.with_suffix(args.output.suffix + ".sha256").write_text(
        f"{checksum}  {args.output.name}\n", encoding="ascii")
    print(json.dumps({"archive": str(args.output), "source_files": len(hashes),
                      "bytes": args.output.stat().st_size, "sha256": checksum}, indent=2))


if __name__ == "__main__":
    main()
