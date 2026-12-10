"""Verify the hashes of every distributed file without importing PyTorch."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "release_manifest.json").read_text(encoding="utf-8"))
for relative, expected in manifest["files"].items():
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Release file changed: {relative}")
print(f"Verified {len(manifest['files'])} release files.")
