#!/usr/bin/env python3
"""Download the two pinned model revisions and verify their weight checksums.

The calibrated ensemble is defined in owenizer_detector/models.py; the revision
pins there must match this table. Each weight file is checked for exact size and
SHA-256 (the Hugging Face LFS checksum of the safetensors at that revision).

Behavior:
  * With a network connection: downloads both models at their pinned revisions,
    verifies them, exits 0.
  * With HF_HUB_OFFLINE=1 (or --offline): uses only the existing Hugging Face
    cache. Exits 0 when both weights are already cached and verified, so
    scoring keeps working fully offline; exits 1 otherwise.

About 3.3 GB total (Desklib ~1.74 GB, Vanguard ~1.58 GB). Download once, then
run everything with HF_HUB_OFFLINE=1.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    sys.exit("huggingface-hub is required (pip install -r requirements.txt)")


MODELS = [
    {
        "repo": "desklib/ai-text-detector-v1.01",
        "revision": "5fdea974cd4287c61674951ec78803aa274e2fb7",
        "file": "model.safetensors",
        "bytes": 1736100972,
        "sha256": "c024a1704c65f5a4bffeda58745c58fc0ed67d6ca07b158b068a257238815265",
    },
    {
        "repo": "ShantanuT01/vanguard-ai-text-detector",
        "revision": "823061be63b90f2b42f64ac1e1f82772e872533b",
        "file": "model.safetensors",
        "bytes": 1583347532,
        "sha256": "dd671ad2d64319210ba6a41b32275bd84e81c696b3dfba488833edcf24861c22",
    },
]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while data := handle.read(chunk):
            digest.update(data)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="use only the existing HF cache (same as HF_HUB_OFFLINE=1)")
    args = parser.parse_args(argv)
    offline = args.offline or os.environ.get("HF_HUB_OFFLINE") == "1"
    failed = 0
    for model in MODELS:
        print(f"[fetch] {model['repo']} @ {model['revision'][:12]}")
        try:
            weight = Path(hf_hub_download(
                repo_id=model["repo"],
                filename=model["file"],
                revision=model["revision"],
                local_files_only=offline,
            ))
        except Exception as exc:  # noqa: BLE001 - report any resolution failure uniformly
            print(f"[fetch]   failed to resolve {model['repo']}: {exc}")
            failed += 1
            continue
        size = weight.stat().st_size
        digest = sha256_file(weight)
        if digest != model["sha256"] or size != model["bytes"]:
            print(f"[fetch]   CHECKSUM MISMATCH {model['file']}: size {size} (expected {model['bytes']}), sha256 {digest[:16]}...")
            failed += 1
            continue
        print(f"[fetch]   ok: {model['file']} ({size:,} bytes, sha256 verified)")
    if failed:
        print(f"[fetch] {failed} of {len(MODELS)} models missing or failed verification", file=sys.stderr)
        sys.exit(1)
    print("[fetch] done: both models verified; scoring now works offline (HF_HUB_OFFLINE=1).")


if __name__ == "__main__":
    main()
