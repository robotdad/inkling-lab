"""Download only Inkling's public text checkpoint and verify each file. No login."""

import argparse
import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

REV = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
REPO = "thinkingmachines/Inkling-2-Mini"
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "hf_quant_config.json",
    "model.safetensors.index.json",
    "generation_config.json",
    "model-00001-of-00001.safetensors",
]


def digest(path, lfs):
    h = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reserve-gib", type=int, default=200)
    args = ap.parse_args()
    root = Path("model")
    root.mkdir(exist_ok=True)
    base = "https://huggingface.co/"
    with urllib.request.urlopen(
        base + "api/models/" + REPO + "/revision/" + REV + "?blobs=true", timeout=60
    ) as resp:
        info = json.load(resp)
    assert info["sha"] == REV
    files = {r["rfilename"]: r for r in info["siblings"]}
    records = {}
    for name in FILES:
        f = files[name]
        lfs = f.get("lfs")
        expect = lfs["sha256"] if lfs else f["blobId"]
        size = f["size"]
        path = root / name
        part = path.with_suffix(path.suffix + ".part")
        if not path.exists():
            if shutil.disk_usage(root).free < size + args.reserve_gib * (1 << 30):
                raise RuntimeError("Insufficient free space")
            print("fetch", name, size, flush=True)
            if not part.exists() or part.stat().st_size != size:
                subprocess.run(
                    [
                        "curl",
                        "-q",
                        "-fsSL",
                        "--proto",
                        "=https",
                        "--retry",
                        "4",
                        "--connect-timeout",
                        "25",
                        "-C",
                        "-",
                        "-o",
                        str(part),
                        base + REPO + "/resolve/" + REV + "/" + name,
                    ],
                    check=True,
                )
            if part.stat().st_size != size or digest(part, lfs) != expect:
                raise RuntimeError("Download verification failed: " + name)
            part.rename(path)
        elif path.stat().st_size != size or digest(path, lfs) != expect:
            raise RuntimeError("Existing file does not match " + name)
        records[name] = {"bytes": size, "hash": expect}
    Path("receipts").mkdir(exist_ok=True)
    Path("receipts/checkpoint.json").write_text(
        json.dumps({"repo": REPO, "revision": REV, "files": records}, indent=2)
    )
    print("verified", REV, sum(x["bytes"] for x in records.values()), flush=True)


if __name__ == "__main__":
    main()
