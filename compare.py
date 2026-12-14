"""Compare the two synthetic traces, after verifying the input and checkpoint identities."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(folder):
    folder = Path(folder)
    a, b = [
        json.loads((folder / f"qualification-{key}.json").read_text())
        for key in ("mlx", "cuda")
    ]
    if (
        a["revision"] != b["revision"]
        or a["checks"][-1]["ids_sha256"] != b["checks"][-1]["ids_sha256"]
    ):
        raise ValueError("Different checkpoints or tokens")
    x, y = [
        np.load(folder / f"synthetic-{key}.npy", allow_pickle=False).astype(np.float64)
        for key in ("mlx", "cuda")
    ]
    if x.shape != (4, 256, 2304) or x.shape != y.shape:
        raise ValueError("Unexpected synthetic trace shape")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite trace")
    denom = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    if np.any(denom == 0):
        raise ValueError("Zero length vector")
    similarity = np.sum(x * y, axis=-1) / denom
    return {
        name: {
            "mean_cosine": round(float(c.mean()), 6),
            "minimum_cosine": round(float(c.min()), 6),
        }
        for name, c in zip(("pass1", "pass2", "pass3", "final"), similarity)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", nargs="?", default="receipts")
    print(json.dumps(compare(p.parse_args().directory), indent=2))
