"""Frozen text-only Inkling activations and a synthetic token-head fit."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from fetch import FILES, REPO, REV, digest

TAPS = ("pass1", "pass2", "pass3", "final")
ROOT = Path("model")
OUT = Path("receipts")


def check():
    if not __debug__:
        raise RuntimeError("Run without -O to retain validation checks")
    record = json.loads((OUT / "checkpoint.json").read_text())
    assert record["revision"] == REV and record["repo"] == REPO
    assert set(record["files"]) == set(FILES)
    for name, item in record["files"].items():
        path = ROOT / name
        if (
            path.stat().st_size != item["bytes"]
            or digest(path, len(item["hash"]) == 64) != item["hash"]
        ):
            raise RuntimeError(f"Checkpoint mismatch in {name}")


def guard():
    import psutil

    if psutil.virtual_memory().available < 24 * (1 << 30):
        raise RuntimeError("Insufficient available host memory")
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    if any(s.strip().isdigit() and int(s) != os.getpid() for s in pids.splitlines()):
        raise RuntimeError("Another GPU job is running")


class Spark:
    def __init__(self, cpu_prefix=6):
        # Local to this process. Avoid high-order allocations during BF16 expansion.
        import ctypes

        if ctypes.CDLL(None).prctl(41, 1, 0, 0, 0) != 0:
            raise RuntimeError("Could not opt out of huge pages for this process")
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        os.environ["USE_HUB_KERNELS"] = "0"
        import torch
        import transformers
        from transformers import AutoConfig, Inkling2LoopForConditionalGeneration

        guard()
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        import psutil

        if psutil.virtual_memory().available < 84 * (1 << 30):
            raise RuntimeError("Need 84 GiB available before loading")
        torch.cuda.set_per_process_memory_fraction(0.58)
        # Create the primary CUDA context while the large host buffers are
        # still unallocated. Fail early if the driver cannot reserve it.
        torch.zeros(1, device="cuda:0")
        torch.cuda.synchronize()
        self.metadata = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "transformers": transformers.__version__,
        }
        config = AutoConfig.from_pretrained(ROOT, local_files_only=True)
        # Transformers' Inkling2Loop conversion mapping unpacks the experts itself.
        if hasattr(config, "quantization_config"):
            del config.quantization_config
        model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
            ROOT,
            config=config,
            device_map={"": "cpu"},
            dtype=torch.bfloat16,
            local_files_only=True,
            use_kernels=False,
            attn_implementation="eager",
            output_loading_info=True,
        )
        for key in ["missing_keys", "mismatched_keys", "error_msgs"]:
            if info.get(key):
                raise RuntimeError(f"{key}: {str(info[key])[:400]}")
        self.net = model.model.language_model.eval().requires_grad_(False)
        self.metadata.update(
            unexpected_keys=len(info.get("unexpected_keys", [])),
            backbone_dtype=str(next(self.net.parameters()).dtype),
        )
        assert len(self.net.layers) == 24
        del model
        print("CPU conversion complete, transferring text tower", flush=True)
        import gc

        gc.collect()

        # Keep the six non-recurrent prefix MoE blocks on the CPU by default.
        # They see frozen inputs, so no activation from them needs a backward graph.
        class HostMLP(torch.nn.Module):
            def __init__(self, block):
                super().__init__()
                self.block = block

            def forward(self, x):
                return self.block(x.cpu()).to(x.device)

        host = []
        for i in range(cpu_prefix):
            prefix = self.net.layers[i]
            host.append(prefix.mlp)
            prefix.mlp = torch.nn.Identity()
        self.metadata["cpu_prefix_mlps"] = len(host)
        # GB10 shares RAM between host and GPU. Pace allocations to avoid
        # accumulating page-compaction stalls while other services are running.
        for index, layer in enumerate(self.net.layers):
            layer.to("cuda:0")
            torch.cuda.synchronize()
            if index % 4 == 3:
                print(
                    "GPU layers",
                    index + 1,
                    "allocated GiB",
                    torch.cuda.memory_allocated() / 2**30,
                    flush=True,
                )
            time.sleep(4)
            for _ in range(60):
                if (
                    float(
                        Path("/proc/pressure/memory")
                        .read_text()
                        .splitlines()[1]
                        .split()[1]
                        .split("=")[1]
                    )
                    < 0.6
                ):
                    break
                time.sleep(1)
            else:
                raise RuntimeError(
                    "Persistent host memory pressure during GPU transfer"
                )
        self.net.to("cuda:0")
        for i, block in enumerate(host):
            self.net.layers[i].mlp = HostMLP(block).eval()
        torch.cuda.empty_cache()
        guard()

    def run(self, ids, taps=True):
        import torch

        guard()
        x = torch.tensor(ids, dtype=torch.long, device="cuda")
        values = []

        def capture(layer, inputs, out):
            values.append(out.detach())

        hook = self.net.layers[17].register_forward_hook(capture) if taps else None
        try:
            with torch.no_grad():
                z = self.net(input_ids=x, use_cache=False).last_hidden_state
                assert len(values) == (3 if taps else 0)
                return torch.stack(values + [z]).float().cpu().numpy()
        finally:
            if hook:
                hook.remove()

    def peak(self):
        import torch

        return torch.cuda.max_memory_allocated() / 2**30

    def train(self, features, labels):
        import torch

        torch.manual_seed(123)
        x = torch.tensor(features, device="cuda")
        y = torch.tensor(labels, device="cuda")
        head = torch.nn.Linear(x.shape[-1], 2, device="cuda")
        opt = torch.optim.AdamW(head.parameters(), lr=0.0005)

        def loss():
            return torch.nn.functional.cross_entropy(head(x), y)

        before = loss()
        before.backward()
        grad = float(head.weight.grad.norm())
        opt.step()
        after = loss()
        assert grad > 0 and 0 <= after.item() < before.item()
        state = {k: v.detach().cpu().numpy() for k, v in head.state_dict().items()}
        fname = OUT / "synthetic-head-cuda.npz"
        np.savez(fname, **state)
        fresh = torch.nn.Linear(x.shape[-1], 2, device="cuda")
        with np.load(fname, allow_pickle=False) as saved:
            fresh.load_state_dict({k: torch.tensor(saved[k]) for k in saved.files})
        assert torch.equal(head(x), fresh(x))
        return {
            "before": before.item(),
            "after": after.item(),
            "grad_norm": grad,
            "reload_equal": True,
        }


class Mac:
    def __init__(self):
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.utils import load_model

        mx.set_memory_limit(70 << 30)
        mx.set_cache_limit(8 << 30)
        model, _ = load_model(ROOT, lazy=True)
        self.net = model.model.language_model
        self.net.eval()
        self.net.freeze()
        mx.eval(self.net.parameters())
        self.metadata = {
            "mlx": mx.__version__,
            "mlx_lm": mlx_lm.__version__,
            "gpu": mx.device_info()["device_name"],
        }
        assert len(self.net.layer_visits) == 48

    def run(self, ids, taps=True):
        import mlx.core as mx

        values = []
        layer = self.net.layers[17]

        def capture(*a, **kw):
            result = layer(*a, **kw)
            values.append(result[0])
            return result

        if taps:
            self.net.layers[17] = capture
        try:
            end = self.net(mx.array(ids, dtype=mx.int32))
            assert len(values) == (3 if taps else 0)
            out = mx.stack(values + [end]).astype(mx.float32)
            mx.eval(out)
            return np.array(out)
        finally:
            self.net.layers[17] = layer

    def peak(self):
        import mlx.core as mx

        return mx.get_peak_memory() / 2**30

    def train(self, features, labels):
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx import nn

        mx.random.seed(123)
        head = nn.Linear(features.shape[-1], 2)
        x = mx.array(features)
        y = mx.array(labels, dtype=mx.int32)

        def loss(m):
            return nn.losses.cross_entropy(m(x), y, reduction="mean")

        before, grads = nn.value_and_grad(head, loss)(head)
        grad = mx.linalg.norm(grads["weight"])
        opt = optim.AdamW(learning_rate=0.0005, bias_correction=True)
        opt.update(head, grads)
        after = loss(head)
        mx.eval(before, after, grad)
        assert grad.item() > 0 and 0 <= after.item() < before.item()
        fname = str(OUT / "synthetic-head-mlx.safetensors")
        head.save_weights(fname)
        fresh = nn.Linear(features.shape[-1], 2)
        fresh.load_weights(fname)
        assert mx.array_equal(head(x), fresh(x)).item()
        return {
            "before": before.item(),
            "after": after.item(),
            "grad_norm": grad.item(),
            "reload_equal": True,
        }


def normalize(x):
    return x / np.maximum(np.sqrt(np.mean(x * x, axis=-1, keepdims=True)), 1e-6)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("backend", choices=["mlx", "cuda"])
    cli.add_argument(
        "--all-gpu", action="store_true", help="Also move the prefix MLPs to CUDA"
    )
    cli.add_argument(
        "--lora",
        action="store_true",
        help="Run two tiny shared-layer adapter updates on CUDA",
    )
    args = cli.parse_args()
    if (args.lora or args.all_gpu) and args.backend != "cuda":
        cli.error("--lora and --all-gpu require CUDA")
    check()
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    print("loading", args.backend, flush=True)
    t = time.perf_counter()
    model = Mac() if args.backend == "mlx" else Spark(0 if args.all_gpu else 6)
    r = dict(model.metadata, revision=REV, load_s=time.perf_counter() - t, checks=[])
    print(r, flush=True)
    for n in [32, 256]:
        ids = tok.encode(
            "The gardener moved the blue pot. A robin sang from the oak. " * 32,
            add_special_tokens=False,
        ).ids[:n]
        assert len(ids) == n
        ref = model.run([ids], False)
        start = time.perf_counter()
        z = model.run([ids])
        elapsed = time.perf_counter() - start
        assert z.shape == (4, 1, n, 2304) and np.isfinite(z).all()
        assert np.array_equal(ref[0], z[-1]), "Instrumentation altered final states"
        assert all(not np.array_equal(z[i], z[i + 1]) for i in range(3))
        record = {
            "tokens": n,
            "tapped_seconds": elapsed,
            "shape": list(z.shape),
            "peak_gib": model.peak(),
            "unchanged": True,
            "ids_sha256": hashlib.sha256(
                np.array(ids, dtype="<i4").tobytes()
            ).hexdigest(),
        }
        print(record, flush=True)
        r["checks"].append(record)
    r["heads"] = {
        k: model.train(normalize(x[0]), np.array(ids, dtype="int64") % 2)
        for k, x in zip(TAPS, z)
    }
    if args.lora:
        from adapter import qualify

        r["lora"] = qualify(model.net, ids[:32], OUT)
        print("adapter", r["lora"], flush=True)
    r["peak_gib"] = model.peak()
    np.save(OUT / ("synthetic-" + args.backend + ".npy"), z[:, 0])
    (OUT / ("qualification-" + args.backend + ".json")).write_text(
        json.dumps(r, indent=2)
    )
    print("PASS", r["heads"], flush=True)


if __name__ == "__main__":
    main()
