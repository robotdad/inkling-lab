# Inkling Lab · LoRA through three passes on one DGX Spark

This example runs the text model on one NVIDIA GB10. It learns a classifier at each of three passes through the same block and at the final output. An optional two-step LoRA test checks that gradients reach a shared projection on **all three visits**. A separate Apple Silicon path runs the classifier checks with MLX.

The deliberately simple task is to predict token ID parity in a repeated sentence. That makes it easy to check the plumbing with no training data, API key or external inference service. The exercise says nothing about accuracy on a real task. See [measured results and limitations](RESULTS.md).

**Observed on one GB10** — the 21,504-parameter adapter received gradients on all three visits to the shared block. Removing it restored the base predictions exactly. Reloading it restored the adapted predictions exactly. The default run peaked at 37.18 GiB in the CUDA allocator, with six feedforward blocks on CPU. The system still needs room for the full weights, host allocations and file cache.

For a first read, start with [the adapter and its checks](adapter.py). For a first run, use the memory guard below. The saved adapter is a pair of tensors for this test, with no PEFT export or text generation pipeline.

## Run on a Spark with 128 GB of unified memory

Use an idle machine. The tested stack was Linux aarch64, driver 580.178.04, CUDA 13.0 and Python 3.12. Run from the repository root with `curl`, `uv` and `nvidia-smi` available. Use a fresh virtual environment per platform.

```bash
uv venv --managed-python --python 3.12 .venv
source .venv/bin/activate
python -c 'import pathlib, sysconfig; assert (pathlib.Path(sysconfig.get_path("include")) / "Python.h").is_file()'
uv pip install --default-index https://download.pytorch.org/whl/cu130 'torch==2.14.1+cu130'
uv pip install --default-index https://pypi.org/simple \
  'transformers==5.27.1' 'accelerate==1.16.0' 'huggingface-hub==2.7.0' \
  'safetensors==0.8.0' 'psutil==7.2.2' 'numpy==2.5.5' 'tokenizers==0.23.3'
python fetch.py
HF_HUB_OFFLINE=1 TRITON_CACHE_DIR="$PWD/.triton-cache" python -u guard.py --lora
```

Omit `--lora` for just the four classifier tests. Expect several minutes to load. A successful run ends with a `PASS` line and the guard's memory summary. Check the **exit code** as well. A stale receipt from an earlier run can survive an aborted attempt. Each successful run replaces the receipts for that backend.

The default leaves the feedforward submodules of blocks 0–5 on CPU. The full repeating section, all attention, the adapter and the readout execute on CUDA. This reduced the GPU allocator peak in the test below. On a shared-memory machine it still consumes physical RAM. The optional `--all-gpu` mode passed the four classifier checks, but adapter attempts in that mode ran into pressure limits. Start with the default.

- [The checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) is pinned. The download needs about 18.2 GiB. The example leaves 200 GiB of disk free by default. Set `python fetch.py --reserve-gib 40` to choose another reserve. It compares file lengths and LFS SHA-256 or Git blob IDs against the revision metadata, then records them for offline checks. Keep Python assertions enabled.
- A naive asynchronous GPU load caused substantial swap growth on the test system. Use `guard.py`. This recipe loads synchronously on CPU, lets the pinned Transformers conversion expand the packed experts, then moves the BF16 text layers to the GPU gradually. The process opts out of transparent huge pages for itself. The portable PyTorch path uses eager attention and disables optional Hub kernels. No host tuning is required.
- The guard requires at least 84 GiB available and no other GPU compute process at launch. It samples host pressure and swap, checks for GPU contention and stops its own child if limits are crossed. It cannot reserve memory. Check `free -h`, `cat /proc/pressure/memory` and `nvidia-smi` before retrying a stop. The pressure checks need Linux PSI.
- The adapter backward pass invoked a Triton kernel in PyTorch. You need a C compiler and Python development headers even if forward passes and linear probes already work. A managed Python bundles headers. For an existing 3.12 environment missing `Python.h`, the test machine used an existing CPython 3.12 header directory in `CPATH` for this command only.
- The checkpoint conversion and projection path are version-specific. Recheck loading keys, shapes and gradients when changing versions. The code uses the text tower alone. It never calls generation.

## What gets tested

1. At 32 and 256 tokens, capture the outputs of zero-based block 17 on its three visits plus the final hidden state. Require four distinct, finite arrays of width 2,304 and exact agreement with the uninstrumented final output on that backend.
2. RMS-normalize the 256-token features. Fit a separate two-class linear readout at each depth with one AdamW step. Require nonzero gradient, lower loss, and identical predictions on reload. Each readout reuses the same temporary file. The receipt retains all four checks.
3. With `--lora`, insert a rank-4 update at `layers.17.self_attn.o_proj.linear`. Keep the base and random readout fixed. Use a zero-initialized output factor. Check the gradients on each visit, that both factors learn across two steps, that removing the adapter restores the original logits and that reloading it restores the adapted logits. The 32-token batch is intentionally tiny.

## Optional Apple Silicon comparison

Tested on an M4 Max with 128 GB. This uses the pinned [MLX-LM pull request](https://github.com/ml-explore/mlx-lm/pull/2086) revision. Review the source before building. The local version suffix labels this build.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install 'mlx==0.32.5' 'mlx-metal==0.32.5' 'transformers==5.27.1' \
  'tokenizers==0.23.3' 'tiktoken==0.14.0' 'numpy==2.5.5' 'sentencepiece==0.2.3' \
  'protobuf==7.37.0' pyyaml jinja2 pillow 'setuptools>=80' 'setuptools-scm>=9' wheel
rev=de9a97b3080b56a8f8de5846c0562c7a84ffba85
git init vendor/mlx-lm
git -C vendor/mlx-lm fetch --depth=1 https://github.com/ml-explore/mlx-lm.git "$rev"
git -C vendor/mlx-lm checkout --detach "$rev"
test "$(git -C vendor/mlx-lm rev-parse HEAD)" = "$rev" || exit 1
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM=0.32.2+inkling.de9a97b \
  uv pip install --no-build-isolation --no-deps ./vendor/mlx-lm
python fetch.py
HF_HUB_OFFLINE=1 python probe.py mlx
```

If the server no longer exposes that commit, fetch `refs/pull/2086/head` and verify the pinned object is available before checkout. A newer pull request head may behave differently.

## Check the evidence

The runs write `receipts/qualification-{cuda,mlx}.json` and `receipts/synthetic-{cuda,mlx}.npy`. Put these four files together and run `python compare.py receipts`. It checks revision and token IDs, then reports cosine similarity at each depth. Differences may reflect arithmetic, routing or implementation details. Validate a downstream task separately on each backend before moving trained weights between them.

Run `python -m unittest -v` with NumPy for CPU-only checks. The Git allowlist excludes weights, virtual environments, receipts and generated data.

## Related work

- The [NVIDIA Spark community thread](https://forums.developer.nvidia.com/t/inkling-2-mini/389745) and [NVIDIA NIM guide](https://docs.nvidia.com/nim/large-language-models/get-started/advanced/get-started-inkling-2-mini) cover serving Inkling. For Spark training and memory lessons on other architectures, see the [Meep² discussion](https://forums.developer.nvidia.com/t/387379).
- [NVIDIA NeMo AutoModel](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Mini) documents Inkling training on four GB200 GPUs and explains the repeated blocks. [InklingEngine](https://github.com/ManyGlue0/InklingEngine) includes a custom CUDA LoRA trainer. [Zap](https://github.com/tkellogg/zap) demonstrates application-specific adapters on Apple Silicon.
- This example focuses on one narrow question. Does a small adapter on a single GB10 receive gradients through each use of a repeated layer and survive a save and reload?

## License

The code and documentation in this repository are [MIT licensed](LICENSE). The [Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is distributed separately by Thinking Machines under Apache 2.0. Dependencies retain their own licenses.
