# A rank-4 update through three passes on a single Spark

On December 13, 2026, one NVIDIA GB10 completed a two-step LoRA update to the attention output projection in block 17 of Inkling 2 Mini. The same parameter tensors participated in all three passes. The base model stayed frozen. This validates a small backward pass through the recurrent computation. Training at longer contexts or with many adapted blocks remains untested.

## Adapter evidence

With a fixed random two-class readout, the 32-token loss dropped from 0.995157 to 0.993298 after one step and 0.988107 after two. Both steps used the same example. The adapter had 21,504 FP32 parameters.

| Step | Gradient norm on visit 1 | Visit 2 | Visit 3 | Factor A | Factor B |
|---|---:|---:|---:|---:|---:|
| 1 | 0.05409 | 0.05745 | 0.07665 | 0 | 0.02578 |
| 2 | 0.05325 | 0.05754 | 0.07650 | 0.03634 | 0.02576 |

The initial zero in factor A's gradient is expected because factor B starts at zero. Each visit column measures the gradient at that invocation's adapter output. The two factor columns measure gradients on shared parameters. Removing the adapter exactly restored the original logits. Saving and reloading both factors exactly restored the adapted logits.

## Resource observations

| Configuration | Model load | Warm 256-token capture | Peak through capture | Peak with adapter |
|---|---:|---:|---:|---:|
| GB10 · six prefix MLPs on CPU | 301.08 s | 0.985 s | 36.52 GiB | 37.18 GiB |
| GB10 · all text layers on GPU, earlier loader | 208.06 s | 0.499 s | 47.92 GiB | Unverified |
| Apple M4 Max · MLX | 2.29 s | 0.318 s | 17.37 GiB | Untested |

Each capture time is **one** synchronized call after an uninstrumented call. It includes moving four hidden-state arrays into NumPy. The loader evolved between runs. The Spark default deliberately waits after each layer transfer and waits longer when Linux reports memory stalls. MLX uses lazy loading and a different weight representation. The peaks use separate allocator counters, PyTorch CUDA or MLX. They omit some host allocations. Do not use these numbers to predict training throughput or total memory.

On the successful adapter run the guard observed 110.98 GiB available at launch, 57.18 GiB minimum and 111.27 GiB at exit. Swap used changed from 8.31 to 8.55 GiB. A short burst of pressure still occurred. With unified memory, moving work to the CPU reduces GPU allocations without freeing all that memory for the host.

## Cross-checks

All four classifier losses fell after one step on each backend. Outputs after checkpoint reload matched exactly within the same run. Instrumentation left the final states unchanged. The 256 input token IDs had the same SHA-256 on both systems, `4b0c85bdc69e9d018dacbad335b3cbda52e47d10fafd0d33260c6316666d8299` (little-endian int32).

| Representation | Mean cosine, default Spark vs MLX | Lowest token cosine |
|---|---:|---:|
| Pass 1 | 0.9938 | 0.9523 |
| Pass 2 | 0.9808 | 0.8757 |
| Pass 3 | 0.9621 | 0.4227 |
| Final | 0.9919 | 0.8083 |

An earlier GPU-only capture also had a low minimum at pass 3 (0.4074). The discrepancy predates the CPU split. This tiny repeated input cannot identify the cause. Check behavior on task data before transferring a classifier.

## What went wrong along the way

- An initial direct asynchronous load grew host swap from about 1.6 GiB to about 10 GiB. Subsequent trials used synchronous CPU conversion and a monitored child. Several heavier attempts stopped when swap or pressure rose. A CUDA context allocation also failed after CPU loading. The current code creates the context first and paces transfers.
- The forward path worked even when the first adapter backward pass failed to compile Triton's helper for lack of `Python.h`. The successful environment used Python 3.12.3 and an existing CPython 3.12.14 include directory via `CPATH`. The setup guide suggests a managed Python for a fresh environment. The exact fresh install sequence has not been retested on another host.
- On the Spark, `uv pip check` flagged the `manylinux2014_sbsa` tag of `nvidia-cusparselt-cu13==0.8.1`. The installed library was an ARM aarch64 ELF. These tests passed despite that warning. They do not test sparse matrix library functionality.
- The Apple path used Python 3.12.10 on macOS 27.2.1, MLX 0.32.5 and the specific MLX-LM source revision in the README. The package check was clean. Both backends used the same verified checkpoint revision and tokenizer.
