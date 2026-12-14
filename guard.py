"""Run the Spark smoke test in a child with host-level memory and contention checks."""

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil


def pressure():
    full = Path("/proc/pressure/memory").read_text().splitlines()[1]
    return float(full.split()[1].split("=")[1])


def peers(pid):
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    return [int(x) for x in pids.split() if x.isdigit() and int(x) != pid]


def sample():
    return (
        round(psutil.virtual_memory().available / 2**30, 2),
        round(psutil.swap_memory().used / 2**30, 2),
        pressure(),
    )


def counters():
    names = [
        "compact_stall",
        "pgmajfault",
        "pswpout",
        "pgscan_direct",
        "thp_fault_alloc",
    ]
    d = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return [int(d[key]) for key in names]


before = counters()
mem, swap, psi = sample()
print(
    "Initial available GiB, swap used GiB, full PSI avg10", mem, swap, psi, flush=True
)
if mem < 84 or psi > 1 or peers(None):
    sys.exit("Host busy")
env = dict(
    os.environ,
    MALLOC_ARENA_MAX="2",
    MALLOC_MMAP_THRESHOLD_="131072",
    OMP_NUM_THREADS="4",
)
proc = subprocess.Popen(
    [sys.executable, "-u", "probe.py", "cuda", *sys.argv[1:]], env=env
)
minimum = mem
consecutive = 0
last = time.monotonic()
try:
    while proc.poll() is None:
        free, used, psi = sample()
        minimum = min(free, minimum)
        # File-backed page faults can move avg10 during loading with >90 GiB free.
        # Bound sustained pressure and stop immediately for real memory or GPU contention.
        consecutive = consecutive + 1 if psi > 4 else 0
        if time.monotonic() - last > 10:
            print(
                "available GiB, swap used GiB, full PSI avg10",
                free,
                used,
                psi,
                flush=True,
            )
            last = time.monotonic()
        if (
            free < 30
            or used > swap + 0.5
            or psi > 12
            or consecutive >= 15
            or peers(proc.pid)
        ):
            print(
                "Stopping own process due to host contention",
                free,
                used,
                psi,
                flush=True,
            )
            proc.terminate()
            break
        time.sleep(1)
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(12)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    print("Minimum available GiB", minimum, "final", sample(), flush=True)
    print(
        "host delta compact_stall pgmajfault pswpout pgscan_direct thp_fault_alloc",
        [a - b for a, b in zip(counters(), before)],
        flush=True,
    )
sys.exit(proc.returncode)
