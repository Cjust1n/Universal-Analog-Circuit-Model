"""
Resource guards for long jobs on the lab laptop (GTX 1050 Ti 4 GB, 8 GB RAM).

A crash loses hours of sizing or training, so every long script calls these:

    wait_for_ram(min_gb)      block until MemAvailable >= min_gb (polls /proc/meminfo)
    limit_torch(threads, gpu_fraction)
                              cap CPU threads and the share of GPU memory torch may take
    kill_stray_ngspice()      kill ngspice processes started by this process tree

No torch import at module level: the sizing jobs do not need it.
"""
import os
import signal
import time
from pathlib import Path


def available_ram_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    return float("inf")


def wait_for_ram(min_gb: float = 1.5, poll_s: float = 10.0, log=print) -> None:
    warned = False
    while (free := available_ram_gb()) < min_gb:
        if not warned:
            log(f"[resources] RAM tersedia {free:.2f} GB < {min_gb} GB, menunggu...")
            warned = True
        time.sleep(poll_s)


def limit_torch(threads: int = 2, gpu_fraction: float = 0.85) -> None:
    import torch
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(gpu_fraction)


def _children(pid: int) -> set:
    """All descendant pids of pid, from /proc (no psutil dependency)."""
    parent_of = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                parent_of[int(entry.name)] = int(fields[1])
            except (OSError, IndexError, ValueError):
                continue
    found, frontier = set(), {pid}
    while frontier:
        frontier = {p for p, ppid in parent_of.items() if ppid in frontier} - found
        found |= frontier
    return found


def kill_stray_ngspice() -> int:
    killed = 0
    for pid in _children(os.getpid()):
        try:
            if Path(f"/proc/{pid}/comm").read_text().strip() == "ngspice":
                os.kill(pid, signal.SIGKILL)
                killed += 1
        except OSError:
            continue
    return killed


def cap_parallel_sims(max_parallel: int = 3) -> None:
    """Cap how many ngspice runs opamp_sizing.size_topology starts at once, without
    editing graph-to-netlist. size_topology still builds a population of size
    lam = max(2, workers), so ES results for a seed are unchanged; only the thread pool
    that runs them is smaller (pool.map keeps the order)."""
    import opamp_sizing
    from concurrent.futures import ThreadPoolExecutor

    class _Capped(ThreadPoolExecutor):
        def __init__(self, max_workers=None, *args, **kwargs):
            super().__init__(min(max_workers or max_parallel, max_parallel), *args, **kwargs)

    opamp_sizing.ThreadPoolExecutor = _Capped
