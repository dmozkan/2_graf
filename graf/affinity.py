"""Pin the current process (and so all its Gurobi threads) to a set of CPUs."""

import os


def parse_cpus(spec):
    """'0-15' or '0-7,16-23' -> sorted list of CPU ids; None/'' /'none' -> None."""
    if spec is None or str(spec).strip().lower() in ("", "none"):
        return None
    cpus = set()
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return sorted(cpus)


def available_cpus():
    """Number of logical CPUs visible to this process."""
    return os.cpu_count() or 1


def check_cpus(cpus, label=""):
    """Raise if a CPU id does not exist on this machine."""
    if cpus is None:
        return
    n = available_cpus()
    bad = [c for c in cpus if c < 0 or c >= n]
    if bad:
        raise ValueError(
            f"{label} CPUs {bad} do not exist: this machine has {n} logical CPUs "
            f"(0-{n - 1})"
        )


def pin_process(cpus, label=""):
    """Restrict the current process to ``cpus``; returns the applied CPU list.

    Threads created afterwards (e.g. Gurobi's) inherit the restriction.
    """
    if cpus is None:
        return None
    check_cpus(cpus, label)
    try:
        import psutil

        proc = psutil.Process()
        proc.cpu_affinity(list(cpus))
        applied = proc.cpu_affinity()
    except ImportError:
        if not hasattr(os, "sched_setaffinity"):
            raise RuntimeError("CPU pinning needs psutil on this platform")
        os.sched_setaffinity(0, set(cpus))
        applied = sorted(os.sched_getaffinity(0))
    print(f"[{label}] pinned to CPUs {applied[0]}-{applied[-1]} ({len(applied)} CPUs)")
    return applied
