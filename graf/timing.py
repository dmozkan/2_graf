"""Wall-clock and CPU timing with one naming convention.

Every timed interval ("step") is reported as two fields:

    <step>_wall_s : elapsed wall-clock time in seconds (time.perf_counter)
    <step>_cpu_s  : process CPU time in seconds (time.process_time), summed
                    over all threads of the process, Gurobi threads included

Steps inside a trial never overlap, and a trial's own interval covers all its
steps plus file writing, so summing one column of performance.csv (one row per
lowest-level unit) never counts an interval twice.
"""

import time


class Stopwatch:
    """Measure wall-clock and process CPU time of one interval.

    Usage:
        with Stopwatch() as sw:
            ...
        row.update(sw.fields("solve"))

    or, for intervals with early exits:
        sw = Stopwatch().start()
        ...
        row.update(sw.fields("trial"))   # reads the running interval
    """

    def __init__(self):
        self._wall_start = None
        self._cpu_start = None
        self._wall_s = None
        self._cpu_s = None

    def start(self):
        self._wall_start = time.perf_counter()
        self._cpu_start = time.process_time()
        self._wall_s = None
        self._cpu_s = None
        return self

    def stop(self):
        self._wall_s = time.perf_counter() - self._wall_start
        self._cpu_s = time.process_time() - self._cpu_start
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    @property
    def wall_s(self):
        """Wall time of the stopped interval, or of the running one so far."""
        if self._wall_s is not None:
            return self._wall_s
        if self._wall_start is None:
            return None
        return time.perf_counter() - self._wall_start

    @property
    def cpu_s(self):
        """CPU time of the stopped interval, or of the running one so far."""
        if self._cpu_s is not None:
            return self._cpu_s
        if self._cpu_start is None:
            return None
        return time.process_time() - self._cpu_start

    def fields(self, step):
        """Return {"<step>_wall_s": ..., "<step>_cpu_s": ...}."""
        return {f"{step}_wall_s": self.wall_s, f"{step}_cpu_s": self.cpu_s}


def empty_fields(step):
    """Fields for a step that did not run (both None)."""
    return {f"{step}_wall_s": None, f"{step}_cpu_s": None}
