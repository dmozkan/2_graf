"""Result folders and file writers.

Every run writes to results/<data file stem>/<experiment>/run_<timestamp>[_suffix]/.
The single-level lanes run as separate processes in one run folder. Files are
therefore written to a temporary file and then renamed, so that no process reads
a half-written file, and reads are retried if a file is briefly locked.
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"


def resolve_data_path(data):
    """Data file given relative to the project root (or absolute)."""
    path = Path(data)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    return path


def new_run_folder(data_path, experiment, suffix=""):
    """Create results/<data stem>/<experiment>/run_<timestamp>[_suffix]/."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"run_{timestamp}" + (f"_{suffix.strip('_')}" if suffix else "")
    parent = RESULTS_ROOT / Path(data_path).stem / experiment
    parent.mkdir(parents=True, exist_ok=True)
    # Two runs started in the same second get separate folders (_2, _3, ...)
    folder, n = parent / name, 1
    while True:
        try:
            folder.mkdir()
            return folder, timestamp
        except FileExistsError:
            n += 1
            folder = parent / f"{name}_{n}"


def json_safe(value):
    """Recursively convert to JSON-serializable native types (keys to str)."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):  # NumPy scalars
        try:
            return json_safe(value.item())
        except Exception:
            pass
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            k = json_safe(k)
            out[k if isinstance(k, (str, int, float, bool)) else str(k)] = json_safe(v)
        return out
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    return str(value)


def _replace(tmp, path, retries=20):
    for _ in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # another process holds the file open (Windows)
            time.sleep(0.5)
    os.replace(tmp, path)


def _json_default(value):
    """NumPy scalars as numbers, anything else non-serializable as text."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def write_json(path, obj):
    """Write JSON atomically."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    _replace(tmp, path)


def write_text(path, text):
    """Write a text file atomically."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    _replace(tmp, path)


def read_json(path, retries=20):
    """Read JSON, or None if the file does not exist."""
    path = Path(path)
    for _ in range(retries):
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (PermissionError, json.JSONDecodeError):
            time.sleep(0.5)
    return None


def write_facility_counts(path, counts):
    """Facility counts, keys written as "(node, 'tech', 'scale')"."""
    write_json(path, {str(k): v for k, v in (counts or {}).items()})


def append_csv_row(path, row):
    """Append one row to a CSV file; new columns are added to the header."""
    path = Path(path)
    new = pd.DataFrame([{"timestamp": datetime.now().isoformat(), **row}])
    if path.exists():
        old = pd.read_csv(path)
        columns = list(old.columns) + [c for c in new.columns if c not in old.columns]
        new = pd.concat(
            [old.reindex(columns=columns), new.reindex(columns=columns)], ignore_index=True
        )
    new.to_csv(path, index=False, encoding="utf-8")
