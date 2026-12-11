"""Shared helpers for experiments: instance discovery, CSV appending, timing."""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
PREFLIB_DIR = Path(os.environ.get("PREFLIB_DIR", ROOT / "data" / "preflib"))
if not PREFLIB_DIR.exists():
    PREFLIB_DIR = ROOT / "data" / "preflib_small"


def preflib_instances(max_pairs: int = 4096, ndds: int = 0):
    """PrefLib 00036 instances with the given number of altruists, sorted by size."""
    out = []
    for p in sorted(PREFLIB_DIR.glob("*.wmd")):
        with open(p) as fh:
            for line in fh:
                if line.startswith("# TITLE:"):
                    parts = line.split("-")[-1].split()
                    n, k = int(parts[0]), int(parts[2])
                    if k == ndds and n <= max_pairs:
                        out.append((n, p))
                    break
    return sorted(out)


class CsvLog:
    def __init__(self, name: str, fresh: bool = False):
        self.path = RESULTS / name
        if fresh and self.path.exists():
            self.path.unlink()
        self.fields = None
        if self.path.exists():
            with open(self.path) as fh:
                r = csv.reader(fh)
                self.fields = next(r, None)

    def done_keys(self, key_fields):
        if not self.path.exists():
            return set()
        with open(self.path) as fh:
            return {tuple(row[k] for k in key_fields) for row in csv.DictReader(fh)}

    def write(self, row: dict):
        row = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in row.items()}
        new = not self.path.exists()
        if self.fields is None:
            self.fields = list(row.keys())
        with open(self.path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
