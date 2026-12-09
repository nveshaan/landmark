"""Crash-safe result storage.

* results.jsonl  – one JSON line per finished (dataset, mode, seed, selector,
  budget, decoder) run; each line is flushed + fsync'ed immediately, so at most
  the run in progress is lost on interruption. A truncated last line is ignored.
* selections/    – cached landmark sets (.npy, written atomically) so that a
  resumed run reuses them and all decoders see the same landmarks.
* errors.jsonl   – failures (when continue_on_error is on).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

KEY_FIELDS = ("dataset", "feature_mode", "seed", "selector", "budget", "decoder")


def run_key(**kw) -> tuple:
    return tuple(str(kw[f]) for f in KEY_FIELDS)


class ResultStore:
    def __init__(self, results_dir: str):
        self.dir = Path(results_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "selections").mkdir(exist_ok=True)
        self.path = self.dir / "results.jsonl"
        self.err_path = self.dir / "errors.jsonl"
        self.done = self._load_done()

    def _load_done(self) -> set:
        done = set()
        if self.path.exists():
            with open(self.path) as fh:
                for line in fh:
                    try:
                        row = json.loads(line)
                        done.add(run_key(**row))
                    except (json.JSONDecodeError, KeyError):
                        continue  # partial line from an interrupted write
        return done

    def is_done(self, **kw) -> bool:
        return run_key(**kw) in self.done

    def _append(self, path: Path, row: dict):
        with open(path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def add(self, row: dict):
        self._append(self.path, row)
        self.done.add(run_key(**row))

    def add_error(self, row: dict):
        self._append(self.err_path, row)

    # ------------------------------------------------ selection cache
    def _sel_path(self, dataset, mode, seed, selector, budget) -> Path:
        return self.dir / "selections" / f"{dataset}__{mode}__s{seed}__{selector}__{budget}.npy"

    def load_selection(self, *key):
        p = self._sel_path(*key)
        return np.load(p) if p.exists() else None

    def save_diag(self, diag: dict, *key):
        p = self._sel_path(*key).with_suffix(".json")
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(diag))
        os.replace(tmp, p)

    def load_diag(self, *key) -> dict:
        p = self._sel_path(*key).with_suffix(".json")
        return json.loads(p.read_text()) if p.exists() else {}

    def save_selection(self, idx: np.ndarray, *key):
        p = self._sel_path(*key)
        tmp = p.with_suffix(".tmp.npy")
        np.save(tmp, idx)
        os.replace(tmp, p)
