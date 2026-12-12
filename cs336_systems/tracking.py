"""
Experiment tracking: one directory per run, plain JSON files (same layout as assignment1).

    runs/<run_name>/
        config.json      every setting, git commit, group, device name, start time
        metrics.jsonl    one JSON object per log call (e.g. one per benchmark step)
        summary.json     final results (e.g. mean/std step time), end time
"""

import datetime
import json
import pathlib
import subprocess
import time
from typing import Any


def git_info() -> dict[str, Any]:
    """Current commit and whether the working tree has uncommitted changes (None outside a repo)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _write_json(path: pathlib.Path, obj: dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


class RunLogger:
    """Writes config.json, appends metrics.jsonl and writes summary.json for one run."""

    def __init__(self, run_dir: str | pathlib.Path, config: dict[str, Any]) -> None:
        self.run_dir = pathlib.Path(run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.config_path = self.run_dir / "config.json"
        self.summary_path = self.run_dir / "summary.json"
        self.run_name = self.run_dir.name

        if self.metrics_path.exists():
            raise FileExistsError(f"{self.run_dir} already has metrics; pick another --run-name or delete it")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.config = {"run_name": self.run_name, **config, **git_info(), "start_time": _now()}
        _write_json(self.config_path, self.config)

        self._start = time.perf_counter()
        self._file = open(self.metrics_path, "a", buffering=1)  # line-buffered: survives crashes

    def elapsed(self) -> float:
        """Seconds since the run started."""
        return time.perf_counter() - self._start

    def log(self, metrics: dict[str, Any]) -> None:
        """Append one record; wall-clock seconds are added if missing."""
        record = {"wallclock_s": round(self.elapsed(), 3), **metrics}
        self._file.write(json.dumps(record, default=str) + "\n")

    def finish(self, summary: dict[str, Any]) -> None:
        """Write summary.json and close the metrics file."""
        _write_json(self.summary_path, {"run_name": self.run_name, **summary, "end_time": _now()})
        self._file.close()
