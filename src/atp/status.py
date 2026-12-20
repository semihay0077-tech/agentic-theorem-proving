"""Stage 2 step status tracking and fail-fast prerequisites.

Overall status values:
  READY FOR EXECUTION    nothing run yet (for the current package)
  EXECUTION IN PROGRESS  some mandatory steps not yet OK, none failed
  BLOCKED                a mandatory step FAILED
  PENDING MANUAL REVIEW  every mandatory step OK except review steps awaiting a human decision
  VALIDATED              every mandatory automated step OK (final acceptance still requires inspection of the
                         results bundle; see docs/STAGE2_VALIDATION_REPORT.md)
Step records are bound to the package fingerprint; records from an older package count as NOT_RUN.
"""
from __future__ import annotations

import datetime as _dt
import traceback
from pathlib import Path
from typing import Callable

from .integrity import atomic_write_json, read_json

NOT_RUN, IN_PROGRESS, OK, FAILED, PENDING_REVIEW = "NOT_RUN", "IN_PROGRESS", "OK", "FAILED", "PENDING_REVIEW"

MANDATORY = ["environment", "lean_setup", "lean_smoke", "acquire", "parse_compare", "audit", "duplicates",
             "extract", "index", "leakage", "supplementary_audit", "provisional_splits", "freeze_splits", "cpu_tests"]


class BlockedError(RuntimeError):
    """A prerequisite step is not OK; dependent work must not run."""


class StatusTracker:
    def __init__(self, path: str | Path, package_fp: str):
        self.path = Path(path)
        self.package_fp = package_fp

    def _load(self) -> dict:
        if self.path.exists():
            try:
                return read_json(self.path)
            except Exception:  # noqa: BLE001 - unreadable status file counts as empty
                return {"steps": {}}
        return {"steps": {}}

    def steps(self) -> dict:
        data = self._load()["steps"]
        return {k: v for k, v in data.items() if v.get("package_fp") == self.package_fp}

    def get(self, step: str) -> str:
        return self.steps().get(step, {}).get("state", NOT_RUN)

    def set(self, step: str, state: str, detail: str | None = None) -> None:
        data = self._load()
        data.setdefault("steps", {})[step] = {"state": state, "detail": detail, "package_fp": self.package_fp,
                                              "utc": _dt.datetime.utcnow().isoformat() + "Z"}
        data["overall"] = self.overall(data["steps"])
        atomic_write_json(self.path, data)

    def overall(self, raw_steps: dict | None = None) -> str:
        st = {k: v for k, v in (raw_steps if raw_steps is not None else self._load()["steps"]).items()
              if v.get("package_fp") == self.package_fp}
        states = [st.get(s, {}).get("state", NOT_RUN) for s in MANDATORY]
        if any(s == FAILED for s in states):
            return "BLOCKED"
        if all(s == NOT_RUN for s in states):
            return "READY FOR EXECUTION"
        if all(s == OK for s in states):
            return "VALIDATED"
        if all(s in (OK, PENDING_REVIEW) for s in states):
            return "PENDING MANUAL REVIEW"
        return "EXECUTION IN PROGRESS"

    def require(self, *steps: str) -> None:
        missing = {s: self.get(s) for s in steps if self.get(s) != OK}
        if missing:
            raise BlockedError("Prerequisite step(s) not completed successfully: "
                               + ", ".join(f"{k}={v}" for k, v in missing.items())
                               + ". Run (or fix) those sections first; this section was not executed.")

    def run(self, step: str, fn: Callable[[], object], requires: tuple[str, ...] = ()):
        """Run `fn` after checking prerequisites. `fn` may return a dict with key "_step_state"
        (IN_PROGRESS or PENDING_REVIEW) to report a non-final outcome; exceptions mark the step FAILED and
        are re-raised so that 'Run all' stops."""
        self.require(*requires)
        self.set(step, IN_PROGRESS)
        try:
            result = fn()
        except BaseException as exc:
            self.set(step, FAILED, f"{type(exc).__name__}: {exc}"[:4000] + "\n" + traceback.format_exc()[-2000:])
            raise
        state = result.get("_step_state", OK) if isinstance(result, dict) else OK
        self.set(step, state, result.get("_step_detail") if isinstance(result, dict) else None)
        return result
