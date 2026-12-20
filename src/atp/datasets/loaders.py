"""Parsers for the pinned benchmark files into a common Problem record (statements kept verbatim)."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..integrity import sha256_bytes

THEOREM_RX = re.compile(r"^\s*theorem\s+([^\s(:]+)", re.M)


class ParseError(ValueError):
    pass


@dataclass
class Problem:
    problem_id: str            # "<dataset>/<name>"
    dataset: str               # "minif2f" | "putnambench"
    name: str                  # theorem identifier as in the source
    source_key: str            # key in configs/datasets.yaml
    source_split: str          # "valid" | "test" (miniF2F) | "train" | "test" (Rognvaldsson et al. partition)
    header: str                # imports/options preceding the statement
    header_origin: str         # "record" | "config"
    formal_statement: str      # verbatim, ends with ":= by" (or ":=\nby")
    statement_sha256: str
    category: str
    extra: dict = field(default_factory=dict)

    def audit_code(self) -> str:
        """Statement + placeholder, used ONLY to test elaboration. Never a proof."""
        return self.formal_statement.rstrip() + "\n  sorry"

    def to_dict(self) -> dict:
        return asdict(self)


def minif2f_category(name: str) -> str:
    for prefix, cat in (("mathd_algebra", "mathd_algebra"), ("mathd_numbertheory", "mathd_numbertheory"),
                        ("amc", "amc"), ("aime", "aime"), ("imo", "imo"), ("induction", "induction"),
                        ("algebra", "algebra_misc"), ("numbertheory", "numbertheory_misc")):
        if name.startswith(prefix):
            return cat
    return "other"


def putnam_category(name: str) -> str:
    m = re.match(r"putnam_(\d{4})_", name)
    return f"decade_{m.group(1)[:3]}0s" if m else "other"


def _read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ParseError(f"{path}:{i}: invalid JSON ({exc})") from exc
    return rows


def _require(row: dict, fields: list[str], where: str) -> None:
    missing = [f for f in fields if f not in row]
    if missing:
        raise ParseError(f"{where}: missing fields {missing}")


def _check_statement(stmt: str, name: str, where: str) -> None:
    m = THEOREM_RX.search(stmt)
    if not m:
        raise ParseError(f"{where}: formal_statement does not contain a theorem declaration")
    if m.group(1) != name:
        raise ParseError(f"{where}: theorem name {m.group(1)!r} differs from record name {name!r}")
    if "sorry" in stmt:
        raise ParseError(f"{where}: formal_statement unexpectedly contains 'sorry'")


def load_minif2f_deepseek(path: str | Path, source_key: str = "minif2f_deepseek") -> list[Problem]:
    out = []
    for i, row in enumerate(_read_jsonl(path), 1):
        where = f"{path}:{i}"
        _require(row, ["name", "split", "formal_statement", "header"], where)
        if row["split"] not in ("valid", "test"):
            raise ParseError(f"{where}: unexpected split {row['split']!r}")
        _check_statement(row["formal_statement"], row["name"], where)
        stmt = row["formal_statement"]
        out.append(Problem(problem_id=f"minif2f/{row['name']}", dataset="minif2f", name=row["name"],
                           source_key=source_key, source_split=row["split"], header=row["header"],
                           header_origin="record", formal_statement=stmt,
                           statement_sha256=sha256_bytes(stmt.encode("utf-8")),
                           category=minif2f_category(row["name"]),
                           extra={"informal_prefix": row.get("informal_prefix"), "goal": row.get("goal")}))
    names = [p.name for p in out]
    if len(names) != len(set(names)):
        raise ParseError(f"{path}: duplicate theorem names")
    return out


def parse_putnam_split(path: str | Path) -> dict[str, str]:
    """Parse the 'Train (42 problems):' / 'Test (43 problems):' text file into {name: 'train'|'test'}."""
    mapping: dict[str, str] = {}
    section = None
    declared: dict[str, int] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            m = re.match(r"^(Train|Test)\s*\((\d+)\s+problems\):", line)
            if m:
                section = m.group(1).lower()
                declared[section] = int(m.group(2))
                continue
            if not line or line.startswith(("Seed:", "Total problems:")):
                continue
            if section is None:
                raise ParseError(f"{path}: entry {line!r} before any section header")
            if line in mapping:
                raise ParseError(f"{path}: {line} listed twice")
            mapping[line] = section
    for sec, n in declared.items():
        got = sum(1 for v in mapping.values() if v == sec)
        if got != n:
            raise ParseError(f"{path}: section {sec} declares {n} problems but lists {got}")
    return mapping


def load_putnam_rewrite(path: str | Path, split_map: dict[str, str], header: str,
                        source_key: str = "putnam_rewrite") -> list[Problem]:
    out = []
    for i, row in enumerate(_read_jsonl(path), 1):
        where = f"{path}:{i}"
        _require(row, ["name", "formal_statement"], where)
        _check_statement(row["formal_statement"], row["name"], where)
        if row["name"] not in split_map:
            raise ParseError(f"{where}: {row['name']} not present in the train/test split file")
        stmt = row["formal_statement"]
        out.append(Problem(problem_id=f"putnambench/{row['name']}", dataset="putnambench", name=row["name"],
                           source_key=source_key, source_split=split_map[row["name"]], header=header,
                           header_origin="config", formal_statement=stmt,
                           statement_sha256=sha256_bytes(stmt.encode("utf-8")),
                           category=putnam_category(row["name"]),
                           extra={"tags": row.get("tags"), "record_split_field": row.get("split")}))
    missing = set(split_map) - {p.name for p in out}
    if missing:
        raise ParseError(f"{path}: split file lists problems absent from the JSONL: {sorted(missing)}")
    return out


def strip_header(code: str) -> str:
    """Return the text from the first `theorem` keyword on (used for cross-source comparisons)."""
    m = THEOREM_RX.search(code)
    return code[m.start():].lstrip() if m else code


def load_minif2f_goedel(path: str | Path) -> dict[str, str]:
    """Goedel-Prover-V2 copy (cross-check only): {name: statement without header}."""
    out = {}
    for row in _read_jsonl(path):
        out[row["name"]] = strip_header(row["formal_statement"])
    return out
