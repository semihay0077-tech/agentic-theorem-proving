"""Synthetic fixtures for CPU tests. These records are invented test data, clearly not benchmark content."""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Tests must never see the real project folders of a running notebook.
for _v in ("ATP_DRIVE_ROOT", "ATP_LOCAL_ROOT"):
    os.environ.pop(_v, None)

HEADER = "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n"


def tmpdir():
    return Path(tempfile.mkdtemp(prefix="atp_test_"))


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def synthetic_minif2f(n_valid=30, n_test=40):
    cats = ["mathd_algebra", "mathd_numbertheory", "amc12a", "aime", "imo", "induction"]
    rows = []
    for split, n in (("valid", n_valid), ("test", n_test)):
        for i in range(n):
            name = f"{cats[i % len(cats)]}_synth_{split}_{i}"
            rows.append({"name": name, "split": split, "informal_prefix": "",
                         "formal_statement": f"theorem {name} (x : ℕ) (h₀ : x = {i + 1}) : x + {i} = {2 * i + 1} := by",
                         "goal": "", "header": HEADER})
    return rows


def synthetic_putnam(train=6, test=5):
    rows, tr, te = [], [], []
    for i in range(train + test):
        name = f"putnam_{1990 + i}_a{i % 6 + 1}"
        (tr if i < train else te).append(name)
        rows.append({"name": name, "formal_statement": f"theorem {name} : ∀ n : ℕ, n + {i} ≥ {i} :=\nby\n",
                     "split": "test", "lean4_code": "", "problem_id": name, "informal_prefix": "",
                     "informal_solution": "null", "tags": ["algebra"], "informal_statement": "null"})
    split_txt = (f"Seed: 42\nTotal problems: {train + test}\n\nTrain ({train} problems):\n"
                 + "".join(f"  {n}\n" for n in tr) + f"\nTest ({test} problems):\n" + "".join(f"  {n}\n" for n in te))
    return rows, split_txt
