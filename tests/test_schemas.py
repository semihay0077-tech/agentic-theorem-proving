"""Records produced by the code contain every field required by the JSON schemas (no jsonschema dependency)."""
import json
import unittest

from tests.helpers import ROOT, tmpdir
from tests.test_datasets import MockRepl, SEL, _problems

from atp.datasets import audit, splits
from atp.eventlog import JsonlCheckpoint


def required(name):
    return set(json.loads((ROOT / "schemas" / name).read_text(encoding="utf-8"))["required"])


class TestSchemas(unittest.TestCase):
    def test_problem_record(self):
        p = _problems(tmpdir())[0].to_dict()
        self.assertTrue(required("problem_record.schema.json") <= set(p))

    def test_audit_record(self):
        d = tmpdir()
        ck = JsonlCheckpoint(d / "a.jsonl", key_field="key")
        audit.audit_statements(_problems(d)[:1], MockRepl(), ck, "E1")
        line = json.loads((d / "a.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertTrue(required("audit_record.schema.json") <= set(line))

    def test_split_manifest_core(self):
        ps = _problems(tmpdir())
        r = splits.build_splits(ps, {p.problem_id for p in ps}, {}, SEL)
        core = required("split_manifest.schema.json") - {"excluded", "env_key", "config_hash_selection",
                                                         "dataset_fingerprint", "status"}
        self.assertTrue(core <= set(r))   # remaining fields are added by pipeline.step_splits (dry-run test)


if __name__ == "__main__":
    unittest.main()
