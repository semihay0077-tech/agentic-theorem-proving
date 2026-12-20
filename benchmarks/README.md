# Benchmarks

| File | Content |
|---|---|
| `manifests/evaluation_set_528.csv` | the 528 evaluated problems in the order used by the analysis: set (`original_143` / `new_385`), problem id, dataset, name, source key and split, header origin, category, SHA-256 of the statement |
| `manifests/evaluation_set_528.meta.json` | counts, manifest fingerprints, extension rules R0–R6, source revisions and file hashes |
| `splits/splits_frozen.json` | the frozen development (286), pilot (40) and test (143) problem ids, review decisions, exclusions and header overrides; fingerprint `03ac89af0b4fef1a…` |

No statement, header or proof text is redistributed. To rebuild the problem texts, run `scripts/prepare_datasets.py`
(original benchmark sources) and `scripts/prepare_extension.py` (ProofNet, MathOlympiadBench), which download the pinned
revisions, verify their SHA-256 and apply the documented rules; then compare each statement's SHA-256 with the
manifest. Sources, licences and rules: `docs/datasets.md`.
