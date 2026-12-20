# Provenance

`frozen_files.sha256` lists the SHA-256 of every file copied unchanged from the research code (73 files: `src/atp/`,
`configs/`, `lean/`, `schemas/` and the two final-analysis scripts in `src/atp_repro/stage9/`) with its original path.
`tests/test_repository.py` checks them on every test run. These files must not be edited: the agent-code fingerprint
enters every run key, and the package fingerprint (`src/atp`, `configs`, `lean`) binds the status records of the
benchmark-preparation phase.

The final implementation was identified by comparing the project tree with every file version embedded in the patch
and launcher scripts used during the study; all final versions match. Superseded development material (historical
notebooks, patch and launcher scripts, interim reports) is not part of this repository and is kept in the project
archive.

Some frozen files contain comments and identifiers from development, for example references to numbered patches
("hotfix 1") or to working documents that are not included here, and the hashing salts `DSAI582-ATP-2026-…`. They are
left unchanged on purpose. Editing a frozen file would change the fingerprints recorded in every run key, and the
salts determine the hash-based selection of problems.
