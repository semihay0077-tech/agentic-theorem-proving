# Contributing

This repository is the reproducibility package of a completed study. Contributions are welcome where they do not
change the scientific record.

* **Do not modify** the files listed in `provenance/frozen_files.sha256` (`src/atp/`, `configs/`, `lean/`, `schemas/`,
  `src/atp_repro/stage9/`). They are the code that produced the results; editing them changes the run keys and breaks
  the equivalence tests. Fixes or extensions belong in new modules (for example under `src/atp_repro/`) or in a fork
  with new run keys and clearly separate results.
* Run the CPU tests before a pull request: `python -m unittest discover -s tests -t .` (or `pytest`).
* New experiments must use new output folders and must not be mixed with the published records.
* Report problems with reproduction through the issue tracker, with the command, the full output and your platform.
