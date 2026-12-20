# Licensing

**Status.** The MIT License (`LICENSE`, copyright Semih Ay) is **proposed** for the original implementation of this
project. It is **subject to final author and rights-holder approval**: check whether a university, employer or funding
rule gives anyone else rights in the code before publishing it under this licence.

**Why MIT.** It is permissive, short, widely used for research code, and compatible with the Apache-2.0 and MIT
components that the code uses or downloads. Apache-2.0 would be an equally suitable choice if an explicit patent grant
is wanted.

**What the licence covers (original implementation).** Code, configuration, tests, notebooks and documentation written
for this project, and the derived result files in `results/` and `benchmarks/` (identifiers, statement hashes,
per-episode outcomes, statistics, figures).

**What it does not cover (third-party materials).** The model, Lean, Mathlib, the REPL, vLLM and the benchmarks keep
their own licences and terms; they are not redistributed here (`THIRD_PARTY_NOTICES.md`). Points that need attention
before any further distribution:
* The Lean REPL fork states no licence (the upstream REPL is Apache-2.0).
* The miniF2F and ProofNet copies come from the DeepSeek-Prover-V1.5 repository, whose code is MIT and whose model and
  "Complementary Material" are under the DeepSeek Model License; which one covers the dataset files is not stated.
* PutnamBench asks that proofs of its problems not be posted publicly; informal statements need MAA permission.
* The Goedel-Prover-V2 code repository states Apache-2.0 only in a README badge (no LICENSE file).

**Saved raw results.** The separate reproducibility archive contains benchmark files and model-generated proofs
(including PutnamBench proofs). It is not part of this repository and should not be deposited publicly without
resolving the points above.
