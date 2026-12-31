# WeightSmith

The fault generator and the harness the rest of this repo runs on.

- `ds/classes/`: one file per fault type. Each plants the fault and holds a reference solution.
- `ds/core/`: sandbox (one `run_python` tool), hidden tests, pass rule, GPU sharing, and the test data (`*.json`).
- `ds/CONTRACT.md`: the interface between the two.

The scripts expect it at `~/weightsmith_qwen/ds` (copy `ds/` there) with a Python environment at `~/weightsmith_qwen/env`,
and `bubblewrap` installed. Copied from the 23 Dec 2026 production machine. Not re-run since it was added here.

The hidden tests and reference solutions are in this folder, so a model trained on this repository has seen them.
