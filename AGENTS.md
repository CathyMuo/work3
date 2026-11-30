# Work 3 Development Rules

This repository (`https://github.com/CathyMuo/work3`) is the public code, protocol, and factory-handoff workspace for Work 3 (target venue: **ICML 2027**, pure method paper).

## 1. Source of Truth & Protocol Discipline

- Read `README.md`, `research/STATE.json`, and `research/DECISION_LOG.md` before changing research code or proposing experiments.
- Keep the current research status in `README.md` and `research/STATE.json` rather than duplicating mutable run state in this file.
- Every pilot or main experiment must have its frozen protocol (conditions, sample sizes, feasibility preconditions, and decision gates) committed under `research/protocols/` **before** any results are seen. Never adjust gates post-hoc after observing results.
- Keep Work 3 methodologically independent from earlier thesis projects (no copying prior methods as plugins; any reused utility code must record its origin commit).

## 2. Public / Private Boundary

- This repository is **public**. Never commit credentials, tokens, machine-local paths, models, corpora, indexes, raw private feedback, or experiment outputs (`configs/local.json`, `data/`, `models/`, `outputs/`, `feedback/`, etc. are ignored in `.gitignore`).
- Keep all paths configurable via CLI arguments, environment variables, or local config files.
- `third_party/` dependencies stay pinned and unmodified; repo-specific adaptations live in `work3/` or `scripts/`.

## 3. Development, Testing & Factory Handoff

- **Offline factory workflow**: Develop and unit-test locally (stdlib-only tests run with system `python3` when heavy GPU dependencies are absent); push verified commits to public `main`; the 4×H800 factory pulls over HTTPS and runs offline. Never require the factory to push, hold write credentials, or edit `research/DECISION_LOG.md` / `research/STATE.json`.
- **Unit test convention**:
  - Run tests with `python3 -m unittest discover -s tests -q` (or the target test pattern on the factory Python environment).
  - Import shared test helpers as `from test_x import ...`, never `from tests.x`.
- **4×H800 throughput defaults**: Default GPU launchers (including smoke tests) to all 4 GPUs with high-utilization batch settings unless a protocol explicitly specifies otherwise, and verify that bug fixes do not introduce hidden generation bottlenecks.
- **Complete handoff package**: Every experiment assigned to the factory must ship a runnable entry point under `scripts/` and a matching guide under `docs/factory/` specifying the exact commit, frozen conditions, command order, first command, expected counts, acceptance criteria, and return files. Verify the remote commit on public `main` before handing off.
- **No fabricated results**: Report factory executions as pending until real returned artifacts are inspected.

## 4. Board

- `bash scripts/run_board.sh` starts `python -m work3.board` (stdlib `http.server`, default `127.0.0.1:8766`) displaying research briefing (problem & motivation) and progress (overall + per-stage elapsed/remaining/ETA). Keep the board strictly read-only.
