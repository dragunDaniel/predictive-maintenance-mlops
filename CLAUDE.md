# CLAUDE.md

Strict working rules for this repository. They apply to every phase, every contributor and every AI session.

## Rules

1. **Production code is modular and lives in `src/pdm/`.** Notebooks are for exploration and never contain production logic. Files in `scripts/` are thin command-line entry points over the package.
2. **No task is closed without data validation and unit tests.** Both run with `pytest`, and the suite must pass before any task is reported as done.
3. **Zero tolerance for temporal data leakage.** Never split time series at random. Never fit a transformation (scaler, encoder, imputer, feature selector) on data later than the training cutoff.
4. **Commits are small, atomic and follow [Conventional Commits](https://www.conventionalcommits.org/).** Examples: `feat(data): add raw data audit`, `docs: record split strategy`.
5. **Never start the next phase without explicit approval from the project owner.** The current status is in [README.md](README.md#status).
6. **Never fabricate data.** No synthetic, fictitious or placeholder records may stand in for the real dataset. If the real files cannot be obtained, stop and explain exactly why.
7. **Repository content is written in clear technical English:** code, docstrings, file names, documentation, reports and commit messages. Conversation with the project owner is in Spanish.

## Commands

Run them inside the project's virtual environment.

```bash
python -m pip install -e ".[dev]"   # install the package and the development tools
python scripts/download_data.py     # fetch the raw files, or verify the ones already present
python scripts/audit_raw_data.py    # rebuild docs/01_raw_data_audit.md
python scripts/build_dataset.py     # rebuild the model tables in data/processed/
python scripts/evaluate_baseline.py # score the rules that a model has to beat
python scripts/analyze_windows.py   # reproduce the figures of ADR 0003
python scripts/evaluate_model.py    # score the main model against the error rule
python scripts/compare_models.py    # reproduce the comparison of ADR 0004
python scripts/final_comparison.py  # score the test months, never to choose or tune a model
python scripts/train_model.py       # save the main model to models/
python scripts/serve_model.py       # serve the saved model on this computer
docker build -t pdm-api .           # put the API and the saved model in an image
python -m pytest                    # data validation and unit tests
python -m ruff check .              # lint
python -m ruff format .             # format
```

## Reference

- `docs/01_raw_data_audit.md`: what the raw data contains and the leakage risks the ETL has to resolve.
- `docs/adr/`: Architecture Decision Records.
- `data/raw/`: read-only input. `manifest.json` pins the SHA-256 of every file.
