# Development guide

## Setup

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Alternatively install dependencies from `requirements.txt`.

## Verification

```powershell
python -m pytest
ruff check .
python -m linear_regression --no-plots
```

## Conventions

- Keep numerical operations in `optimization.py`; keep plotting and CLI concerns separate.
- Validate public inputs at module boundaries.
- Add deterministic tests for mathematical behavior and edge cases.
- Avoid import-time training, file writes, and figure creation.
- Update API and architecture documentation when public behavior changes.

## Dataset attribution

The bundled CSV contains King County housing records, commonly distributed as the King County House Sales dataset. Preserve its provenance and applicable license/attribution when redistributing it. Do not present the dataset as newly collected or owned by this project.
