# Contributing

Thanks for helping improve OpenRouter Enhanced!

## Reporting issues

Use the issue templates. Include your integration and Home Assistant versions, the model used, and relevant logs. Never post your API key.

## Development setup

The project targets Python 3.13.

```sh
pip install ".[test]" ruff
ruff check custom_components/
pytest tests/
```

Both commands must pass before you open a pull request (CI runs them).

## Guidelines

- Keep changes focused; open an issue first for large features.
- Add or update tests for behavior you change. Tests stub Home Assistant, so keep pure helpers (e.g. `routing.py`) independent of it.
- Put user-facing text in `strings.json` and `translations/en.json`, and use the constants in `const.py` for config keys.
- Shared model behavior belongs in `entity.py`; platform-specific behavior in `conversation.py` or `ai_task.py`.
- Update `README.md` when behavior or options change.
- Versions are bumped by maintainers; if you do change one, update both `manifest.json` and `pyproject.toml`.

See [`AGENTS.md`](AGENTS.md) for an architecture overview.
