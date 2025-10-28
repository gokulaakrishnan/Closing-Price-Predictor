# Recipe Recommender Prototype

This repository contains a small prototype for a recipe recommendation engine.
Users provide a list of ingredients, and the command line interface suggests
matching recipes from the bundled catalog.

## Getting Started

The project targets Python 3.10+. Create a virtual environment if desired; the
core application works without external dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
```

## Usage

Run the CLI by passing ingredients as positional arguments. Optional arguments
allow changing the result limit or requesting JSON output.

```bash
python -m recipe_recommender.cli garlic tomato pasta --limit 3
```

To obtain structured JSON for integration tests or downstream services:

```bash
python -m recipe_recommender.cli garlic tomato --json
```

## Development

Unit tests are powered by `pytest`.

```bash
pip install -r requirements-dev.txt
pytest
```

The data model and matching logic are intentionally minimal so that the project
can serve as a starting point for a more sophisticated recipe application.
