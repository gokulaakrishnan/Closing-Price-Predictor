"""Command line interface for the recipe recommender."""

from __future__ import annotations

import argparse
import json
from typing import List

from .data import load_default_recipes
from .engine import RecipeRecommender


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Suggest recipes based on ingredients on hand.")
    parser.add_argument(
        "ingredients",
        nargs="+",
        help="List of ingredients to search for. Separate each ingredient with a space.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of recipes to return (default: 5).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON instead of human-readable text.",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    recommender = RecipeRecommender(load_default_recipes())
    matches = recommender.recommend(args.ingredients, limit=args.limit)

    if args.json:
        payload = [
            {
                "name": match.recipe.name,
                "score": match.score,
                "missing_ingredients": match.missing_ingredients,
                "instructions": match.recipe.instructions,
                "tags": sorted(match.recipe.tags),
            }
            for match in matches
        ]
        print(json.dumps(payload, indent=2))
        return 0

    if not matches:
        print("No recipes found. Try adding more ingredients or checking your spelling.")
        return 0

    for match in matches:
        missing = ", ".join(match.missing_ingredients) if match.missing_ingredients else "none"
        tags = ", ".join(sorted(match.recipe.tags)) or "none"
        print(f"{match.recipe.name} (score: {match.score:.2f})")
        print(f"  Missing ingredients: {missing}")
        print(f"  Tags: {tags}")
        print(f"  Instructions: {match.recipe.instructions}\n")

    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
