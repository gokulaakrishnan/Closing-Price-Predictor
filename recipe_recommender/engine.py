"""Core recipe matching logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

from .data import Recipe


@dataclass
class MatchResult:
    """Container that includes match score and recipe metadata."""

    recipe: Recipe
    score: float
    missing_ingredients: List[str]

    def to_dict(self) -> dict:
        """Convert the result into a serialisable representation."""

        return {
            "recipe": self.recipe.name,
            "score": self.score,
            "missing_ingredients": self.missing_ingredients,
        }


class RecipeRecommender:
    """Match user-provided ingredients to the recipe catalog."""

    def __init__(self, recipes: Sequence[Recipe]):
        if not recipes:
            raise ValueError("recipes cannot be empty")
        self._recipes = list(recipes)

    def recommend(self, ingredients: Iterable[str], *, limit: int = 5) -> List[MatchResult]:
        """Return up to ``limit`` recipes ranked by ingredient coverage.

        The algorithm is intentionally simple: it computes a Jaccard similarity
        score between the provided ingredients and each recipe, and includes
        items where at least one ingredient matches. This leaves ample room for
        future enhancements such as weighted scoring, substitution handling, or
        dietary filters.
        """

        normalized = {ingredient.strip().lower() for ingredient in ingredients if ingredient.strip()}
        if not normalized:
            return []

        results: List[MatchResult] = []
        for recipe in self._recipes:
            overlap = normalized & recipe.ingredients
            if not overlap:
                continue
            union = normalized | recipe.ingredients
            score = len(overlap) / len(union)
            missing = sorted(recipe.ingredients - overlap)
            results.append(MatchResult(recipe=recipe, score=score, missing_ingredients=list(missing)))

        results.sort(key=lambda result: result.score, reverse=True)
        return results[:limit]


__all__ = ["RecipeRecommender", "MatchResult"]
