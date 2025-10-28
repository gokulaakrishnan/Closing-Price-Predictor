import sys
from pathlib import Path

# Ensure the project package is importable when tests are executed without installation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recipe_recommender.data import load_default_recipes
from recipe_recommender.engine import RecipeRecommender


def test_recommend_returns_ranked_results():
    recommender = RecipeRecommender(load_default_recipes())

    matches = recommender.recommend(["garlic", "tomato", "pasta"], limit=2)

    assert matches, "Expected at least one match"
    assert matches[0].recipe.name == "Creamy Tomato Pasta"
    assert matches[0].missing_ingredients
    assert matches[0].score >= matches[-1].score


def test_recommend_handles_empty_input():
    recommender = RecipeRecommender(load_default_recipes())

    matches = recommender.recommend([], limit=3)

    assert matches == []


def test_recommend_ignores_whitespace_only_entries():
    recommender = RecipeRecommender(load_default_recipes())

    matches = recommender.recommend(["  ", "\t"], limit=3)

    assert matches == []
