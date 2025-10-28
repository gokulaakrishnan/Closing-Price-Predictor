"""Static recipe dataset used for prototyping.

In a production system this module would be replaced with a database layer or
API client that sources recipes from an external provider.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Iterable, List


@dataclass(frozen=True)
class Recipe:
    """Representation of a recipe and its metadata."""

    name: str
    ingredients: FrozenSet[str]
    instructions: str
    tags: FrozenSet[str]

    @classmethod
    def from_dict(cls, data: dict) -> "Recipe":
        """Create a :class:`Recipe` from a mapping.

        Parameters
        ----------
        data:
            Mapping with ``name``, ``ingredients`` and ``instructions`` keys. The
            optional ``tags`` key is used to populate high-level recipe
            categories such as cuisine or dietary restrictions.
        """

        return cls(
            name=data["name"],
            ingredients=frozenset(ingredient.lower() for ingredient in data["ingredients"]),
            instructions=data["instructions"],
            tags=frozenset(tag.lower() for tag in data.get("tags", [])),
        )


def load_default_recipes() -> List[Recipe]:
    """Return the bundled recipe catalog.

    The dataset intentionally stays small so that the matching logic can be
    developed without relying on external APIs. Each recipe uses lowercase
    ingredient names to simplify comparisons.
    """

    catalog: Iterable[dict] = [
        {
            "name": "Hearty Vegetable Stir Fry",
            "ingredients": [
                "broccoli",
                "carrot",
                "bell pepper",
                "soy sauce",
                "garlic",
                "ginger",
                "rice",
            ],
            "instructions": "Stir fry vegetables in sesame oil, add aromatics, then sauce and serve over rice.",
            "tags": ["vegetarian", "quick"],
        },
        {
            "name": "Creamy Tomato Pasta",
            "ingredients": [
                "pasta",
                "tomato",
                "garlic",
                "onion",
                "cream",
                "parmesan",
                "basil",
            ],
            "instructions": "Simmer tomatoes with aromatics, add cream, toss with cooked pasta, top with basil.",
            "tags": ["comfort", "vegetarian"],
        },
        {
            "name": "Chickpea Salad Wrap",
            "ingredients": [
                "chickpeas",
                "lettuce",
                "cucumber",
                "tomato",
                "lemon",
                "olive oil",
                "wrap",
            ],
            "instructions": "Mash chickpeas with dressing, toss with vegetables, wrap tightly and serve.",
            "tags": ["vegan", "no-cook"],
        },
        {
            "name": "Spiced Lentil Soup",
            "ingredients": [
                "lentils",
                "carrot",
                "celery",
                "onion",
                "vegetable broth",
                "cumin",
                "turmeric",
            ],
            "instructions": "Sauté aromatics, simmer with lentils and spices until tender.",
            "tags": ["vegan", "gluten-free"],
        },
        {
            "name": "Garlic Herb Roast Chicken",
            "ingredients": [
                "chicken",
                "garlic",
                "rosemary",
                "thyme",
                "lemon",
                "olive oil",
                "potatoes",
            ],
            "instructions": "Rub chicken with herbs and garlic, roast with potatoes and finish with lemon.",
            "tags": ["protein", "dinner"],
        },
    ]

    return [Recipe.from_dict(recipe) for recipe in catalog]
