"""Application configuration."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "sample-data"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", BASE_DIR / "artifacts"))

INGREDIENTS_FILE = DATA_DIR / "ingredients.csv"
RECIPES_FILE = DATA_DIR / "recipes.csv"

NAME_CATEGORIES = [
    "yogurt", "chicken", "beef", "salmon", "beans", "lentils", "chickpeas",
    "rice", "quinoa", "flour", "oil", "spinach", "kale", "tomato", "pepper",
    "onion", "garlic", "ginger", "honey", "syrup", "cheese", "milk", "cream",
    "butter", "egg", "tofu", "tempeh", "pasta", "bread", "oats", "almond",
    "cashew", "peanut", "walnut", "seed", "berry", "apple", "banana", "orange",
    "lemon", "lime", "avocado", "coconut", "chocolate", "vanilla", "cinnamon",
    "basil", "oregano", "thyme", "rosemary", "cumin", "paprika", "pepper",
    "salt", "sugar", "vinegar", "sauce", "broth", "stock"
]

DIISH_WEIGHTS = {
    'W': 1.0,
    'S': 1.0,
    'D': 0.5,
    'P': 2.0
}

NUTRITIONAL_COLUMNS = ['energy', 'carb', 'protein', 'fat', 'sugar', 'fiber']

CATEGORY_COMPLEMENTARY = {
    ('protein', 'carbohydrate'): 0.8,
    ('carbohydrate', 'protein'): 0.8,
    ('same_category', 'same_category'): 0.3,
    ('different_category', 'different_category'): 0.5
}

