"""Pydantic models for API."""
from typing import List, Optional
from pydantic import BaseModel, Field


class RecipeIngredient(BaseModel):
    ingredient_id: str
    quantity_in_grams: float = Field(gt=0)


class RecipeCreate(BaseModel):
    recipe_name: str
    ingredients: List[RecipeIngredient]
    recipe_type: Optional[str] = None
    cuisine: Optional[str] = None


class Nutrition(BaseModel):
    energy: float
    carb: float
    protein: float
    fat: float
    sugar: float
    fiber: float
    water: float


class RecipeResponse(BaseModel):
    recipe_id: int
    recipe_name: str
    ingredients: List[dict]
    total_cost: float
    total_nutrition: Nutrition
    recipe_type: Optional[str] = None
    cuisine: Optional[str] = None


class SubstituteResponse(BaseModel):
    id: str
    name: str
    supplier_name: str
    similarity: float
    reason: str
    cost_per_gram: float
    nutrition: Nutrition


class SubstitutesResponse(BaseModel):
    ingredient_id: str
    ingredient_name: str
    substitutes: List[SubstituteResponse]

