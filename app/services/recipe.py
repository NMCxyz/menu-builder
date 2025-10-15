"""Recipe service."""
import pandas as pd
from typing import Dict
from app.config import INGREDIENTS_FILE, RECIPES_FILE
from app.models import RecipeCreate


class RecipeService:
    def __init__(self):
        self.ingredients_df = pd.read_csv(INGREDIENTS_FILE)
        self.recipes_df = pd.read_csv(RECIPES_FILE)
        self.next_recipe_id = self.recipes_df['recipe_id'].max() + 1 if len(self.recipes_df) > 0 else 1
    
    def create_recipe(self, recipe: RecipeCreate) -> Dict:
        recipe_id = self.next_recipe_id
        self.next_recipe_id += 1
        
        ingredients_data = []
        total_cost = 0.0
        total_nutrition = {
            'energy': 0.0, 'carb': 0.0, 'protein': 0.0,
            'fat': 0.0, 'sugar': 0.0, 'fiber': 0.0, 'water': 0.0
        }
        
        for recipe_ing in recipe.ingredients:
            from app.utils.preprocess import parse_ingredient_id
            ing_id = parse_ingredient_id(recipe_ing.ingredient_id)
            ing_row = self.ingredients_df[
                self.ingredients_df['id'] == ing_id
            ].iloc[0]
            
            quantity = recipe_ing.quantity_in_grams
            cost = ing_row['cost_per_gram'] * quantity
            total_cost += cost
            
            for nutrient in total_nutrition.keys():
                total_nutrition[nutrient] += ing_row[nutrient] * quantity / 100.0
            
            ingredients_data.append({
                'ingredient_id': ing_id,
                'ingredient_name': ing_row['ingredient_name'],
                'quantity_in_grams': quantity,
                'cost': round(cost, 2)
            })
        
        return {
            'recipe_id': recipe_id,
            'recipe_name': recipe.recipe_name,
            'ingredients': ingredients_data,
            'total_cost': round(total_cost, 2),
            'total_nutrition': {k: round(v, 2) for k, v in total_nutrition.items()},
            'recipe_type': recipe.recipe_type,
            'cuisine': recipe.cuisine
        }
    
    def get_recipe(self, recipe_id: int) -> Dict:
        recipe_rows = self.recipes_df[self.recipes_df['recipe_id'] == recipe_id]
        
        if len(recipe_rows) == 0:
            raise ValueError(f"Recipe {recipe_id} not found")
        
        recipe_name = recipe_rows.iloc[0]['recipe_name']
        recipe_type = recipe_rows.iloc[0]['recipe_type']
        cuisine = recipe_rows.iloc[0]['cuisine']
        
        ingredients_data = []
        total_cost = 0.0
        total_nutrition = {
            'energy': 0.0, 'carb': 0.0, 'protein': 0.0,
            'fat': 0.0, 'sugar': 0.0, 'fiber': 0.0, 'water': 0.0
        }
        
        for _, row in recipe_rows.iterrows():
            ing_id = f"ing_{int(row['ingredient_id']):03d}"
            ing_row = self.ingredients_df[
                self.ingredients_df['id'] == ing_id
            ].iloc[0]
            
            quantity = row['quantity_in_grams']
            cost = ing_row['cost_per_gram'] * quantity
            total_cost += cost
            
            for nutrient in total_nutrition.keys():
                total_nutrition[nutrient] += ing_row[nutrient] * quantity / 100.0
            
            ingredients_data.append({
                'ingredient_id': ing_id,
                'ingredient_name': row['ingredient_name'],
                'quantity_in_grams': quantity,
                'cost': round(cost, 2)
            })
        
        return {
            'recipe_id': recipe_id,
            'recipe_name': recipe_name,
            'ingredients': ingredients_data,
            'total_cost': round(total_cost, 2),
            'total_nutrition': {k: round(v, 2) for k, v in total_nutrition.items()},
            'recipe_type': recipe_type,
            'cuisine': cuisine
        }

