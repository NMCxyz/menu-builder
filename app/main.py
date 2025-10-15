"""FastAPI application entry point."""
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import Optional

from app.models import RecipeCreate, RecipeResponse, SubstitutesResponse
from app.services.recipe import RecipeService
from app.services.substitution import SubstitutionService

app = FastAPI(
    title="Ingredient Substitution API",
    description="API for recipe cost/nutrition calculation and ingredient substitution suggestions",
    version="1.0.0"
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")

recipe_service = RecipeService()
substitution_service = SubstitutionService()


@app.get("/")
def root():
    return FileResponse("app/static/index.html")


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/recipes/", response_model=RecipeResponse)
def create_recipe(recipe: RecipeCreate):
    result = recipe_service.create_recipe(recipe)
    return result


@app.get("/recipes/{recipe_id}/", response_model=RecipeResponse)
def get_recipe(recipe_id: int):
    result = recipe_service.get_recipe(recipe_id)
    return result


@app.get("/ingredients/{ingredient_id}/substitutes/", response_model=SubstitutesResponse)
def get_substitutes(
    ingredient_id: str,
    top_k: int = Query(default=3, ge=1, le=5),
    restrict_cluster: bool = Query(default=True)
):
    from app.pipeline.load import PipelineLoader
    
    loader = PipelineLoader()
    
    if not loader.check_artifacts_exist():
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    
    loader.load()
    df = loader.get('df')
    
    from app.utils.preprocess import parse_ingredient_id
    parsed_id = parse_ingredient_id(ingredient_id)
    
    ingredient_row = df[df['id'] == parsed_id]
    
    if len(ingredient_row) == 0:
        raise HTTPException(status_code=404, detail=f"Ingredient {ingredient_id} not found")
    
    ingredient_name = ingredient_row.iloc[0]['ingredient_name']
    
    substitutes = substitution_service.find_substitutes(
        ingredient_id,
        top_k=top_k,
        restrict_cluster=restrict_cluster
    )
    
    return {
        'ingredient_id': parsed_id,
        'ingredient_name': ingredient_name,
        'substitutes': substitutes
    }

