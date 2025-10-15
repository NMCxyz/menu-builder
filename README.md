# Ingredient Substitution API

A production-ready FastAPI service for recipe cost/nutrition calculation and ML-powered ingredient substitution.

## Features

### ✅ Task 1: Recipe Cost & Nutrition API
- **POST /recipes/** - Create new recipes with ingredient lists
- **GET /recipes/{id}/** - Get recipe details with total cost and nutrition
- Automatic cost calculation based on ingredient quantities
- Scaled nutrition values per recipe (based on per-100g values)

### ✅ Task 2: Ingredient Substitution (ML-Powered)
- **GET /ingredients/{id}/substitutes/** - Get top-k ingredient substitutes
- DIISH-based similarity algorithm (Word embeddings + Nutritional similarity + Co-occurrence + Context)
- SentenceTransformer embeddings for semantic understanding
- K-Means clustering for nutritional grouping
- Similarity scores with detailed reasons for each substitute
- Configurable cluster restriction for diverse/focused results

### 🎨 Modern Web UI
- Interactive single-page application for testing all endpoints
- Real-time API calls with beautiful visualizations
- Test suggestions and examples built-in
- Nutrition comparison grids
- Mobile-responsive design

### 🧪 Testing
- Comprehensive pytest suite with 40+ tests
- Preprocessing validation
- Pipeline feature engineering tests
- K-NN locality tests
- Expected substitution pair validation
- GitHub Actions CI/CD

### 🐳 Docker Support
- Production-ready Dockerfile
- Health checks
- Non-root user for security
- GPU-ready base image

## Installation

### Option 1: Local Development

1. **Clone the repository**
```bash
git clone <repository-url>
cd python-ml-dev-challenge-main
```

2. **Clean up (if needed)**
```bash
python cleanup.py
```
This removes `__pycache__`, old `test/` folder, and other temporary files.

3. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

4. **Install dependencies**
```bash
pip install -r requirements.txt
```

5. **Build the ML pipeline** (first time only)
```bash
python -c "from app.pipeline.build import build_pipeline; build_pipeline()"
```

6. **Run the application**
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

7. **Access the UI**
Open your browser to: http://localhost:8000

### Option 2: Docker

1. **Build the image**
```bash
docker build -t ingredient-api .
```

2. **Run the container**
```bash
docker run -p 8000:8000 ingredient-api
```

3. **Access the UI**
Open your browser to: http://localhost:8000

### Option 3: Docker Compose

1. **Start the service**
```bash
docker-compose up
```

2. **Access the UI**
Open your browser to: http://localhost:8000

3. **Stop the service**
```bash
docker-compose down
```

## API Usage

### Find Ingredient Substitutes

```bash
# Basic usage
curl "http://localhost:8000/ingredients/ing_020/substitutes/"

# With parameters
curl "http://localhost:8000/ingredients/20/substitutes/?top_k=5&restrict_cluster=false"
```

Response:
```json
{
  "ingredient_id": "ing_020",
  "ingredient_name": "Greek Yogurt",
  "substitutes": [
    {
      "id": "ing_012",
      "name": "Low-fat Yogurt",
      "supplier_name": "Delicious Distributors",
      "similarity": 0.95,
      "reason": "same category (yogurt), similar protein content",
      "cost_per_gram": 0.0065,
      "nutrition": {
        "energy": 63.0,
        "carb": 7.0,
        "protein": 5.3,
        "fat": 1.6,
        "sugar": 7.0,
        "fiber": 0.0,
        "water": 85.1
      }
    }
  ]
}
```

### Get Recipe Information

```bash
curl "http://localhost:8000/recipes/1/"
```

Response:
```json
{
  "recipe_id": 1,
  "recipe_name": "Hearty Vegetable Soup",
  "ingredients": [
    {
      "ingredient_id": "ing_003",
      "ingredient_name": "Heirloom Tomato",
      "quantity_in_grams": 250,
      "cost": 2.23
    }
  ],
  "total_cost": 5.67,
  "total_nutrition": {
    "energy": 234.5,
    "carb": 45.2,
    "protein": 8.9,
    "fat": 3.4,
    "sugar": 12.3,
    "fiber": 5.6,
    "water": 456.7
  },
  "recipe_type": "Soup",
  "cuisine": "Italian"
}
```

### Create Recipe

```bash
curl -X POST "http://localhost:8000/recipes/" \
  -H "Content-Type: application/json" \
  -d '{
    "recipe_name": "My Custom Recipe",
    "ingredients": [
      {"ingredient_id": "ing_001", "quantity_in_grams": 50},
      {"ingredient_id": "ing_005", "quantity_in_grams": 30}
    ],
    "recipe_type": "Main Course",
    "cuisine": "Mediterranean"
  }'
```

## Testing

Run all tests:
```bash
pytest tests/ -v
```

Run specific test categories:
```bash
# Preprocessing tests
pytest tests/test_substitutes.py::TestPreprocessing -v

# Pipeline tests
pytest tests/test_substitutes.py::TestPipeline -v

# Expected pairs tests
pytest tests/test_substitutes.py::TestExpectedPairs -v
```

## Project Structure

```
.
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── config.py            # Configuration
│   ├── models.py            # Pydantic models
│   ├── pipeline/
│   │   ├── build.py         # ML pipeline builder
│   │   └── load.py          # Pipeline loader
│   ├── services/
│   │   ├── recipe.py        # Recipe service
│   │   └── substitution.py  # Substitution service
│   ├── utils/
│   │   └── preprocess.py    # Preprocessing utilities
│   └── static/
│       └── index.html       # Web UI
├── sample-data/
│   ├── ingredients.csv      # Ingredient database
│   └── recipes.csv          # Recipe database
├── tests/
│   └── test_substitutes.py  # Test suite
├── artifacts/               # Generated ML artifacts
├── Dockerfile
├── requirements.txt
└── README.md
```

## ML Algorithm: DIISH

The substitution engine uses a custom DIISH (Diverse Ingredient Substitution with Hybrid Scoring) methodology:

**DIISH = W + S² + 0.5 × D^0.25 + 2 × P^0.5**

Where:
- **W**: Word embedding similarity (semantic) using SentenceTransformer
- **S**: Nutritional similarity (squared for emphasis)
- **D**: Co-occurrence patterns (category-based)
- **P**: Context similarity (nutritional + category match)

Additional features:
- K-Means clustering for nutritional grouping (10 clusters)
- TF-IDF vectorization for ingredient names
- Derived features: protein/carb/fat ratios, energy density, dryness
- Cosine similarity for final ranking

## Data Science Workflow

The ML pipeline was developed through a systematic 3-phase approach:

### Phase 1: Data Preprocessing
- Input: 164 raw ingredients from `sample-data/ingredients.csv`
- Name normalization (lowercase, remove special characters)
- Duplicate removal (2 duplicates found)
- Data clipping (nutrition values to valid ranges)
- Component balancing (scale to 100% when total exceeds 120%)
- Quality flags (energy mismatch detection)
- Output: 162 cleaned ingredients with derived features (dryness, macro ratios, energy density)

### Phase 2: Feature Engineering
- **Numeric Features (15D)**: RobustScaler → MinMaxScaler → L2 Norm
- **Text Features (416D)**: TF-IDF word/char n-grams → L2 Norm
- **Embedding Features (50D)**: SentenceTransformer → TruncatedSVD → L2 Norm
- **Categorical Features (23D)**: OneHot supplier encoding → L2 Norm
- Three feature variants tested (A: full, B: baseline, C: minimal)
- All features L2-normalized for cosine similarity

### Phase 3: Model Training & Evaluation
- 1656 model configurations evaluated
- Models tested: TF-IDF only, KMeans, DBSCAN, kNN, KMeans+kNN hybrid
- Hyperparameter grid: k_neighbors (6 values), n_clusters (8 values), TF-IDF configs (10), feature variants (3)
- Evaluation: Recall@k (k=3,5,10), MRR using 20 ground truth queries with 49 known substitute pairs
- Best model selected by Recall@5 metric

Notebooks and detailed workflows available in `experiments/` directory.

## API Documentation

Once running, access interactive API docs:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Health Check

```bash
curl http://localhost:8000/health
```

Response:
```json
{"status": "healthy"}
```


## License

MIT License

## Notes

- The pipeline auto-builds on first API call if artifacts don't exist
- Substitute quality improves with `restrict_cluster=true` for similar nutrition
- Set `restrict_cluster=false` for more creative/diverse substitutions
- All nutrition values are per 100g in the database, scaled by quantity in recipes
- Cost calculations use `cost_per_gram × quantity_in_grams`
