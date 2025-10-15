# Model Training & Evaluation Workflow

## Overview

Comprehensive ML pipeline for ingredient substitution using multiple models and hyperparameter optimization.

## Data Pipeline

### 1. Data Loading
- Load preprocessed ingredients (162 items, 25 features)
- Derive nutritional ratios: protein_ratio, carb_ratio, fat_ratio, dryness
- Load ground truth test cases (20 queries, 49 substitute pairs)

### 2. Feature Engineering

**Numeric Features (15)**
- Scale: RobustScaler → MinMaxScaler → L2 normalize
- Features: energy, macros, ratios, density, cost

**Text Features (TF-IDF)**
- Word-level: ngrams (1,1) to (2,4), max_df 0.85-0.90, 300-500 features
- Character-level: ngrams (3,4) to (4,6), no max_df
- L2 normalize

**Embedding Features**
- TF-IDF char (2-4 grams) → SVD (50 dims) → L2 normalize
- Alternative: Word one-hot → SVD (50 dims)

**Categorical Features**
- OneHot encode supplier_name → L2 normalize

### 3. Feature Variants

**Variant A**: numeric + text + embeddings + supplier
**Variant B**: numeric + text + supplier (no embeddings)
**Variant C**: numeric + text + embeddings (no supplier)

## Model Architecture

### Individual Models

**1. TF-IDF Only**
- Pure text similarity
- 10 configurations tested

**2. KMeans Clustering**
- Numeric features only
- Clusters: 3-12
- Evaluation: silhouette score

**3. DBSCAN Clustering**
- Density-based clustering
- eps: 0.3-1.0, min_samples: 3-10
- 12 configurations tested

**4. kNN (Numeric)**
- Nutritional similarity only
- k: 3-20
- 6 configurations tested

### Combined Models

**kNN on Combined Features**
- Feature variant (A/B/C)
- TF-IDF config (10 options)
- k_neighbors (6 values)
- Total: 180 configurations

### Hybrid Models

**KMeans + kNN**
- Clustering layer (KMeans)
- Similarity search (kNN)
- Feature variant (A/B/C)
- Total: 1440 configurations

## Hyperparameter Grid

- **k_neighbors**: [3, 5, 7, 10, 15, 20]
- **n_clusters**: [3, 4, 5, 6, 7, 8, 10, 12]
- **TF-IDF**: 10 word/char configurations
- **Variants**: A, B, C
- **Total**: 1656 configurations tested

## Evaluation Metrics

**Recall@k** (k=3,5,10): Proportion of relevant items in top-k
**MRR** (Mean Reciprocal Rank): Position of first relevant item
**Silhouette Score**: Clustering quality (KMeans, DBSCAN)

Ground truth: 20 query ingredients, 49 known substitutes

## Results Analysis

### Best Model Selection
- Rank all configurations by Recall@5
- Extract best hyperparameters
- Performance metrics at k=3,5,10

### Comparison Metrics
- Model type comparison (mean/max recall)
- Feature variant analysis
- k_neighbors impact curve
- Top 10 models detailed breakdown

### Visualization
- Recall by model type (bar chart)
- Recall by feature variant (bar chart)
- Recall by k_neighbors (line plot)
- Top 10 models comparison (grouped bar)

## Key Design Principles

**No fallbacks**: Direct processing, no missing data handling
**No hard constraints**: Model learns similarity from data
**No weight tuning**: L2 normalization only
**Data-driven**: Hyperparameter grid search with ground truth evaluation
**Reproducible**: Fixed random seed (42), consistent scalers

## Output

Best model configuration with:
- Model type & variant
- Optimal hyperparameters
- Performance metrics
- Deployment-ready config

Total: 1656 models evaluated, best model selected by Recall@5

