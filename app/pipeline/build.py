"""Build ML pipeline for ingredient substitution."""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from scipy.sparse import hstack, csr_matrix
import joblib
from pathlib import Path

from app.config import INGREDIENTS_FILE, ARTIFACTS_DIR, NUTRITIONAL_COLUMNS, NAME_CATEGORIES
from app.utils.preprocess import normalize_name, extract_name_category


class IngredientPipeline:
    def __init__(self):
        self.df = None
        self.numeric_features = None
        self.combined_features = None
        self.scaler = StandardScaler()
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.vectorizer = TfidfVectorizer(ngram_range=(2, 3), max_df=0.85, max_features=500, min_df=1)
        self.kmeans = KMeans(n_clusters=10, random_state=42)
    
    def load_data(self):
        self.df = pd.read_csv(INGREDIENTS_FILE)
        self.df['normalized_name'] = self.df['ingredient_name'].apply(normalize_name)
        self.df['name_category'] = self.df['normalized_name'].apply(
            lambda x: extract_name_category(x, NAME_CATEGORIES)
        )
        return self
    
    def engineer_features(self):
        df = self.df
        
        df['dryness'] = 100.0 - df['water']
        df['protein_ratio'] = df['protein'] / (df['energy'] + 1)
        df['carb_ratio'] = df['carb'] / (df['energy'] + 1)
        df['fat_ratio'] = df['fat'] / (df['energy'] + 1)
        df['sugar_ratio_of_carb'] = df['sugar'] / (df['carb'] + 1)
        df['fiber_ratio_of_carb'] = df['fiber'] / (df['carb'] + 1)
        df['energy_density'] = df['energy'] / 100.0
        df['log_cost_per_gram'] = np.log1p(df['cost_per_gram'])
        
        theoretical_energy = (df['protein'] * 4 + df['carb'] * 4 + df['fat'] * 9)
        df['energy_mismatch'] = np.abs(df['energy'] - theoretical_energy)
        df['energy_mismatch_flag'] = (df['energy_mismatch'] > 50).astype(int)
        
        return self
    
    def build_features(self):
        df = self.df
        
        numeric_cols = NUTRITIONAL_COLUMNS + [
            'water', 'dryness', 'protein_ratio', 'carb_ratio', 'fat_ratio',
            'sugar_ratio_of_carb', 'fiber_ratio_of_carb', 'energy_density',
            'log_cost_per_gram', 'energy_mismatch_flag'
        ]
        
        X_numeric = df[numeric_cols].values
        self.numeric_features = self.scaler.fit_transform(X_numeric)
        
        X_text = self.vectorizer.fit_transform(df['ingredient_name'])
        X_embeddings = self.encoder.encode(df['ingredient_name'].tolist())
        
        self.combined_features = hstack([
            csr_matrix(self.numeric_features),
            X_text,
            csr_matrix(X_embeddings)
        ])
        
        return self
    
    def cluster(self):
        self.df['cluster'] = self.kmeans.fit_predict(self.numeric_features)
        return self
    
    def save(self):
        ARTIFACTS_DIR.mkdir(exist_ok=True)
        
        joblib.dump({
            'df': self.df,
            'numeric_features': self.numeric_features,
            'combined_features': self.combined_features,
            'scaler': self.scaler,
            'encoder': self.encoder,
            'vectorizer': self.vectorizer,
            'kmeans': self.kmeans
        }, ARTIFACTS_DIR / 'pipeline.pkl')
        
        return self


def build_pipeline():
    pipeline = IngredientPipeline()
    pipeline.load_data()
    pipeline.engineer_features()
    pipeline.build_features()
    pipeline.cluster()
    pipeline.save()
    return pipeline

