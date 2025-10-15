"""Ingredient substitution service."""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict

from app.pipeline.load import PipelineLoader
from app.utils.preprocess import parse_ingredient_id, generate_reason


class SubstitutionService:
    def __init__(self):
        loader = PipelineLoader()
        
        if not loader.check_artifacts_exist():
            from app.pipeline.build import build_pipeline
            build_pipeline()
            loader.load()
        else:
            loader.load()
        
        self.artifacts = loader.get_all()
    
    def find_substitutes(self, ingredient_id: str, top_k: int = 3, restrict_cluster: bool = True) -> List[Dict]:
        ingredient_id = parse_ingredient_id(ingredient_id)
        
        df = self.artifacts['df']
        combined_features = self.artifacts['combined_features']
        
        query_idx = df[df['id'] == ingredient_id].index
        
        if len(query_idx) == 0:
            raise ValueError(f"Ingredient {ingredient_id} not found")
        
        query_idx = query_idx[0]
        query_row = df.iloc[query_idx]
        query_feature = combined_features[query_idx]
        
        if restrict_cluster:
            cluster_mask = df['cluster'] == query_row['cluster']
            candidate_indices = df[cluster_mask].index.tolist()
        else:
            candidate_indices = df.index.tolist()
        
        candidate_indices = [idx for idx in candidate_indices if idx != query_idx]
        
        if len(candidate_indices) == 0:
            candidate_indices = df.index.tolist()
            candidate_indices = [idx for idx in candidate_indices if idx != query_idx]
        
        candidate_features = combined_features[candidate_indices]
        similarities = cosine_similarity(query_feature, candidate_features)[0]
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        substitutes = []
        for idx in top_indices:
            candidate_idx = candidate_indices[idx]
            candidate_row = df.iloc[candidate_idx]
            similarity = float(similarities[idx])
            
            same_cluster = query_row['cluster'] == candidate_row['cluster']
            same_category = (
                query_row['name_category'] is not None and 
                query_row['name_category'] == candidate_row['name_category']
            )
            
            reason = generate_reason(
                query_row.to_dict(),
                candidate_row.to_dict(),
                similarity,
                same_cluster,
                same_category
            )
            
            substitutes.append({
                'id': candidate_row['id'],
                'name': candidate_row['ingredient_name'],
                'supplier_name': candidate_row['supplier_name'],
                'similarity': similarity,
                'reason': reason,
                'cost_per_gram': float(candidate_row['cost_per_gram']),
                'nutrition': {
                    'energy': float(candidate_row['energy']),
                    'carb': float(candidate_row['carb']),
                    'protein': float(candidate_row['protein']),
                    'fat': float(candidate_row['fat']),
                    'sugar': float(candidate_row['sugar']),
                    'fiber': float(candidate_row['fiber']),
                    'water': float(candidate_row['water'])
                }
            })
        
        return substitutes

