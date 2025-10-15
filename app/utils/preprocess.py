"""Preprocessing utilities."""
import re
from typing import Optional, Dict, List


def parse_ingredient_id(id_str: str) -> str:
    if id_str.startswith("ing_"):
        return id_str
    if id_str.isdigit():
        return f"ing_{int(id_str):03d}"
    raise ValueError(f"Invalid ingredient ID: {id_str}")


def normalize_name(name: str) -> str:
    name = name.lower()
    name = re.sub(r'[-_]+', ' ', name)
    name = re.sub(r'\s+', ' ', name).strip()
    return name


def extract_name_category(normalized_name: str, categories: List[str]) -> Optional[str]:
    for category in categories:
        if category in normalized_name:
            return category
    return None


def generate_reason(query_data: Dict, candidate_data: Dict, similarity: float, 
                   same_cluster: bool, same_category: bool) -> str:
    reasons = []
    
    if same_category:
        reasons.append(f"same category ({candidate_data.get('name_category', 'unknown')})")
    
    if same_cluster:
        reasons.append("similar nutritional profile")
    
    protein_diff = abs(query_data.get("protein_ratio", 0) - candidate_data.get("protein_ratio", 0))
    carb_diff = abs(query_data.get("carb_ratio", 0) - candidate_data.get("carb_ratio", 0))
    fat_diff = abs(query_data.get("fat_ratio", 0) - candidate_data.get("fat_ratio", 0))
    
    if protein_diff < 0.1:
        reasons.append("similar protein content")
    if carb_diff < 0.1:
        reasons.append("similar carbs")
    if fat_diff < 0.1:
        reasons.append("similar fat content")
    
    if similarity > 0.9:
        reasons.append("very high similarity")
    elif similarity > 0.8:
        reasons.append("high similarity")
    
    if len(reasons) == 0:
        reasons.append("nutritionally compatible")
    
    return ", ".join(reasons)

