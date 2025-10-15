"""Load ML pipeline artifacts."""
import joblib
from pathlib import Path
from app.config import ARTIFACTS_DIR


class PipelineLoader:
    def __init__(self):
        self.artifacts = None
    
    def check_artifacts_exist(self):
        return (ARTIFACTS_DIR / 'pipeline.pkl').exists()
    
    def load(self):
        self.artifacts = joblib.load(ARTIFACTS_DIR / 'pipeline.pkl')
        return self
    
    def get(self, key):
        return self.artifacts.get(key)
    
    def get_all(self):
        return self.artifacts

