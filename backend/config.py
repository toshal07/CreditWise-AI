import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def project_path(name, default):
    path = Path(os.getenv(name, default))
    return path if path.is_absolute() else ROOT / path

MODEL_PATH = project_path('MODEL_PATH', 'models/model_pipeline.joblib')
METADATA_PATH = project_path('METADATA_PATH', 'models/model_metadata.json')
ARTIFACTS_DIR = project_path('ARTIFACTS_DIR', 'artifacts')
ORIGINS = [x.strip() for x in os.getenv('FRONTEND_ORIGIN', 'http://localhost:5173,http://127.0.0.1:5173').split(',')]
