import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import uuid4
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend import config
from backend.model_loader import store
from backend.schemas import Applicant, BatchRequest
from ml.features import FEATURES

logging.basicConfig(level=logging.INFO)

@asynccontextmanager
async def lifespan(app):
    store.load()
    yield

app = FastAPI(title='CreditWise AI', version='1.0.0', lifespan=lifespan,
              description='Academic credit risk research API. Not a lending decision system.')
app.add_middleware(CORSMiddleware, allow_origins=config.ORIGINS, allow_methods=['GET', 'POST'], allow_headers=['Content-Type'])

@app.get('/health')
def health():
    return {'application': 'CreditWise AI', 'status': 'ok', 'model_loaded': store.pipeline is not None,
            'model_version': store.metadata['model_version'] if store.metadata else None}

def need_model():
    if store.pipeline is None:
        raise HTTPException(503, store.error)

@app.get('/model-info')
def model_info():
    need_model()
    return store.metadata

def artifact(name):
    path = config.ARTIFACTS_DIR / name
    if not path.exists():
        raise HTTPException(404, 'No saved results yet. Validate the dataset and run training first.')
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, OSError):
        raise HTTPException(503, 'The result artifact is unreadable. Regenerate it using the training workflow.')

@app.get('/metrics')
def metrics():
    return artifact('evaluation_metrics.json')

@app.get('/dataset')
def dataset():
    return artifact('dataset_statistics.json')

def predict_rows(applicants):
    need_model()
    frame = pd.DataFrame([a.model_dump() for a in applicants], columns=FEATURES)
    try:
        probabilities = store.pipeline.predict_proba(frame)
        if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1):
            raise ValueError('Invalid model probability output')
    except Exception:
        logging.exception('Inference failed; applicant data is not logged')
        raise HTTPException(503, 'The model could not produce a valid prediction. Check the artifact and API logs.')
    result = []
    threshold = store.metadata['threshold']
    for probs in probabilities:
        p = float(probs[1])
        label = int(p >= threshold)
        result.append({'id': str(uuid4()), 'created_at': datetime.now(timezone.utc).isoformat(),
                       'prediction': label, 'prediction_label': 'Payment difficulties predicted' if label else 'No payment difficulties predicted',
                       'probability': p, 'probability_no_difficulty': float(probs[0]),
                       'risk_category': 'Low' if p < .2 else 'Medium' if p < .5 else 'High',
                       'threshold': threshold, 'model_version': store.metadata['model_version'],
                       'explanation': 'Probability is estimated by the saved preprocessing and model pipeline. Risk bands (<20%, 20–50%, ≥50%) are illustrative. Global feature importance is available under Explainable AI; an individual causal explanation is not provided.'})
    return result

@app.post('/predict')
def predict(applicant: Applicant):
    return predict_rows([applicant])[0]

@app.post('/batch-predict')
def batch_predict(request: BatchRequest):
    return {'predictions': predict_rows(request.applicants)}
