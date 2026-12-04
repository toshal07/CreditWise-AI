import json
import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from backend import config
from backend.model_loader import store
from ml.features import FEATURES
from ml.train import make_pipeline

def test_health_and_missing_artifacts(client,applicant):
    assert client.get('/health').json()['model_loaded'] is False
    assert client.get('/model-info').status_code==503
    assert client.get('/metrics').status_code==404
    assert client.get('/dataset').status_code==404
    assert client.post('/predict',json=applicant).status_code==503

@pytest.mark.parametrize('update',[{'AMT_CREDIT':-1},{'EXT_SOURCE_1':1.1},{'DAYS_BIRTH':-1000},{'DAYS_EMPLOYED':-20000},{'FLAG_OWN_CAR':'Yes'},{'CNT_CHILDREN':3,'CNT_FAM_MEMBERS':2},{'extra':1}])
def test_invalid_input(client,applicant,update):
    assert client.post('/predict',json={**applicant,**update}).status_code==422

def test_missing_fields(client):
    assert client.post('/predict',json={}).status_code==422
    assert client.post('/predict',content='not json',headers={'Content-Type':'application/json'}).status_code==422

def test_real_pipeline_reload_and_api(client,sample_frame,applicant,monkeypatch,tmp_path):
    pipeline=make_pipeline(LogisticRegression(max_iter=500,random_state=42)).fit(sample_frame[FEATURES],sample_frame.TARGET)
    path=tmp_path/'fixture_model.joblib';meta=tmp_path/'fixture_metadata.json'
    joblib.dump(pipeline,path)
    meta.write_text(json.dumps({'feature_names':FEATURES,'threshold':.35,'model_version':'test-fixture-only','model_name':'Logistic Regression'}))
    monkeypatch.setattr(config,'MODEL_PATH',path);monkeypatch.setattr(config,'METADATA_PATH',meta)
    store.load()
    assert client.get('/health').json()['model_loaded'] is True
    response=client.post('/predict',json=applicant)
    assert response.status_code==200,response.text
    result=response.json()
    assert 0<=result['probability']<=1
    assert result['probability']+result['probability_no_difficulty']==pytest.approx(1)
    assert result['prediction']==int(result['probability']>=.35)
    assert result['model_version']=='test-fixture-only'
    assert client.get('/model-info').json()['feature_names']==FEATURES
    assert client.post('/predict',json={**applicant,'OCCUPATION_TYPE':'Previously unseen occupation'}).status_code==200
    assert len(client.post('/batch-predict',json={'applicants':[applicant,applicant]}).json()['predictions'])==2
    assert client.post('/batch-predict',json={'applicants':[]}).status_code==422
    assert client.post('/batch-predict',json={'applicants':[applicant]*101}).status_code==422
    np.testing.assert_allclose(store.pipeline.predict_proba(sample_frame[FEATURES]),pipeline.predict_proba(sample_frame[FEATURES]))

def test_malformed_artifact(client,tmp_path):
    (tmp_path/'evaluation_metrics.json').write_text('{broken')
    assert client.get('/metrics').status_code==503

def test_cors(client):
    allowed=client.options('/predict',headers={'Origin':'http://localhost:5173','Access-Control-Request-Method':'POST'})
    assert allowed.headers['access-control-allow-origin']=='http://localhost:5173'
    denied=client.options('/predict',headers={'Origin':'https://untrusted.example','Access-Control-Request-Method':'POST'})
    assert 'access-control-allow-origin' not in denied.headers
