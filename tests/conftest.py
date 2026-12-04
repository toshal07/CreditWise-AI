"""Synthetic fixtures are used only in isolated tests, never as research data."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from backend.app import app
from backend.model_loader import store
from ml.features import FEATURES

@pytest.fixture
def applicant():
    return {'AMT_INCOME_TOTAL':180000,'AMT_CREDIT':450000,'AMT_ANNUITY':25000,'AMT_GOODS_PRICE':400000,
            'DAYS_BIRTH':-12784,'DAYS_EMPLOYED':-1826,'CNT_CHILDREN':0,'CNT_FAM_MEMBERS':2,
            'REGION_RATING_CLIENT':2,'DAYS_REGISTRATION':-1826,'EXT_SOURCE_1':None,'EXT_SOURCE_2':.5,'EXT_SOURCE_3':None,
            'NAME_EDUCATION_TYPE':'Higher education','NAME_INCOME_TYPE':'Working','OCCUPATION_TYPE':'Core staff',
            'NAME_FAMILY_STATUS':'Married','NAME_HOUSING_TYPE':'House / apartment','FLAG_OWN_CAR':'N','FLAG_OWN_REALTY':'Y'}

@pytest.fixture
def sample_frame(applicant):
    rng=np.random.default_rng(42)
    df=pd.DataFrame([applicant.copy() for _ in range(240)],columns=FEATURES)
    df['AMT_INCOME_TOTAL']=rng.uniform(50000,500000,len(df));df['AMT_CREDIT']=rng.uniform(100000,1500000,len(df))
    df['EXT_SOURCE_2']=rng.uniform(0,1,len(df));df['DAYS_BIRTH']=-rng.integers(8000,25000,len(df))
    df['TARGET']=((df.EXT_SOURCE_2<.25)&(df.AMT_CREDIT/df.AMT_INCOME_TOTAL>2)).astype(int)
    df['SK_ID_CURR']=np.arange(len(df))
    return df

@pytest.fixture
def client(monkeypatch,tmp_path):
    from backend import config
    monkeypatch.setattr(config,'MODEL_PATH',tmp_path/'absent.joblib')
    monkeypatch.setattr(config,'METADATA_PATH',tmp_path/'absent.json')
    monkeypatch.setattr(config,'ARTIFACTS_DIR',tmp_path)
    with TestClient(app) as client:
        yield client
    store.pipeline=None;store.metadata=None
