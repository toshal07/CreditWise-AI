import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from ml.features import FEATURES, FinancialFeatures
from ml.train import model_catalog, split_data
from dataset.validate_dataset import validate_frame, load_dataset

def test_features_safe_ratios_and_sentinel(sample_frame):
    frame=sample_frame[FEATURES].copy();frame.loc[0,'AMT_INCOME_TOTAL']=0;frame.loc[1,'DAYS_EMPLOYED']=365243
    output=FinancialFeatures().fit_transform(frame)
    assert np.isnan(output.loc[0,'CREDIT_TO_INCOME_RATIO'])
    assert np.isnan(output.loc[1,'EMPLOYMENT_YEARS'])
    assert not np.isinf(output.select_dtypes('number').to_numpy()).any()

def test_validation_and_split(sample_frame):
    clean,stats=validate_frame(pd.concat([sample_frame,sample_frame.iloc[:1]]))
    assert stats['duplicates']==1
    assert len(clean)==240
    a,b,c,ya,yb,yc=split_data(clean)
    assert set(a.index).isdisjoint(b.index) and set(a.index).isdisjoint(c.index) and set(b.index).isdisjoint(c.index)
    assert len(a)+len(b)+len(c)==len(clean)
    assert all(set(y.unique())=={0,1} for y in [ya,yb,yc])

def test_reject_missing_target_and_conflicting_ids(sample_frame,tmp_path):
    with pytest.raises(ValueError):validate_frame(sample_frame.drop(columns=['TARGET']))
    bad=sample_frame.copy();bad.loc[0,'TARGET']=2
    with pytest.raises(ValueError):validate_frame(bad)
    bad=sample_frame.copy();bad.loc[1,'SK_ID_CURR']=0
    with pytest.raises(ValueError):validate_frame(bad)
    with pytest.raises(FileNotFoundError,match='Kaggle|kaggle'):load_dataset(tmp_path/'missing.csv')

@pytest.mark.parametrize('name',['Dummy baseline','Logistic Regression','Decision Tree','K-Nearest Neighbors','SVM','Random Forest','AdaBoost','Gradient Boosting','Voting','Stacking'])
def test_algorithms_fit_and_predict(name,sample_frame):
    # These are engineering tests on clearly synthetic fixtures, not reported metrics.
    model=clone(model_catalog()[name]);x=sample_frame[FEATURES];y=sample_frame.TARGET
    model.fit(x,y);probs=model.predict_proba(x.iloc[:5])
    assert probs.shape==(5,2)
    assert np.isfinite(probs).all()
    np.testing.assert_allclose(probs.sum(axis=1),1)

def test_experiment_artifact_contract(sample_frame,tmp_path):
    from ml.train import run_experiment
    import json
    # Exercise the orchestration in temporary storage; these are never live results.
    source=tmp_path/'synthetic_test_fixture.csv'
    sample_frame.to_csv(source,index=False)
    result=run_experiment(sample=None,folds=2,source=source,output_root=tmp_path)
    assert (tmp_path/'models/model_pipeline.joblib').exists()
    metadata=json.loads((tmp_path/'models/model_metadata.json').read_text())
    assert metadata['feature_names']==FEATURES
    assert result['selected_model'] in {r['model'] for r in result['comparison']}
    assert sum(map(sum,result['confusion_matrix']))==result['split_sizes']['test']
    assert len(list((tmp_path/'artifacts/figures').glob('*.png')))>=17
    assert 0<result['threshold']<1
