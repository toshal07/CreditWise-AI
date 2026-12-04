"""Optional model-agnostic SHAP on held-out input rows; never used for selection."""
import json
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from dataset.validate_dataset import ROOT, load_dataset
from ml.features import CATEGORICAL, FEATURES
from ml.train import split_data, write_json

def main():
    try:
        import shap
    except ImportError:
        raise SystemExit('Optional SHAP is not installed. Install shap, then run python -m ml.explain.')
    metadata=json.loads((ROOT/'models/model_metadata.json').read_text())
    df,_=load_dataset();train,val,_,_,_,_=split_data(df,metadata['sample_records'])
    model=joblib.load(ROOT/'models/model_pipeline.joblib')
    # Encode categories only for the explainer; restore them before the saved pipeline.
    categories={col:list(train[col].fillna('Unknown').astype(str).unique()) for col in CATEGORICAL}
    def encode(frame):
        frame=frame.copy()
        for col, values in categories.items():frame[col]=frame[col].fillna('Unknown').astype(str).map({v:i for i,v in enumerate(values)}).fillna(-1)
        return frame.fillna(train.select_dtypes('number').median()).fillna(0).astype(float)
    def predict(array):
        frame=pd.DataFrame(array,columns=FEATURES)
        for col,values in categories.items():frame[col]=frame[col].round().astype(int).map(dict(enumerate(values))).fillna('Unknown')
        return model.predict_proba(frame)[:,1]
    background=encode(train.sample(min(30,len(train)),random_state=42));samples=encode(val.sample(min(20,len(val)),random_state=42))
    explainer=shap.KernelExplainer(predict,background)
    values=explainer.shap_values(samples,nsamples=100)
    shap.summary_plot(values,samples,show=False)
    plt.tight_layout();plt.savefig(ROOT/'artifacts/figures/shap_summary.png',dpi=150,bbox_inches='tight');plt.close()
    write_json(ROOT/'artifacts/explainability_status.json',{'permutation':'complete','tree_importance':'complete','shap':'complete; Kernel SHAP on 20 validation rows, 30 background rows; categorical masking is approximate'})

if __name__=='__main__':main()
