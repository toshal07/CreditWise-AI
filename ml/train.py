"""Reproducible experiments. Run from the root with python -m ml.train."""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, learning_curve, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from dataset.validate_dataset import ROOT, load_dataset
from ml.features import CATEGORICAL, DERIVED, FEATURES, NUMERIC, FinancialFeatures

SEED = 42

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)), encoding='utf-8')

def make_pipeline(estimator):
    preprocess = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)), ('scale', StandardScaler())]), NUMERIC + DERIVED),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), CATEGORICAL),
    ])
    return Pipeline([('features', FinancialFeatures()), ('preprocess', preprocess), ('model', estimator)])

def model_catalog():
    models = {
        'Dummy baseline': make_pipeline(DummyClassifier(strategy='prior')),
        'Logistic Regression': make_pipeline(LogisticRegression(max_iter=2000, class_weight='balanced', random_state=SEED)),
        'Decision Tree': make_pipeline(DecisionTreeClassifier(max_depth=7, min_samples_leaf=15, class_weight='balanced', random_state=SEED)),
        'K-Nearest Neighbors': make_pipeline(KNeighborsClassifier(n_neighbors=15, n_jobs=-1)),
        'SVM': make_pipeline(SVC(C=1, probability=True, class_weight='balanced', random_state=SEED, cache_size=512)),
        'Random Forest': make_pipeline(RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=5, class_weight='balanced', random_state=SEED, n_jobs=-1)),
        'AdaBoost': make_pipeline(AdaBoostClassifier(n_estimators=100, learning_rate=.5, random_state=SEED)),
        'Gradient Boosting': make_pipeline(GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=.07, random_state=SEED)),
    }
    try:
        from xgboost import XGBClassifier
        models['XGBoost'] = make_pipeline(XGBClassifier(n_estimators=150, max_depth=3, learning_rate=.05, random_state=SEED, n_jobs=2, eval_metric='logloss'))
    except ImportError:
        pass
    members = [('logistic', clone(models['Logistic Regression'])), ('forest', clone(models['Random Forest'])), ('boosting', clone(models['Gradient Boosting']))]
    # Each ensemble member owns preprocessing, so inner stacking folds fit their own transforms.
    models['Voting'] = VotingClassifier(estimators=members, voting='soft', n_jobs=1)
    models['Stacking'] = StackingClassifier(estimators=members, final_estimator=LogisticRegression(max_iter=1000, random_state=SEED), cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=1)
    return models

def scores(y, p, threshold=.5):
    pred = np.asarray(p) >= threshold
    return {'accuracy': float(accuracy_score(y, pred)), 'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)), 'f1': float(f1_score(y, pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y, p)), 'pr_auc': float(average_precision_score(y, p))}

def split_data(df, sample=None):
    if sample and sample < len(df):
        df, _ = train_test_split(df, train_size=sample, stratify=df.TARGET, random_state=SEED)
    x, y = df[FEATURES], df.TARGET.astype(int)
    x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=.3, stratify=y, random_state=SEED)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=.5, stratify=y_temp, random_state=SEED)
    return x_train, x_val, x_test, y_train, y_val, y_test

def save_plot(path, title, xlabel=None, ylabel=None):
    plt.title(title)
    if xlabel: plt.xlabel(xlabel)
    if ylabel: plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def generate_eda(x, y, stats, output):
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid', palette=['#159b7c', '#d69d62'])
    data = FinancialFeatures().fit_transform(x)
    data['TARGET'] = np.array(y)
    plt.figure(figsize=(6,4));sns.countplot(data=data, x='TARGET')
    save_plot(output/'target_distribution.png', 'Training target distribution', 'Recorded payment difficulties', 'Applicants')
    for col in ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AGE_YEARS', 'EMPLOYMENT_YEARS', 'CREDIT_TO_INCOME_RATIO']:
        plt.figure(figsize=(7,4));sns.histplot(data=data, x=col, hue='TARGET', bins=40, element='step', stat='density', common_norm=False)
        save_plot(output/f'{col.lower()}_distribution.png', f'Training distribution: {col}', col, 'Density')
    plt.figure(figsize=(9,5));sns.countplot(data=data, y='NAME_EDUCATION_TYPE', hue='TARGET')
    save_plot(output/'education_distribution.png', 'Education and target counts', 'Applicants', 'Education')
    plt.figure(figsize=(12,10));sns.heatmap(data[NUMERIC+DERIVED+['TARGET']].corr(), cmap='RdBu_r', center=0, vmin=-1, vmax=1)
    save_plot(output/'correlation.png', 'Training numerical correlations')
    missing = x.isna().mean().sort_values(ascending=False).head(15)*100
    plt.figure(figsize=(8,6));missing.sort_values().plot.barh(color='#159b7c')
    save_plot(output/'missing_values.png', 'Missing values in training features', 'Missing (%)', 'Feature')
    plt.figure(figsize=(7,4));sns.boxplot(data=data, x='TARGET', y='AMT_INCOME_TOTAL', showfliers=True)
    plt.yscale('symlog');save_plot(output/'income_outliers.png', 'Income outliers by target (symlog scale)', 'Target', 'Income')
    ratios = pd.qcut(data.CREDIT_TO_INCOME_RATIO, q=8, duplicates='drop')
    rates = data.groupby(ratios, observed=True).TARGET.agg(['mean','count'])
    plt.figure(figsize=(9,4));rates['mean'].plot.bar(color='#159b7c')
    save_plot(output/'financial_risk.png', 'Observed difficulties by credit-to-income band', 'Credit / income band', 'Observed difficulty rate')
    return {'training_positive_rate': float(y.mean()), 'highest_missing_feature': str(missing.index[0]),
            'highest_missing_percent': float(missing.iloc[0]), 'ratio_bands': {str(k): float(v) for k,v in rates['mean'].items()}}

def run_experiment(sample=20000, folds=5, source=None, output_root=ROOT):
    df, stats = load_dataset(source) if source else load_dataset()
    artifacts = output_root/'artifacts'; figures = artifacts/'figures'; models_path=output_root/'models'
    for path in [artifacts, figures, models_path]: path.mkdir(parents=True, exist_ok=True)
    write_json(artifacts/'dataset_statistics.json', stats)
    x_train,x_val,x_test,y_train,y_val,y_test=split_data(df,sample)
    if y_train.value_counts().min() < max(folds, 3):
        raise ValueError('Too few minority examples for the requested CV. Increase the sample size.')
    cv=StratifiedKFold(folds,shuffle=True,random_state=SEED)
    eda=generate_eda(x_train,y_train,stats,figures)
    models=model_catalog(); comparison=[]; fitted={}; validation_probs={}; cv_results={}
    for name, model in models.items():
        print(f'Training and cross-validating {name}…', flush=True)
        cv_scores=cross_val_score(model,x_train,y_train,cv=cv,scoring='roc_auc',n_jobs=1)
        model.fit(x_train,y_train);p=model.predict_proba(x_val)[:,1]
        comparison.append({'model':name,**scores(y_val,p),'cv_mean':float(cv_scores.mean()),'cv_std':float(cv_scores.std())})
        cv_results[name]=cv_scores.tolist();fitted[name]=model;validation_probs[name]=p
    tuning={}
    spaces={'Random Forest':{'model__max_depth':[6,10,None],'model__min_samples_leaf':[3,8,15],'model__max_features':['sqrt',.7]},
            'Gradient Boosting':{'model__learning_rate':[.03,.07,.12],'model__max_depth':[1,2,3],'model__n_estimators':[80,140]}}
    for name, space in spaces.items():
        print(f'Tuning {name}…', flush=True)
        search=RandomizedSearchCV(clone(models[name]),space,n_iter=6,scoring='average_precision',cv=cv,random_state=SEED,n_jobs=1)
        search.fit(x_train,y_train);tuned_name=f'{name} (tuned)';p=search.predict_proba(x_val)[:,1]
        tuned_cv=cross_val_score(search.best_estimator_,x_train,y_train,cv=cv,scoring='roc_auc')
        comparison.append({'model':tuned_name,**scores(y_val,p),'cv_mean':float(tuned_cv.mean()),'cv_std':float(tuned_cv.std())})
        fitted[tuned_name]=search.best_estimator_;validation_probs[tuned_name]=p
        tuning[name]={'best_parameters':search.best_params_,'best_cv_pr_auc':float(search.best_score_)}
        cv_results[tuned_name]=tuned_cv.tolist()
    selected=max(comparison,key=lambda row:row['pr_auc'])['model']
    final=fitted[selected]
    # Threshold selected on validation data; test data is not involved in any selection.
    thresholds=np.linspace(.02,.98,97)
    threshold=float(max(thresholds,key=lambda t:f1_score(y_val,validation_probs[selected]>=t,zero_division=0)))
    p_test=final.predict_proba(x_test)[:,1];test_metrics=scores(y_test,p_test,threshold)
    cm=confusion_matrix(y_test,p_test>=threshold,labels=[0,1])
    fpr,tpr,_=roc_curve(y_test,p_test);precision,recall,_=precision_recall_curve(y_test,p_test)
    imp=permutation_importance(final,x_val,y_val,scoring='roc_auc',n_repeats=5,random_state=SEED,n_jobs=1)
    importance=pd.DataFrame({'feature':FEATURES,'importance':imp.importances_mean,'std':imp.importances_std}).sort_values('importance',ascending=False)
    importance.to_csv(artifacts/'feature_importance.csv',index=False)
    predictions=pd.DataFrame(validation_probs)
    members=[name for name in predictions if name!='Dummy baseline']
    correlation=predictions[members].corr().fillna(0)
    binary=predictions[members]>=.5
    disagreement=pd.DataFrame({a:{b:float((binary[a]!=binary[b]).mean()) for b in members} for a in members})
    overlap=pd.DataFrame({a:{b:float(((binary[a].to_numpy()!=y_val.to_numpy())&(binary[b].to_numpy()!=y_val.to_numpy())).mean()) for b in members} for a in members})
    diversity={'correlation':correlation.to_dict(),'disagreement':disagreement.to_dict(),'error_overlap':overlap.to_dict()}
    error_frame=x_test.copy();error_frame['actual']=y_test;error_frame['probability']=p_test;error_frame['predicted']=(p_test>=threshold).astype(int)
    error_frame['error_type']=np.select([(y_test==0)&(p_test>=threshold),(y_test==1)&(p_test<threshold)],['False positive','False negative'],default='Correct')
    error_frame[['actual','probability','predicted','error_type']].to_csv(artifacts/'error_cases.csv',index=False)
    errors=error_frame.groupby('error_type').agg(count=('actual','size'),mean_income=('AMT_INCOME_TOTAL','mean'),mean_credit=('AMT_CREDIT','mean')).reset_index()
    errors.to_csv(artifacts/'error_analysis.csv',index=False)
    performance={'comparison':comparison,'selected_model':selected,'test':{'model':selected,**test_metrics},'threshold':threshold,'confusion_matrix':cm.tolist(),
                 'roc':[{'fpr':float(a),'tpr':float(b)} for a,b in zip(fpr,tpr)],
                 'precision_recall':[{'recall':float(a),'precision':float(b)} for a,b in zip(recall,precision)],
                 'importance':importance.to_dict('records'),'diversity':diversity,'tuning':tuning,
                 'split_sizes':{'train':len(x_train),'validation':len(x_val),'test':len(x_test)},'eda':eda}
    # Persist the fitted training-only winner. No test refit and no threshold reset.
    metadata={'model_name':selected,'model_version':datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'),
              'training_date':datetime.now(timezone.utc).isoformat(),'feature_names':FEATURES,'target':'TARGET=1: recorded payment difficulties',
              'dataset':'Home Credit Default Risk / application_train.csv','random_state':SEED,'threshold':threshold,'metrics':test_metrics,
              'sample_records':len(x_train)+len(x_val)+len(x_test),'split_sizes':performance['split_sizes'],
              'sklearn_version':sklearn.__version__,'python_version':platform.python_version(),
              'selection':'Highest validation average precision; validation F1 threshold; training-only fitted pipeline retained.',
              'calibration':'Probabilities have not been independently calibrated.'}
    joblib.dump(final,models_path/'model_pipeline.joblib')
    reloaded=joblib.load(models_path/'model_pipeline.joblib')
    np.testing.assert_allclose(reloaded.predict_proba(x_test.iloc[:10]),final.predict_proba(x_test.iloc[:10]))
    write_json(models_path/'model_metadata.json',metadata)
    write_json(artifacts/'evaluation_metrics.json',performance);write_json(artifacts/'cv_results.json',cv_results)
    write_json(artifacts/'model_diversity.json',diversity)
    pd.DataFrame(comparison).to_csv(artifacts/'model_comparison.csv',index=False)
    plt.figure(figsize=(10,6));pd.DataFrame(comparison).set_index('model')[['roc_auc','pr_auc']].plot.barh(ax=plt.gca())
    save_plot(figures/'model_comparison.png','Validation model comparison','Score','Model')
    plt.figure(figsize=(6,5));sns.heatmap(cm,annot=True,fmt='d',cmap='Greens',xticklabels=[0,1],yticklabels=[0,1]);save_plot(figures/'confusion_matrix.png','Final model test confusion matrix','Predicted class','Actual class')
    plt.figure(figsize=(6,5));plt.plot(fpr,tpr,label=f'ROC–AUC {test_metrics["roc_auc"]:.3f}');plt.plot([0,1],[0,1],'--',color='grey');plt.legend();save_plot(figures/'roc_curve.png','Final model test ROC curve','False positive rate','True positive rate')
    plt.figure(figsize=(6,5));plt.plot(recall,precision,label=f'Average precision {test_metrics["pr_auc"]:.3f}');plt.axhline(y_test.mean(),linestyle='--',color='grey',label='Class prevalence');plt.legend();save_plot(figures/'precision_recall.png','Final model test precision–recall curve','Recall','Precision')
    plt.figure(figsize=(8,7));importance.sort_values('importance').plot.barh(x='feature',y='importance',xerr='std',ax=plt.gca(),legend=False,color='#159b7c');save_plot(figures/'permutation_importance.png','Validation permutation importance','Decrease in ROC–AUC','Input feature')
    tree=fitted['Random Forest'];names=tree.named_steps['preprocess'].get_feature_names_out();tree_imp=pd.Series(tree.named_steps['model'].feature_importances_,index=names).nlargest(20).sort_values()
    plt.figure(figsize=(9,7));tree_imp.plot.barh(color='#159b7c');save_plot(figures/'tree_importance.png','Random Forest impurity importance (top 20)','Impurity decrease','Transformed feature')
    plt.figure(figsize=(10,9));sns.heatmap(disagreement,cmap='Greens',vmin=0,vmax=1);save_plot(figures/'model_diversity.png','Validation prediction disagreement','Model','Model')
    plt.figure(figsize=(7,4));sns.countplot(data=error_frame,x='error_type');save_plot(figures/'error_analysis.png','Test classification error counts','Outcome','Applicants')
    sizes,train_scores,val_scores=learning_curve(clone(models['Logistic Regression']),x_train,y_train,cv=cv,scoring='average_precision',train_sizes=[.3,.6,1],n_jobs=1)
    plt.figure(figsize=(6,4));plt.plot(sizes,train_scores.mean(axis=1),label='Train');plt.plot(sizes,val_scores.mean(axis=1),label='CV');plt.legend();save_plot(figures/'learning_curve.png','Logistic Regression learning curve','Training records','Average precision')
    write_json(artifacts/'explainability_status.json',{'permutation':'complete','tree_importance':'complete','shap':'Optional dependency not executed. Run ml.explain after training if SHAP is installed.'})
    print(f'Selected {selected}; test PR-AUC={test_metrics["pr_auc"]:.4f}; pipeline reload verified.',flush=True)
    return performance

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--sample',type=int,default=None,help='Optional stratified subset; omitted means all records.');parser.add_argument('--folds',type=int,default=5)
    args=parser.parse_args()
    if args.sample is not None and args.sample < 100: parser.error('--sample must be at least 100')
    if args.folds < 2: parser.error('--folds must be at least 2')
    try:run_experiment(args.sample,args.folds)
    except (FileNotFoundError,ValueError) as e:raise SystemExit(str(e))

if __name__=='__main__':main()
