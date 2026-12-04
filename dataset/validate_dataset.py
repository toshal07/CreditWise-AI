"""Validate source data without fabricating or substituting observations."""
import json
from pathlib import Path
import pandas as pd
from ml.features import FEATURES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'dataset/raw/application_train.csv'

def validate_frame(df):
    missing = set(FEATURES + ['TARGET', 'SK_ID_CURR']) - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if df.TARGET.isna().any() or set(df.TARGET.unique()) != {0, 1}:
        raise ValueError('TARGET must contain both 0 and 1 and no missing values.')
    if len(df) < 100 or df.TARGET.value_counts().min() < 10:
        raise ValueError('At least 100 records and 10 examples per class are required.')
    if df.SK_ID_CURR.isna().any():
        raise ValueError('Applicant identifiers cannot be missing.')
    repeated = df[df.duplicated('SK_ID_CURR', keep=False)]
    if not repeated.empty and repeated.groupby('SK_ID_CURR').nunique(dropna=False).gt(1).any().any():
        raise ValueError('Conflicting rows share an applicant ID; resolve them before splitting.')
    for name in ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE']:
        numeric = pd.to_numeric(df[name], errors='coerce')
        if ((numeric <= 0) & numeric.notna()).any():
            raise ValueError(f'{name} contains non-positive values; investigate source data.')
    clean = df.drop_duplicates('SK_ID_CURR').copy()
    stats = {'original_rows': len(df), 'rows': len(clean), 'columns': len(df.columns),
             'duplicates': len(df)-len(clean), 'positive': int(clean.TARGET.sum()),
             'negative': int((clean.TARGET == 0).sum()),
             'missing': [{'feature': k, 'percent': float(v*100)} for k,v in clean.isna().mean().sort_values(ascending=False).items()]}
    return clean, stats

def load_dataset(path=SOURCE):
    if not Path(path).exists():
        raise FileNotFoundError('Home Credit data is missing. Accept the competition terms at https://www.kaggle.com/competitions/home-credit-default-risk/data and save application_train.csv to dataset/raw/.')
    return validate_frame(pd.read_csv(path))

def main():
    _, stats = load_dataset()
    target = ROOT/'artifacts'
    target.mkdir(exist_ok=True)
    (target/'dataset_statistics.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in stats.items() if k != 'missing'}, indent=2))

if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e))
